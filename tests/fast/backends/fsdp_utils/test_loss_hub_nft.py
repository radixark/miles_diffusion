"""DiffusionNFT sampling, timestep expansion, and batch preparation.

    rollout samples --> timestep pairs --> prepared {"visual": noisy latents} --> NFT loss
    NFT loss + kl_beta * mean((new_pred - ref_pred)^2) per pair when a KL reference is set
    pair sigma --family process_sigma_as_timesteps_input--> DiT timestep (sd3-style: x the config's num_train_timesteps)
    each sample's own trajectory sigmas --> that sample's training sigmas
    sampling sigmas (terminal 0 excluded) --timestep strategy--> each sample's train sigmas, in training order
        drop_random_steps (default)  1.0 0.75 0.5 0.25 -> e.g. 0.5 1.0 0.25   k drawn per sample, random order
                                     --> across samples every sigma is trained
        drop_final_steps             1.0 0.8 0.6 0.4 0.2 -> 1.0 0.8 0.6       the final k, schedule order
    seed + sample index --> repeatable per-sample train steps and order
    seed + rollout + microbatch --> repeatable noise
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.fsdp_utils.configs.qwen_image import QwenImageTrainPipelineConfig
from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
from miles.backends.fsdp_utils.loss_hub import NFT_STREAM_VIEW_METRIC_KEYS
from miles.backends.fsdp_utils.loss_hub.nft import corrupt, nft_batch, nft_loss_formula, nft_r_from_advantages
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext
from miles.backends.fsdp_utils.metrics import new_metric_buffer
from miles.ray.data_conversion_hub.nft import expand_samples_to_train_pairs
from miles.streams.view import build_stream_views
from miles.utils.hash_utils import stable_hash
from miles.utils.misc import function_registry
from miles.utils.types import Sample


def _args(**overrides):
    base = dict(
        n_samples_per_prompt=2,
        globalize_reward_mean=False,
        globalize_reward_std=False,
        grpo_std_normalization=True,
        reward_key=None,
        primary_stream="visual",
        forward_extra_streams=[],
        stream_views=build_stream_views(("visual",)),
        diffusion_nft_timestep_strategy_path="miles.ray.data_conversion_hub.nft.drop_final_steps",
        diffusion_nft_num_dropped_timesteps=0,
        seed=42,
    )
    base.update(overrides)
    return Namespace(**base)


class TestNftMath:
    def test_nft_r_remap(self):
        r = nft_r_from_advantages(torch.tensor([-5.0, 0.0, 5.0]), adv_clip_max=5.0)
        assert torch.allclose(r, torch.tensor([0.0, 0.5, 1.0]))

    def test_corrupt_linear_flow(self):
        x0 = torch.ones(2, 4)
        eps = torch.zeros(2, 4)
        t = torch.tensor([0.25, 0.75])
        xt = corrupt(x0, t, eps)
        assert torch.allclose(xt[0], torch.full((4,), 0.75))
        assert torch.allclose(xt[1], torch.full((4,), 0.25))

    def test_kl_to_the_reference_adds_to_each_pair(self):
        # 2 pairs, new - ref = 1 everywhere --> kl = 1 per pair --> loss grows by kl_beta * 2
        torch.manual_seed(0)
        new_pred, old_pred = {"visual": torch.randn(2, 4)}, {"visual": torch.randn(2, 4)}
        prepared = SimpleNamespace(
            extras={"x0": {"visual": torch.randn(2, 4)}},
            latents={"visual": torch.randn(2, 4)},
            timesteps={"visual": torch.tensor([0.3, 0.7])},
            advantage={"visual": torch.tensor([1.0, -1.0])},
        )
        batch = [{"nft_num_timesteps": 1}, {"nft_num_timesteps": 1}]

        def loss(kl_beta):
            stream_views = build_stream_views(("visual",))
            args = Namespace(
                diffusion_nft_beta=1.0,
                diffusion_adv_clip_max=5.0,
                diffusion_nft_adaptive_weight=True,
                diffusion_kl_beta={"visual": kl_beta},
                primary_stream="visual",
                forward_extra_streams=[],
                stream_views=stream_views,
            )
            metrics = new_metric_buffer(
                None,
                torch.device("cpu"),
                ["transformer"],
                streams=("visual",),
                stream_views=stream_views,
                stream_view_metric_keys=NFT_STREAM_VIEW_METRIC_KEYS,
            )
            ctx = SimpleNamespace(args=args, device=torch.device("cpu"))
            return nft_loss_formula(
                ctx,
                batch,
                prepared,
                new_pred=new_pred,
                old_pred=old_pred,
                ref_pred={"visual": new_pred["visual"] - 1.0},
                metrics=metrics,
                optim_step_idx=0,
                train_output_inputs=[],
            )

        torch.testing.assert_close(loss(0.5) - loss(0.0), torch.tensor(0.5 * 2))


class TestNftHooks:
    def test_final_drop_strategy_drops_the_lowest_noise_steps(self):
        # grid [1.0, 0.8, 0.6, 0.4, 0.2, 0.0], drop 2:
        #   sampling steps 1.0 0.8 0.6 0.4 0.2   (terminal 0 is never a train step)
        #   trained        1.0 0.8 0.6           (the final two, 0.4 and 0.2, are dropped)
        class _Traj:
            def __init__(self):
                self.sigmas = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])
                self.timesteps = self.sigmas * 1000
                self.latents = torch.zeros(6, 2, 2)
                self.latent_step_indices = None

        class _Env:
            pos_cond_kwargs = {}
            neg_cond_kwargs = None

        samples = [Sample(index=0, prompt="a", dit_trajectory=_Traj(), denoising_env=_Env())]
        out = expand_samples_to_train_pairs(
            _args(diffusion_nft_num_dropped_timesteps=2), samples, {"visual": [0.0]}, {"visual": [0.0]}
        )
        assert [pair["timestep"]["visual"] for pair in out["train_data"]] == pytest.approx([1.0, 0.8, 0.6])

    def test_custom_timestep_strategy_picks_the_train_steps(self):
        # grid [1.0, 0.75, 0.5, 0.25, 0.0], strategy keeps steps {0, 3} -> trains at {1.0, 0.25}
        class _Traj:
            def __init__(self):
                self.sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
                self.timesteps = self.sigmas * 1000
                self.latents = torch.zeros(5, 2, 2)
                self.latent_step_indices = None

        class _Env:
            pos_cond_kwargs = {}
            neg_cond_kwargs = None

        def keep_first_and_last(args, num_steps, generator):
            return [0, num_steps - 1]

        samples = [Sample(index=0, prompt="a", dit_trajectory=_Traj(), denoising_env=_Env())]
        args = _args(diffusion_nft_timestep_strategy_path="test:keep_first_and_last")
        with function_registry.temporary("test:keep_first_and_last", keep_first_and_last):
            out = expand_samples_to_train_pairs(args, samples, {"visual": [0.0]}, {"visual": [0.0]})
        assert [pair["timestep"]["visual"] for pair in out["train_data"]] == [1.0, 0.25]

    def test_convert_expands_k_timestep_pairs(self):
        class _Traj:
            def __init__(self):
                self.timesteps = torch.tensor([999.0, 500.0, 0.0])
                self.sigmas = torch.tensor([1.0, 0.5, 0.0])
                self.latents = torch.zeros(3, 2, 2)
                self.latent_step_indices = None

        class _Env:
            pos_cond_kwargs = {}
            neg_cond_kwargs = None

        samples = [
            Sample(index=0, prompt="a", reward=1.0, dit_trajectory=_Traj(), denoising_env=_Env()),
            Sample(index=1, prompt="b", reward=3.0, dit_trajectory=_Traj(), denoising_env=_Env()),
        ]
        args = _args()
        view_rewards = {"visual": [1.0, 3.0]}
        rewards = {"visual": [-1.0, 1.0]}
        out = expand_samples_to_train_pairs(args, samples, rewards, view_rewards)
        assert len(out["train_data"]) == 4
        assert {p["timestep"]["visual"].item() for p in out["train_data"]} == {1.0, 0.5}
        assert out["train_data"][0]["x0"]["visual"] is out["train_data"][1]["x0"]["visual"]
        assert out["train_data"][0]["advantage"] == {"visual": -1.0}
        assert out["train_data"][2]["advantage"] == {"visual": 1.0}

    def test_convert_reads_each_samples_own_grid(self):
        # sample 0 grid [1.0, 0.5, 0.0] -> trains at {1.0, 0.5}
        # sample 1 grid [1.0, 0.3, 0.0] -> trains at {1.0, 0.3}
        class _Traj:
            def __init__(self, sigmas):
                self.timesteps = sigmas * 1000
                self.sigmas = sigmas
                self.latents = torch.zeros(3, 2, 2)
                self.latent_step_indices = None

        class _Env:
            pos_cond_kwargs = {}
            neg_cond_kwargs = None

        samples = [
            Sample(index=0, prompt="a", dit_trajectory=_Traj(torch.tensor([1.0, 0.5, 0.0])), denoising_env=_Env()),
            Sample(index=1, prompt="b", dit_trajectory=_Traj(torch.tensor([1.0, 0.3, 0.0])), denoising_env=_Env()),
        ]
        out = expand_samples_to_train_pairs(_args(), samples, {"visual": [1.0, 2.0]}, {"visual": [1.0, 2.0]})
        per_sample = {}
        for pair in out["train_data"]:
            per_sample.setdefault(pair["sample_index"], []).append(pair["timestep"]["visual"].item())
        assert per_sample == {0: [1.0, 0.5], 1: [1.0, pytest.approx(0.3)]}

    def test_convert_requires_rollout_sigmas(self):
        # Sigmas come from the rollout trajectory; no timesteps/1000 fallback.
        class _Traj:
            def __init__(self):
                self.timesteps = torch.tensor([999.0, 500.0, 0.0])
                self.sigmas = None
                self.latents = torch.zeros(3, 2, 2)
                self.latent_step_indices = None

        class _Env:
            pos_cond_kwargs = {}
            neg_cond_kwargs = None

        samples = [Sample(index=0, prompt="a", reward=1.0, dit_trajectory=_Traj(), denoising_env=_Env())]
        try:
            expand_samples_to_train_pairs(_args(), samples, {"visual": [1.0]}, {"visual": [1.0]})
        except ValueError as e:
            assert "sigmas" in str(e)
        else:
            raise AssertionError("expected ValueError for missing dit_trajectory.sigmas")


class _StubConfig:
    """Cond plumbing stubbed out. Binds both hooks so a prepare wired to the wrong one fails on
    the numbers, not on a missing attribute."""

    num_train_timesteps = 1000
    process_timestep_as_input = TrainPipelineConfig.process_timestep_as_input
    process_sigma_as_timesteps_input = TrainPipelineConfig.process_sigma_as_timesteps_input

    def prepare_cond_kwargs(self, cond, device):
        return {}

    def collate_cond_for_sample_batch(self, per_sample_cond_kwargs, device, pad_to_len=None):
        return {}


class _Sd3StyleConfig(_StubConfig):
    pass


class _QwenStyleConfig(_StubConfig):
    process_timestep_as_input = QwenImageTrainPipelineConfig.process_timestep_as_input
    process_sigma_as_timesteps_input = QwenImageTrainPipelineConfig.process_sigma_as_timesteps_input


class TestPrepareNftBatch:
    # 0.8474... does not survive a multiply then divide by 1000 in fp32.
    SIGMAS = [0.8474337458610535, 0.5]

    class _Env:
        pos_cond_kwargs = None
        neg_cond_kwargs = None

    def _ctx(self, config):
        return DiffusionLossContext(
            models={"transformer": torch.nn.Identity()},
            train_pipeline_config=config,
            sde_backends={},
            args=Namespace(seed=42, primary_stream="visual"),
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
        )

    def _batch(self):
        return [
            {
                "x0": {"visual": torch.zeros(2, 2)},
                "timestep": {"visual": torch.tensor(sigma)},
                "denoising_env": self._Env(),
                "advantage": {"visual": 1.0},
                "nft_num_timesteps": len(self.SIGMAS),
            }
            for sigma in self.SIGMAS
        ]

    def test_raw_sigma_reaches_the_family_hook(self):
        seen = {}

        class _Recording(_StubConfig):
            def process_sigma_as_timesteps_input(self, sigmas):
                seen["sigmas"] = sigmas.clone()
                return sigmas

        nft_batch(self._ctx(_Recording()), self._batch(), microbatch_id=0, optim_step_idx=0)
        assert torch.equal(seen["sigmas"], torch.tensor(self.SIGMAS))

    def test_sd3_style_family_gets_sigma_times_num_train_timesteps(self):
        prepared = nft_batch(self._ctx(_Sd3StyleConfig()), self._batch(), microbatch_id=0, optim_step_idx=0)
        assert torch.equal(prepared.timesteps["visual"], torch.tensor(self.SIGMAS))
        assert torch.equal(
            prepared.timesteps_for_model["visual"], torch.tensor(self.SIGMAS) * float(_StubConfig.num_train_timesteps)
        )

    def test_qwen_style_family_gets_the_sigma_bit_exactly(self):
        prepared = nft_batch(self._ctx(_QwenStyleConfig()), self._batch(), microbatch_id=0, optim_step_idx=0)
        # equal, not allclose: the wrong hook would still pass allclose.
        assert torch.equal(prepared.timesteps_for_model["visual"], torch.tensor(self.SIGMAS))


class TestNftDeterminism:
    # NFT draws two random streams -- the sigma permutation in the converter and the
    # corruption noise in prepare. Both used the global RNG, so two runs of the same
    # configuration trained on different data and no metric reproduced.
    def _traj(self):
        class _Traj:
            def __init__(self):
                self.timesteps = torch.tensor([999.0, 750.0, 500.0, 250.0, 0.0])
                self.sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
                self.latents = torch.zeros(5, 2, 2)
                self.latent_step_indices = None

        return _Traj()

    def _samples(self):
        class _Env:
            pos_cond_kwargs = None
            neg_cond_kwargs = None

        return [
            Sample(index=i, prompt=p, reward=r, dit_trajectory=self._traj(), denoising_env=_Env())
            for i, (p, r) in enumerate([("a", 1.0), ("b", 3.0)])
        ]

    def test_sigma_shuffle_reproduces(self):
        args = _args(diffusion_nft_timestep_strategy_path="miles.ray.data_conversion_hub.nft.drop_random_steps")
        first = expand_samples_to_train_pairs(args, self._samples(), {"visual": [-1.0, 1.0]}, {"visual": [1.0, 3.0]})
        second = expand_samples_to_train_pairs(args, self._samples(), {"visual": [-1.0, 1.0]}, {"visual": [1.0, 3.0]})
        got = [p["timestep"]["visual"] for p in first["train_data"]]
        assert got == [p["timestep"]["visual"] for p in second["train_data"]]
        # Shuffled, not just handed back in grid order.
        assert got[: len(got) // 2] != sorted(got[: len(got) // 2], reverse=True)

    def test_random_drop_strategy_drops_a_random_sigma_per_sample(self):
        # schedule [1.0, 0.75, 0.5, 0.25], drop 1 --> 3 sigmas per sample, each missing a random one,
        # trained in the order randperm(4)[:3] of the sample's generator
        args = _args(
            diffusion_nft_timestep_strategy_path="miles.ray.data_conversion_hub.nft.drop_random_steps",
            diffusion_nft_num_dropped_timesteps=1,
        )
        samples = [sample for _ in range(4) for sample in self._samples()]
        for index, sample in enumerate(samples):
            sample.index = index
        out = expand_samples_to_train_pairs(
            args, samples, {"visual": [0.0] * len(samples)}, {"visual": [0.0] * len(samples)}
        )
        per_sample = {}
        for pair in out["train_data"]:
            per_sample.setdefault(pair["sample_index"], []).append(pair["timestep"]["visual"].item())
        assert all(len(set(sigmas)) == 3 for sigmas in per_sample.values())
        assert set().union(*per_sample.values()) == {1.0, 0.75, 0.5, 0.25}
        # The recorded NFT e2e standards depend on this exact per-sample order.
        sampling_sigmas = self._traj().sigmas[:-1]
        for index, sigmas in per_sample.items():
            generator = torch.Generator().manual_seed(stable_hash("nft_sigma_shuffle", args.seed, index))
            assert sigmas == sampling_sigmas[torch.randperm(4, generator=generator)[:3]].tolist()

    def test_each_sample_draws_its_own_permutation(self):
        args = _args(diffusion_nft_timestep_strategy_path="miles.ray.data_conversion_hub.nft.drop_random_steps")
        out = expand_samples_to_train_pairs(args, self._samples(), {"visual": [-1.0, 1.0]}, {"visual": [1.0, 3.0]})
        per_sample = {}
        for pair in out["train_data"]:
            per_sample.setdefault(pair["sample_index"], []).append(pair["timestep"]["visual"].item())
        assert len(per_sample) == 2
        assert list(per_sample.values())[0] != list(per_sample.values())[1]

    def test_corruption_noise_reproduces(self):
        ctx = TestPrepareNftBatch()._ctx(_Sd3StyleConfig())
        batch = TestPrepareNftBatch()._batch()
        first = nft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        second = nft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        assert torch.equal(first.latents["visual"], second.latents["visual"])

    def test_a_different_microbatch_draws_different_noise(self):
        harness = TestPrepareNftBatch()
        first = nft_batch(harness._ctx(_Sd3StyleConfig()), harness._batch(), microbatch_id=0, optim_step_idx=0)
        second = nft_batch(harness._ctx(_Sd3StyleConfig()), harness._batch(), microbatch_id=1, optim_step_idx=0)
        assert not torch.equal(first.latents["visual"], second.latents["visual"])
