"""Diffusion SFT hooks: prepare + loss formula over named latent streams (the actor owns the DiT).

    cached pair["latent"]: {"visual": T}  (single-stream families)  or  {"visual": T, "audio": T}  (joint)
                │
    sft_batch:
      grid       ──► FlowNoiseSchedule.shifted(--fsdp-flow-shift[name])
      select_component(visual grid, microbatch_id), once, rank-aligned ──► DiT component + the visual grid points it serves
      each stream gets its own seeded generator
                       (visual: the single-stream seed; other streams add their name to it)
      grid index ──► one per pair, uniform over the component's points, drawn by the visual generator
                 ──► every stream reads it through its own grid: timesteps[name], extras["sigmas"][name]
      noise      ──► from the stream's generator:
                     latents[name] = (1 - sigma) x0 + sigma noise,  extras["target"][name] = noise - x0
                │
    sft_loss_formula(new_pred keyed like latents): per pair, sum_streams mean((pred - target)^2);
                                                   a stream absent from new_pred or left out of
                                                   --fsdp-supervised-streams carries no loss
      metrics    ──► loss                    the total, never bucketed: each stream has its own sigma
                     loss_<stream>           only when >1 stream is supervised
                     loss_<stream>_sigma_*   every supervised stream, bucketed by its own sigma

What each test pins:
  TestPrepareSftBatch   corruption identity, select_component's expert routing and served grid points,
                        determinism, known flow-shift grid values,
                        the visual stream draws exactly what the single-stream seed draws
  TestSftLossFormula    exact-velocity zero loss, unit offset, sigma buckets partition the loss,
                        --log-loss-sigma-bucket 0 on single-stream pairs emits only the loss
  TestJointStreams      each stream on its own --fsdp-flow-shift grid at the shared index, noise independent
                        across streams,
                        per-stream MSE normalization, per-stream metrics bucketed by their own sigma,
                        an unpredicted or unsupervised stream adds no loss,
                        rank-aligned expert choice, shape/stream-set rejection
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-cpu", labels=[])

import dataclasses
import math
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from miles.backends.fsdp_utils.loss_hub.sft import prepare_sft_batch, select_component, sft_batch, sft_loss_formula
from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext, FlowNoiseSchedule, PreparedBatches
from miles.utils.hash_utils import stable_hash

NUM_TRAIN_TIMESTEPS = 1000
NUM_GRID = 8


class _Config:
    # The SD3 default: the DiT takes the trajectory timestep unchanged.
    process_timestep_as_input = staticmethod(lambda timesteps: timesteps)
    num_train_timesteps = NUM_TRAIN_TIMESTEPS

    def collate_cond_for_sample_batch(self, per_sample_cond_kwargs, device, pad_to_len=None):
        return {"encoder_hidden_states": torch.cat([kw["encoder_hidden_states"] for kw in per_sample_cond_kwargs])}

    def component_for_timestep(self, timestep):
        return "transformer" if timestep >= 0.875 * self.num_train_timesteps else "transformer_2"


class _SingleConfig(_Config):
    def component_for_timestep(self, timestep):
        return "transformer"


FLOW_SHIFT = 3.0
# --fsdp-flow-shift for every stream the tests build; each stream gets a distinct grid.
FLOW_SHIFTS = {"visual": FLOW_SHIFT, "audio": 1.0, "action": 6.0}


def _noise_schedule():
    sigmas = torch.linspace(1.0, 1.0 / NUM_GRID, NUM_GRID)
    return FlowNoiseSchedule(sigmas * NUM_TRAIN_TIMESTEPS, torch.cat([sigmas, torch.zeros(1)]))


def _ctx(models, rollout_id=3, dp_rank=0, config=None):
    return DiffusionLossContext(
        models=models,
        train_pipeline_config=config if config is not None else _Config(),
        sde_backends={},
        args=Namespace(
            seed=42,
            log_loss_sigma_bucket=5,
            fsdp_flow_shift=FLOW_SHIFTS,
            fsdp_supervised_streams=["visual", "audio"],
        ),
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
        rollout_id=rollout_id,
        dp_rank=dp_rank,
    )


def _batch(bsz=4):
    return [
        {
            "latent": {"visual": torch.randn(16, 2, 4, 4)},
            "cond_kwargs": {"encoder_hidden_states": torch.randn(1, 6, 8)},
        }
        for _ in range(bsz)
    ]


def _visual_target(prepared):
    return prepared.extras["target"]["visual"]


class _Metrics:
    def __init__(self):
        self.seen = {}

    def emit_mean(self, key, *, total, count):
        prev_total, prev_count = self.seen.get(key, (0.0, 0))
        self.seen[key] = (prev_total + float(total), prev_count + count)


def test_the_context_is_read_only():
    ctx = _ctx({"transformer": nn.Identity()})
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.rollout_id = 4


class TestPrepareSftBatch:
    def test_corruption_and_target_identity(self):
        torch.manual_seed(0)
        ctx = _ctx({"transformer": nn.Identity()})
        batch = _batch()
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)

        x0 = torch.stack([pair["latent"]["visual"] for pair in batch]).float()
        sigma = (prepared.timesteps["visual"] / NUM_TRAIN_TIMESTEPS).view(-1, 1, 1, 1, 1)
        assert torch.allclose(prepared.latents["visual"], x0 + sigma * _visual_target(prepared), atol=1e-5)
        assert not prepared.use_cfg
        assert prepared.pos_cond["encoder_hidden_states"].shape == (4, 6, 8)
        # SD3's DiT takes the raw trajectory timestep, so the hook is the identity here.
        assert torch.equal(prepared.timesteps_for_model["visual"], prepared.timesteps["visual"])

    def test_single_model_serves_the_whole_grid(self):
        ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        _, _, pool = select_component(ctx, _noise_schedule(), torch.device("cpu"), microbatch_id=0)
        assert torch.equal(pool, torch.arange(NUM_GRID))

    def test_single_wan_expert_serves_only_its_timesteps(self):
        config = _Config()
        timesteps = _noise_schedule().timesteps
        for component_name in ("transformer", "transformer_2"):
            ctx = _ctx({component_name: nn.Identity()}, config=config)
            name, _, pool = select_component(ctx, _noise_schedule(), torch.device("cpu"), microbatch_id=0)
            expected = [
                i
                for i, timestep in enumerate(timesteps)
                if config.component_for_timestep(float(timestep)) == component_name
            ]
            assert name == component_name
            assert pool.tolist() == expected

    def test_dual_expert_micro_batch_is_phase_pure(self):
        models = {"transformer": nn.Identity(), "transformer_2": nn.Identity()}
        ctx = _ctx(models)
        config = ctx.train_pipeline_config
        noise_schedule = _noise_schedule()
        picked = set()
        for call in range(20):
            name, model, pool = select_component(ctx, noise_schedule, torch.device("cpu"), microbatch_id=call)
            picked.add(name)
            assert model is models[name]
            for i in pool.tolist():
                t = float(noise_schedule.timesteps[i])
                assert config.component_for_timestep(t) == name
        assert picked == {"transformer", "transformer_2"}

    def test_prepare_is_independent_of_global_rng_state(self):
        batch = _batch()
        torch.manual_seed(0)
        global_state = torch.get_rng_state()

        first = sft_batch(_ctx({"transformer": nn.Identity()}), batch, microbatch_id=0, optim_step_idx=0)
        assert torch.equal(torch.get_rng_state(), global_state)

        torch.rand(1000)
        second = sft_batch(_ctx({"transformer": nn.Identity()}), batch, microbatch_id=0, optim_step_idx=0)
        assert torch.equal(first.timesteps["visual"], second.timesteps["visual"])
        assert torch.equal(first.latents["visual"], second.latents["visual"])
        assert torch.equal(_visual_target(first), _visual_target(second))

    def test_visual_stream_draws_what_the_single_stream_seed_draws(self):
        # seed (no stream name) --randint over the high-noise expert's grid points--> grid index --randn--> noise:
        # the draws single-stream SFT made before latents were keyed by stream, rebuilt by hand.
        ctx = _ctx({"transformer": nn.Identity()})
        batch = _batch()
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)

        generator = torch.Generator().manual_seed(stable_hash("sample", 42, 3, 0, 0))
        noise_schedule = FlowNoiseSchedule.shifted(FLOW_SHIFT, NUM_TRAIN_TIMESTEPS)
        high_noise = [i for i, t in enumerate(noise_schedule.timesteps.tolist()) if t >= 0.875 * NUM_TRAIN_TIMESTEPS]
        idx = torch.tensor(high_noise)[torch.randint(len(high_noise), (len(batch),), generator=generator)]
        x0 = torch.stack([pair["latent"]["visual"] for pair in batch]).float()
        noise = torch.randn(x0.shape, generator=generator)
        assert torch.equal(prepared.timesteps["visual"], noise_schedule.timesteps.float()[idx])
        assert torch.equal(_visual_target(prepared), noise - x0)

    def test_samples_within_microbatch_use_different_noise(self):
        batch = _batch(bsz=4)
        prepared = sft_batch(_ctx({"transformer": nn.Identity()}), batch, microbatch_id=0, optim_step_idx=0)
        x0 = torch.stack([pair["latent"]["visual"] for pair in batch]).float()
        noise = _visual_target(prepared) + x0
        assert all(not torch.equal(noise[0], noise[i]) for i in range(1, len(batch)))

    def test_identity_changes_draws(self):
        batch = _batch()
        base = sft_batch(_ctx({"transformer": nn.Identity()}), batch, microbatch_id=0, optim_step_idx=0)
        other_rollout = sft_batch(
            _ctx({"transformer": nn.Identity()}, rollout_id=4), batch, microbatch_id=0, optim_step_idx=0
        )
        other_slot = sft_batch(_ctx({"transformer": nn.Identity()}), batch, microbatch_id=1, optim_step_idx=0)
        other_dp_rank = sft_batch(
            _ctx({"transformer": nn.Identity()}, dp_rank=1), batch, microbatch_id=0, optim_step_idx=0
        )
        for other in (other_rollout, other_slot, other_dp_rank):
            assert not torch.equal(_visual_target(base), _visual_target(other))

    def test_dual_expert_choice_is_rank_aligned(self):
        models = {"transformer": nn.Identity(), "transformer_2": nn.Identity()}
        for slot in range(10):
            # Different DP ranks choose the same expert but use independent sample RNG.
            a = sft_batch(_ctx(models, dp_rank=0), _batch(), microbatch_id=slot, optim_step_idx=0)
            b = sft_batch(_ctx(models, dp_rank=1), _batch(), microbatch_id=slot, optim_step_idx=0)
            assert a.component_name == b.component_name
            assert not torch.equal(_visual_target(a), _visual_target(b))

    def test_prepare_draws_from_the_flow_shift_grid(self):
        # shift 3 over 4 points: s = 1, .75, .5, .25 -> 3s / (1 + 2s) = 1, .9, .75, .5, then the terminal 0
        noise_schedule = FlowNoiseSchedule.shifted(3.0, 4)
        torch.testing.assert_close(noise_schedule.sigmas, torch.tensor([1.0, 0.9, 0.75, 0.5, 0.0]))
        torch.testing.assert_close(noise_schedule.timesteps, torch.tensor([4.0, 3.6, 3.0, 2.0]))
        prepared = sft_batch(_ctx({"transformer": nn.Identity()}), _batch(bsz=16), microbatch_id=0, optim_step_idx=0)
        grid = FlowNoiseSchedule.shifted(FLOW_SHIFT, NUM_TRAIN_TIMESTEPS)
        assert set(prepared.extras["sigmas"]["visual"].tolist()) <= set(grid.sigmas[:-1].tolist())
        assert set(prepared.timesteps["visual"].tolist()) <= set(grid.timesteps.tolist())


class TestSftLossFormula:
    def _loss(self, prediction_offset, metrics, log_loss_sigma_bucket=5):
        ctx = _ctx({"transformer": nn.Identity()})
        ctx.args.log_loss_sigma_bucket = log_loss_sigma_bucket
        batch = _batch()
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        new_pred = {"visual": _visual_target(prepared) + prediction_offset}
        return prepared, sft_loss_formula(
            ctx,
            batch,
            prepared,
            new_pred=new_pred,
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )

    def test_zero_loss_on_exact_velocity(self):
        _, loss = self._loss(0.0, _Metrics())
        assert torch.allclose(loss, torch.zeros(()))

    def test_unit_offset_loss(self):
        metrics = _Metrics()
        _, loss = self._loss(1.0, metrics)
        assert torch.allclose(loss, torch.tensor(4.0))
        assert metrics.seen["loss"] == (4.0, 4)

    def test_sigma_buckets_partition_the_loss(self):
        from miles.backends.fsdp_utils.metrics import new_metric_buffer, sigma_bucket_key

        metrics = _Metrics()
        prepared, loss = self._loss(1.0, metrics)
        bucket_keys = [key for key in metrics.seen if key.startswith("loss_visual_sigma_")]
        declared = new_metric_buffer(None, torch.device("cpu"), ["transformer"], sigma_buckets=5)._schema
        assert set(bucket_keys) <= set(declared), "emitted buckets must be pre-declared for the DP reduce layout"
        sigmas = prepared.extras["sigmas"]["visual"]
        assert set(bucket_keys) == {sigma_bucket_key("visual", min(int(float(s) * 5), 4), 5) for s in sigmas}
        assert torch.allclose(torch.tensor(sum(metrics.seen[key][0] for key in bucket_keys)), loss)

    def test_disabled_sigma_buckets(self):
        metrics = _Metrics()
        self._loss(0.0, metrics, log_loss_sigma_bucket=0)
        assert metrics.seen == {"loss": (0.0, 4)}


def test_sigma_bucket_key_edges_are_floats():
    from miles.backends.fsdp_utils.metrics import sigma_bucket_key

    assert sigma_bucket_key("visual", 0, 10) == "loss_visual_sigma_0.0_0.1"
    assert sigma_bucket_key("audio", 9, 10) == "loss_audio_sigma_0.9_1.0"


def _joint_batch(bsz=4):
    return [
        {
            "latent": {"visual": torch.randn(8, 12), "audio": torch.randn(3, 4)},
            "cond_kwargs": {"encoder_hidden_states": torch.randn(1, 6, 8)},
        }
        for _ in range(bsz)
    ]


class TestJointStreams:
    def test_each_stream_draws_from_its_own_flow_shift_grid(self):
        # --fsdp-flow-shift visual=3,audio=1: each stream's sigmas lie on its own grid, not on the other's.
        batch = _joint_batch(16)
        prepared = sft_batch(
            _ctx({"transformer": nn.Identity()}, config=_SingleConfig()), batch, microbatch_id=0, optim_step_idx=0
        )
        assert set(prepared.latents) == {"visual", "audio"}
        grids = {
            name: set(FlowNoiseSchedule.shifted(FLOW_SHIFTS[name], NUM_TRAIN_TIMESTEPS).sigmas[:-1].tolist())
            for name in ("visual", "audio")
        }
        for name in ("visual", "audio"):
            x0 = torch.stack([pair["latent"][name] for pair in batch])
            sigmas = prepared.extras["sigmas"][name]
            assert set(sigmas.tolist()) <= grids[name]
            assert torch.allclose(
                prepared.latents[name], x0 + sigmas.view(-1, 1, 1) * prepared.extras["target"][name], atol=1e-6
            )
        assert not set(prepared.extras["sigmas"]["audio"].tolist()) <= grids["visual"]

    def test_streams_share_the_grid_index_but_not_the_noise(self):
        # Same clean latent in both streams: one grid index, different noise; adding a third stream changes neither.
        ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        batch = _joint_batch(32)
        for pair in batch:
            pair["latent"]["audio"] = pair["latent"]["visual"].clone()
        first = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        grids = {name: FlowNoiseSchedule.shifted(FLOW_SHIFTS[name], NUM_TRAIN_TIMESTEPS) for name in FLOW_SHIFTS}
        idx = torch.searchsorted(-grids["visual"].sigmas.float(), -first.extras["sigmas"]["visual"])
        assert torch.equal(first.extras["sigmas"]["audio"], grids["audio"].sigmas.float()[idx])
        assert not torch.equal(first.extras["target"]["visual"], first.extras["target"]["audio"])
        for pair in batch:
            pair["latent"]["action"] = torch.ones(10, 7)
        second = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        for name in ("visual", "audio"):
            assert torch.equal(first.extras["target"][name], second.extras["target"][name])
            assert torch.equal(first.timesteps[name], second.timesteps[name])

    def test_loss_averages_each_stream_over_its_own_size(self):
        # visual (96 elements) off by 1, audio (12 elements) off by 2: per pair 1 + 4, not a size-weighted mix.
        ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        batch = _joint_batch(2)
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        predictions = {
            "visual": (prepared.extras["target"]["visual"] + 1.0).requires_grad_(),
            "audio": (prepared.extras["target"]["audio"] + 2.0).requires_grad_(),
        }
        metrics = _Metrics()
        loss = sft_loss_formula(
            ctx,
            batch,
            prepared,
            new_pred=predictions,
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert loss.item() == pytest.approx(10.0)
        loss.backward()
        assert all(prediction.grad.abs().sum() > 0 for prediction in predictions.values())

    def test_joint_metrics_split_by_stream_and_bucket_by_own_sigma(self):
        # visual off by 1, audio off by 2, 2 pairs:
        #   loss          = 1 + 4 per pair    no buckets
        #   loss_visual   = 1     per pair    loss_visual_sigma_* buckets by the visual sigma
        #   loss_audio    = 4     per pair    loss_audio_sigma_*  buckets by the audio sigma
        from miles.backends.fsdp_utils.metrics import new_metric_buffer, sigma_bucket_key

        ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        batch = _joint_batch(2)
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        predictions = {
            "visual": prepared.extras["target"]["visual"] + 1.0,
            "audio": prepared.extras["target"]["audio"] + 2.0,
        }
        metrics = _Metrics()
        sft_loss_formula(
            ctx,
            batch,
            prepared,
            new_pred=predictions,
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert metrics.seen["loss"] == (10.0, 2)
        assert metrics.seen["loss_visual"] == (2.0, 2)
        assert metrics.seen["loss_audio"] == (8.0, 2)
        declared = new_metric_buffer(None, torch.device("cpu"), ["transformer"], sigma_buckets=5)._schema
        assert set(metrics.seen) <= set(declared), "emitted metrics must be pre-declared for the DP reduce layout"
        assert not any(key.startswith("loss_sigma_") for key in metrics.seen)
        for stream_name, per_pair_loss in (("visual", 1.0), ("audio", 4.0)):
            expected = {}
            for sigma in prepared.extras["sigmas"][stream_name].tolist():
                key = sigma_bucket_key(stream_name, min(int(sigma * 5), 4), 5)
                expected[key] = expected.get(key, 0.0) + per_pair_loss
            prefix = f"loss_{stream_name}_sigma_"
            emitted = {key: total for key, (total, _) in metrics.seen.items() if key.startswith(prefix)}
            assert emitted == pytest.approx(expected)

    def test_a_stream_the_config_does_not_predict_adds_no_loss(self):
        # H3 Ref2VA on a silent target: the audio stream is noised and fed to the DiT, but only visual is predicted.
        ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        batch = _joint_batch(2)
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        loss = sft_loss_formula(
            ctx,
            batch,
            prepared,
            new_pred={"visual": prepared.extras["target"]["visual"] + 1.0},
            old_pred=None,
            ref_pred=None,
            metrics=_Metrics(),
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert loss.item() == pytest.approx(2.0)

    def test_a_stream_left_out_of_supervised_streams_adds_no_loss(self):
        # --fsdp-supervised-streams visual: audio is predicted, off by 2, yet only visual's 1^2 counts.
        ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        ctx.args.fsdp_supervised_streams = ["visual"]
        batch = _joint_batch(2)
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        metrics = _Metrics()
        loss = sft_loss_formula(
            ctx,
            batch,
            prepared,
            new_pred={
                "visual": prepared.extras["target"]["visual"] + 1.0,
                "audio": prepared.extras["target"]["audio"] + 2.0,
            },
            old_pred=None,
            ref_pred=None,
            metrics=metrics,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        assert loss.item() == pytest.approx(2.0)
        # One supervised stream: its loss is the total, and only its own buckets appear.
        assert "loss_visual" not in metrics.seen
        assert not any(key.startswith("loss_audio") for key in metrics.seen)

    def test_visual_stream_selects_a_rank_aligned_expert(self, tmp_path):
        import json

        models = {"transformer": nn.Identity(), "transformer_2": nn.Identity()}
        batch = _joint_batch(4)
        for slot in range(5):
            contexts = [_ctx(models, dp_rank=rank) for rank in (0, 1)]
            first, second = [sft_batch(context, batch, microbatch_id=slot, optim_step_idx=0) for context in contexts]
            assert first.component_name == second.component_name
            for timestep in first.timesteps["visual"]:
                component = contexts[0].train_pipeline_config.component_for_timestep(float(timestep))
                assert component == first.component_name

        audio_only_batch = [
            {"latent": {"audio": p["latent"]["audio"].clone()}, "cond_kwargs": dict(p["cond_kwargs"])} for p in batch
        ]
        for slot in range(8):
            c0, c1 = (_ctx(models, dp_rank=rank) for rank in (0, 1))
            c0.args.fsdp_flow_shift = {"visual": 12.0, "audio": 3.0}
            c1.args.fsdp_flow_shift = {"visual": 12.0, "audio": 3.0}
            p0 = sft_batch(c0, batch, microbatch_id=slot, optim_step_idx=0)
            p1 = sft_batch(c1, audio_only_batch, microbatch_id=slot, optim_step_idx=0)
            assert p0.component_name == p1.component_name
            assert all(
                c1.train_pipeline_config.component_for_timestep(float(t)) == p1.component_name
                for t in p1.timesteps["audio"]
            )
            direct_0, _, _ = select_component(
                c0, FlowNoiseSchedule.shifted(12.0, NUM_TRAIN_TIMESTEPS), torch.device("cpu"), microbatch_id=slot
            )
            direct_1, _, _ = select_component(
                c1, FlowNoiseSchedule.shifted(3.0, NUM_TRAIN_TIMESTEPS), torch.device("cpu"), microbatch_id=slot
            )
            assert direct_0 == direct_1 == p0.component_name

        nonvis_shifts = {"action": 12.0, "audio": 3.0}
        act_audio_batch = [
            {
                "latent": {"action": p["latent"]["visual"].clone(), "audio": p["latent"]["audio"].clone()},
                "cond_kwargs": dict(p["cond_kwargs"]),
            }
            for p in batch
        ]
        f0, f1 = (_ctx(models, dp_rank=rank) for rank in (0, 1))
        f0.args.fsdp_flow_shift = nonvis_shifts
        f1.args.fsdp_flow_shift = nonvis_shifts
        fa = sft_batch(f0, act_audio_batch, microbatch_id=2, optim_step_idx=0)
        fb = sft_batch(f1, audio_only_batch, microbatch_id=2, optim_step_idx=0)
        assert fa.component_name == fb.component_name == "transformer"

        init_file = str(tmp_path / "gloo_rendezvous")
        out_file = str(tmp_path / "gloo_out.json")
        repo_root = str(Path(__file__).resolve().parents[4])
        existing_pypath = os.environ.get("PYTHONPATH")
        sub_pypath = f"{repo_root}{os.pathsep}{existing_pypath}" if existing_pypath else repo_root
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys, torch.multiprocessing as mp\n"
                "from tests.fast.backends.fsdp_utils.test_loss_hub_sft import _gloo_mixed_expert_worker\n"
                "mp.start_processes(_gloo_mixed_expert_worker, args=(sys.argv[1], sys.argv[2]), nprocs=2, start_method='fork')\n",
                init_file,
                out_file,
            ],
            env={**os.environ, "PYTHONPATH": sub_pypath, "PYTHONDONTWRITEBYTECODE": "1", "GLOO_SOCKET_IFNAME": "lo"},
            timeout=30.0,
            check=True,
        )
        with open(out_file, encoding="utf-8") as handle:
            records = json.load(handle)
        assert records == [
            ["homogeneous", ["transformer", "transformer"], [[2.0, 2.0], [2.0, 2.0]], [0, 0]],
            ["mixed", ["transformer", "transformer"], [[2.0, 2.0], [2.0, 2.0]], [0, 0]],
            ["equal", ["transformer", "transformer"], [[2.0, 2.0], [2.0, 2.0]], [0, 0]],
        ]

        class _LowBandConfig(_Config):
            forward_extra_streams = ("audio",)

            def component_for_timestep(self, timestep):
                return "low_noise" if timestep < 15.0 else "high_noise"

        disjoint_models = {"low_noise": nn.Identity(), "high_noise": nn.Identity()}
        for dp_rank, local_batch in ((0, _batch(1)), (1, audio_only_batch[:1])):
            disjoint_ctx = _ctx(disjoint_models, dp_rank=dp_rank, config=_LowBandConfig())
            disjoint_ctx.args.fsdp_flow_shift = {"visual": 1.0, "audio": 16.0}
            with pytest.raises(ValueError, match="no training timesteps for expert component"):
                sft_batch(disjoint_ctx, local_batch, microbatch_id=0, optim_step_idx=0)
        for dp_rank, local_batch in ((0, _batch(1)), (1, audio_only_batch[:1])):
            wan_ctx = _ctx(models, dp_rank=dp_rank)
            wan_ctx.args.forward_extra_streams = ["audio"]
            wan_ctx.args.fsdp_flow_shift = {"visual": 12.0, "audio": 0.1}
            with pytest.raises(ValueError, match="no training timesteps for expert component"):
                sft_batch(wan_ctx, local_batch, microbatch_id=0, optim_step_idx=0, grid_index_range=(20, 980))

        class _CountingConfig(_Config):
            def __init__(self):
                self.calls = 0

            def component_for_timestep(self, timestep):
                self.calls += 1
                return super().component_for_timestep(timestep)

        counting_cfg = _CountingConfig()
        unused_shift_ctx = _ctx(models, config=counting_cfg)
        unused_shift_ctx.args.fsdp_flow_shift = {"visual": 3.0, "audio": 10000.0}
        unused_out = sft_batch(unused_shift_ctx, _batch(1), microbatch_id=0, optim_step_idx=0)
        assert unused_out.component_name in models and counting_cfg.calls == NUM_TRAIN_TIMESTEPS + 1
        unsupervised_audio_ctx = _ctx(models, config=_Config())
        unsupervised_audio_ctx.args.fsdp_flow_shift = {"visual": 3.0, "audio": 10000.0}
        unsupervised_audio_ctx.args.fsdp_supervised_streams = ["visual"]
        assert (
            sft_batch(unsupervised_audio_ctx, _joint_batch(1), microbatch_id=0, optim_step_idx=0).component_name
            in models
        )

    def test_rejects_misshaped_predictions(self):
        ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        batch = _joint_batch(1)
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        predictions = dict(prepared.extras["target"])
        predictions["audio"] = predictions["audio"][0]
        with pytest.raises(ValueError, match="prediction shape"):
            sft_loss_formula(
                ctx,
                batch,
                prepared,
                new_pred=predictions,
                old_pred=None,
                ref_pred=None,
                metrics=_Metrics(),
                optim_step_idx=0,
                train_output_inputs=[],
            )

    def test_rejects_different_stream_sets_in_one_microbatch(self):
        batch = _joint_batch(2)
        del batch[1]["latent"]["audio"]
        with pytest.raises(ValueError, match="latent streams"):
            sft_batch(_ctx({"transformer": nn.Identity()}), batch, microbatch_id=0, optim_step_idx=0)

    def test_non_visual_action_stream_and_declared_primary(self, monkeypatch):
        from miles.backends.fsdp_utils.metrics import new_metric_buffer

        ctx = _ctx({"transformer": nn.Identity()})
        ctx.args.fsdp_supervised_streams = ["visual", "audio", "action"]
        base_pairs = _batch(2)
        batch_a = [
            {"latent": {"action": p["latent"]["visual"].clone()}, "cond_kwargs": dict(p["cond_kwargs"])}
            for p in base_pairs
        ]
        wrapped_a = prepare_sft_batch(ctx, batch_a, microbatch_id=0, optim_step_idx=0)
        assert isinstance(wrapped_a, PreparedBatches) and wrapped_a.teacher is None and wrapped_a.actor_forward is None
        prepared_a = wrapped_a.actor
        assert set(prepared_a.latents) == {"action"}

        tiny_act_cfg = _SingleConfig()
        tiny_act_cfg.primary_stream = "action"
        tiny_act_ctx = _ctx({"transformer": nn.Identity()}, config=tiny_act_cfg)
        tiny_act_ctx.args.fsdp_flow_shift = {"action": 1e-17}
        tiny_act_prep = sft_batch(tiny_act_ctx, batch_a, microbatch_id=0, optim_step_idx=0, grid_index_range=(0, 0))
        assert torch.equal(tiny_act_prep.extras["sigmas"]["action"], torch.ones(len(batch_a)))
        assert torch.equal(tiny_act_prep.timesteps["action"], torch.full((len(batch_a),), 1000.0))
        assert bool(torch.isfinite(tiny_act_prep.latents["action"]).all())
        assert bool(torch.isfinite(tiny_act_prep.extras["target"]["action"]).all())

        rl_buf = new_metric_buffer(
            None, torch.device("cpu"), ["transformer"], sigma_buckets=3, streams=("main", "echo")
        )
        av_buf = new_metric_buffer(
            None, torch.device("cpu"), ["transformer"], sigma_buckets=3, streams=("visual", "audio")
        )
        assert not any(k.startswith(("loss_main_sigma_", "loss_echo_sigma_")) for k in rl_buf._schema)
        assert len(rl_buf._mean_keys) == len(av_buf._mean_keys) + 2

        buf = new_metric_buffer(
            None, torch.device("cpu"), ["transformer"], sigma_buckets=5, streams=("action",), sft_streams=("action",)
        )
        assert "loss_action" in buf._schema and "kl_loss_action" not in buf._schema
        pred_a = (prepared_a.extras["target"]["action"] + 1.0).requires_grad_()
        loss_a = sft_loss_formula(
            ctx,
            batch_a,
            prepared_a,
            new_pred={"action": pred_a},
            old_pred=None,
            ref_pred=None,
            metrics=buf,
            optim_step_idx=0,
            train_output_inputs=[],
        )
        loss_a.backward()
        reduced = buf.reduce()
        assert loss_a.item() == pytest.approx(2.0) and pred_a.grad.abs().sum().item() > 0.0
        assert reduced["loss"] == pytest.approx(1.0) and any(k.startswith("loss_action_sigma_") for k in reduced)

        for reverse_order in (False, True):
            mixed_buf = new_metric_buffer(
                None,
                torch.device("cpu"),
                ["transformer"],
                sigma_buckets=4,
                streams=("visual", "action"),
                sft_streams=("visual", "action"),
            )
            mixed_ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
            mixed_ctx.args.fsdp_supervised_streams = ["visual", "action"]
            mixed_ctx.args.log_loss_sigma_bucket = 4
            joint_step = (
                prepared_a,
                {
                    "target": {"visual": torch.zeros(1, 2), "action": torch.zeros(1, 2)},
                    "sigmas": {"visual": torch.tensor([0.5]), "action": torch.tensor([0.5])},
                },
                {"visual": torch.full((1, 2), 2.0), "action": torch.full((1, 2), 1.0)},
            )
            action_step = (
                prepared_a,
                {"target": {"action": torch.zeros(1, 2)}, "sigmas": {"action": torch.tensor([0.5])}},
                {"action": torch.full((1, 2), 3.0)},
            )
            steps = [action_step, joint_step] if reverse_order else [joint_step, action_step]
            for base_prep, extras, preds in steps:
                sft_loss_formula(
                    mixed_ctx,
                    base_pairs[:1],
                    dataclasses.replace(base_prep, extras=extras),
                    new_pred=preds,
                    old_pred=None,
                    ref_pred=None,
                    metrics=mixed_buf,
                    optim_step_idx=0,
                    train_output_inputs=[],
                )
            mixed_reduced = mixed_buf.reduce()
            assert mixed_reduced["loss"] == pytest.approx(7.0)
            assert mixed_reduced["loss_visual"] == pytest.approx(4.0)
            assert mixed_reduced["loss_action"] == pytest.approx(5.0)
            assert mixed_reduced["loss_action_sigma_0.5_0.75"] == pytest.approx(5.0)

        for reverse_order in (False, True):
            opt_audio_cfg = _SingleConfig()
            opt_audio_cfg.forward_extra_streams = ("action",)
            opt_audio_ctx = _ctx({"transformer": nn.Identity()}, config=opt_audio_cfg)
            opt_audio_ctx.args.fsdp_supervised_streams = ["visual", "audio"]
            opt_audio_ctx.args.log_loss_sigma_bucket = 4
            opt_buf = new_metric_buffer(
                None,
                torch.device("cpu"),
                ["transformer"],
                sigma_buckets=4,
                streams=("visual", "audio"),
                sft_streams=("visual", "audio"),
            )
            va_step = (
                {
                    "target": {"visual": torch.zeros(1, 2), "audio": torch.zeros(1, 2)},
                    "sigmas": {"visual": torch.tensor([0.5]), "audio": torch.tensor([0.5])},
                },
                {"visual": torch.full((1, 2), 2.0), "audio": torch.full((1, 2), 1.0)},
            )
            v_only_step = (
                {"target": {"visual": torch.zeros(1, 2)}, "sigmas": {"visual": torch.tensor([0.5])}},
                {"visual": torch.full((1, 2), 1.0)},
            )
            for extras, preds in [v_only_step, va_step] if reverse_order else [va_step, v_only_step]:
                sft_loss_formula(
                    opt_audio_ctx,
                    base_pairs[:1],
                    dataclasses.replace(prepared_a, extras=extras),
                    new_pred=preds,
                    old_pred=None,
                    ref_pred=None,
                    metrics=opt_buf,
                    optim_step_idx=0,
                    train_output_inputs=[],
                )
            opt_reduced = opt_buf.reduce()
            assert opt_reduced["loss_visual"] == pytest.approx(2.5)
            assert opt_reduced["loss_visual_sigma_0.5_0.75"] == pytest.approx(2.5)
            assert opt_reduced["loss_audio"] == pytest.approx(1.0)

        audio_cfg = _SingleConfig()
        audio_cfg.primary_stream = "audio"
        audio_ctx = _ctx({"transformer": nn.Identity()}, config=audio_cfg)
        batch_au = [
            {"latent": {"audio": p["latent"]["visual"].clone()}, "cond_kwargs": dict(p["cond_kwargs"])}
            for p in base_pairs
        ]
        batch_aa = [
            {
                "latent": {"action": torch.randn(16, 2, 4, 4), "audio": p["latent"]["audio"].clone()},
                "cond_kwargs": dict(p["cond_kwargs"]),
            }
            for p in batch_au
        ]
        prep_au = sft_batch(audio_ctx, batch_au, microbatch_id=0, optim_step_idx=0)
        prep_aa = sft_batch(audio_ctx, batch_aa, microbatch_id=0, optim_step_idx=0)
        assert torch.equal(prep_aa.timesteps["audio"], prep_au.timesteps["audio"])
        assert torch.equal(prep_aa.extras["target"]["audio"], prep_au.extras["target"]["audio"])

        missing_shift_ctx = _ctx({"transformer": nn.Identity()}, config=audio_cfg)
        missing_shift_ctx.args.fsdp_flow_shift = {"action": 6.0}
        with pytest.raises(ValueError, match="audio --fsdp-flow-shift"):
            sft_batch(missing_shift_ctx, batch_aa, microbatch_id=0, optim_step_idx=0)

        action_only_ctx = _ctx({"transformer": nn.Identity()})
        action_only_ctx.args.fsdp_supervised_streams = ["action"]
        with pytest.raises(ValueError, match="fsdp-supervised-streams.*target.*predicted"):
            sft_loss_formula(
                action_only_ctx,
                batch_au,
                prep_au,
                new_pred={"action": torch.zeros_like(prep_au.extras["target"]["audio"])},
                old_pred=None,
                ref_pred=None,
                metrics=_Metrics(),
                optim_step_idx=0,
                train_output_inputs=[],
            )

        act_args = _parse_sft_cli(monkeypatch, _make_sft_cli_cfg("action"), "--fsdp-flow-shift 6")
        assert (act_args.primary_stream, act_args.fsdp_flow_shift, act_args.fsdp_supervised_streams) == (
            "action",
            {"action": 6.0},
            ["action"],
        )
        wan_args = _parse_sft_cli(
            monkeypatch, _make_sft_cli_cfg("visual"), "--fsdp-flow-shift 3 --fsdp-supervised-streams visual,audio"
        )
        assert (wan_args.fsdp_flow_shift, wan_args.fsdp_supervised_streams) == ({"visual": 3.0}, ["visual", "audio"])

        vis_ext_args = _parse_sft_cli(
            monkeypatch, _make_sft_cli_cfg("visual", ("action",)), "--fsdp-flow-shift visual=3,audio=1,action=2"
        )
        assert vis_ext_args.fsdp_supervised_streams == ["visual", "audio"]
        av_ctx = _ctx({"transformer": nn.Identity()}, config=_SingleConfig())
        av_ctx.args.fsdp_supervised_streams = vis_ext_args.fsdp_supervised_streams
        av_row = _joint_batch(1)
        av_prep = sft_batch(av_ctx, av_row, microbatch_id=0, optim_step_idx=0)
        audio_w = torch.tensor(1.0, requires_grad=True)
        av_loss = sft_loss_formula(
            av_ctx,
            av_row,
            av_prep,
            new_pred={
                "visual": av_prep.extras["target"]["visual"],
                "audio": av_prep.extras["target"]["audio"] + 2.0 * audio_w,
            },
            old_pred=None,
            ref_pred=None,
            metrics=_Metrics(),
            optim_step_idx=0,
            train_output_inputs=[],
        )
        av_loss.backward()
        assert av_loss.item() == pytest.approx(4.0) and audio_w.grad.item() == pytest.approx(8.0)

        from miles.backends.fsdp_utils.configs.ltx import LTXTrainPipelineConfig

        for ltx_flags in (
            "--rollout-patch-group ltx --fsdp-flow-shift 5",
            "--rollout-patch-group ltx --fsdp-flow-shift 5 --fsdp-supervised-streams visual,audio",
        ):
            ltx_args = _parse_sft_cli(monkeypatch, LTXTrainPipelineConfig, ltx_flags, task="t2v")
            assert (ltx_args.fsdp_flow_shift, ltx_args.fsdp_supervised_streams) == (
                {"visual": 5.0},
                ["visual", "audio"],
            )

        for nonvis_flags, expected_streams in (
            ("--fsdp-flow-shift 6", ["action", "audio"]),
            ("--fsdp-flow-shift 6 --fsdp-supervised-streams action,audio", ["action", "audio"]),
            ("--fsdp-flow-shift 6 --fsdp-supervised-streams action", ["action"]),
        ):
            act_sub_args = _parse_sft_cli(monkeypatch, _make_sft_cli_cfg("action", ("audio",)), nonvis_flags)
            assert (act_sub_args.fsdp_flow_shift, act_sub_args.fsdp_supervised_streams) == (
                {"action": 6.0},
                expected_streams,
            )

        for cfg_cls, flags, err_match in (
            (
                _make_sft_cli_cfg("action"),
                "--fsdp-flow-shift action=6,audio=3 --fsdp-supervised-streams action,audio",
                "names only action",
            ),
            (
                _make_sft_cli_cfg("action", ("audio",)),
                "--fsdp-flow-shift visual=6",
                "action --fsdp-flow-shift",
            ),
            (
                _make_sft_cli_cfg("action", ("audio",)),
                "--fsdp-flow-shift audio=3 --fsdp-supervised-streams action,audio",
                "action --fsdp-flow-shift",
            ),
            (
                _make_sft_cli_cfg("visual", ("action",)),
                "--fsdp-flow-shift 3 --fsdp-supervised-streams visual,action",
                "action --fsdp-flow-shift",
            ),
            (_make_sft_cli_cfg("action", beta=(1_000_001.0, 1.0)), "--fsdp-flow-shift 6", "sft_beta_alpha_beta"),
        ):
            with pytest.raises(ValueError, match=err_match):
                _parse_sft_cli(monkeypatch, cfg_cls, flags)

    def test_continuous_beta_timestep_sampling(self):
        import miles.backends.fsdp_utils.loss_hub.dmd2 as dmd2
        from miles.backends.fsdp_utils.configs.sd3 import SD3TrainPipelineConfig
        from miles.backends.fsdp_utils.configs.train_pipeline_config import TrainPipelineConfig
        from miles.utils.types import CondKwargs, DenoisingEnv

        assert TrainPipelineConfig.sft_beta_alpha_beta is None
        cfg_single = _SingleConfig()
        cfg_single.sft_beta_alpha_beta = (1.5, 1.0)
        ctx = _ctx({"transformer": nn.Identity()}, config=cfg_single)
        ctx.args.fsdp_supervised_streams = ["visual", "audio", "action"]
        batch = [
            {"latent": {"action": torch.randn(16, 2, 4, 4)}, "cond_kwargs": _batch(1)[0]["cond_kwargs"]}
            for _ in range(16)
        ]
        prepared = sft_batch(ctx, batch, microbatch_id=0, optim_step_idx=0)
        grid = FlowNoiseSchedule.shifted(FLOW_SHIFTS["action"], NUM_TRAIN_TIMESTEPS)
        sigmas = prepared.extras["sigmas"]["action"]
        assert not (set(sigmas.tolist()) <= set(grid.sigmas.tolist()))
        x0 = torch.stack([pair["latent"]["action"] for pair in batch]).float()
        assert torch.allclose(
            prepared.latents["action"],
            x0 + sigmas.view(-1, 1, 1, 1, 1) * prepared.extras["target"]["action"],
            atol=1e-5,
        )

        class _ShortGridConfig(_Config):
            num_train_timesteps = 10
            sft_beta_alpha_beta = (1.0, 1.0)

            def component_for_timestep(self, timestep):
                return "served" if timestep >= 1.0 else "lower"

        short_cfg = _ShortGridConfig()
        short_ctx = DiffusionLossContext(
            models={"served": nn.Identity(), "lower": nn.Identity()},
            train_pipeline_config=short_cfg,
            sde_backends={},
            args=Namespace(
                seed=42, log_loss_sigma_bucket=0, fsdp_flow_shift={"visual": 1.0}, fsdp_supervised_streams=["visual"]
            ),
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
            rollout_id=3,
            dp_rank=0,
        )
        short_rows = _batch(256)
        for bounds in (None, (0, 9)):
            short_out = sft_batch(short_ctx, short_rows, microbatch_id=0, optim_step_idx=0, grid_index_range=bounds)
            assert short_out.component_name == "served"
            assert all(
                short_cfg.component_for_timestep(float(t)) == "served" for t in short_out.timesteps["visual"].tolist()
            )

        dual_cfg = _Config()
        dual_cfg.sft_beta_alpha_beta = (1.5, 1.0)
        dual_ctx = _ctx({"transformer": nn.Identity(), "transformer_2": nn.Identity()}, config=dual_cfg)
        visual_batch = _batch(32)
        picked = set()
        for slot in range(6):
            dual_prep = sft_batch(dual_ctx, visual_batch, microbatch_id=slot, optim_step_idx=0)
            picked.add(dual_prep.component_name)
            assert all(
                dual_cfg.component_for_timestep(float(t)) == dual_prep.component_name
                for t in dual_prep.timesteps["visual"]
            )
        assert picked == {"transformer", "transformer_2"}

        class _DisjointBandConfig(_Config):
            sft_beta_alpha_beta = (1.5, 1.0)

            def component_for_timestep(self, timestep):
                return "band" if (timestep >= 850.0 or 300.0 <= timestep <= 500.0) else "other"

        band_cfg = _DisjointBandConfig()
        band_ts = (
            sft_batch(_ctx({"band": nn.Identity()}, config=band_cfg), _batch(64), microbatch_id=0, optim_step_idx=0)
            .timesteps["visual"]
            .tolist()
        )
        assert all(band_cfg.component_for_timestep(float(t)) == "band" for t in band_ts)
        assert any(t >= 850.0 for t in band_ts) and any(300.0 <= t <= 500.0 for t in band_ts)

        sd3_cfg = SD3TrainPipelineConfig()
        sd3_cfg.sft_beta_alpha_beta = (1.5, 1.0)
        critic_ctx = DiffusionLossContext(
            models={"transformer": nn.Identity()},
            train_pipeline_config=sd3_cfg,
            sde_backends={},
            args=Namespace(
                seed=7,
                micro_batch_size=2,
                num_steps_per_rollout=3,
                fsdp_flow_shift={"visual": FLOW_SHIFT},
                fsdp_supervised_streams=["visual"],
                log_loss_sigma_bucket=0,
                dmd2_teacher_guidance_scale=1.0,
                dmd2_score_sigma_range=[0.1, 0.5],
                dmd2_critic_loss_space="velocity",
                dmd2_critic_scoring="reuse-critic-step",
            ),
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
            rollout_id=4,
            dp_rank=0,
        )
        pairs = [
            {
                "x0": {"visual": torch.randn(2, 4, 4)},
                "denoising_env": DenoisingEnv(
                    pos_cond_kwargs=CondKwargs(
                        encoder_hidden_states=[torch.ones(1, 3, 8)], pooled_projections=[torch.zeros(1, 8)]
                    ),
                    neg_cond_kwargs=None,
                ),
                "sample_index": i,
            }
            for i in range(32)
        ]
        critic_sigmas = dmd2.prepare_critic_batch(critic_ctx, pairs, microbatch_id=0, optim_step_idx=2).actor.extras[
            "sigmas"
        ]["visual"]
        unshifted = critic_sigmas / (FLOW_SHIFT - (FLOW_SHIFT - 1.0) * critic_sigmas)
        assert not (
            set(critic_sigmas.tolist())
            <= set(FlowNoiseSchedule.shifted(FLOW_SHIFT, NUM_TRAIN_TIMESTEPS).sigmas.tolist())
        )
        assert bool(torch.all((unshifted >= 0.1 - 1e-6) & (unshifted <= 0.5 + 1e-6)))

        single_bin = sft_batch(ctx, _batch(16), microbatch_id=0, optim_step_idx=0, grid_index_range=(0, 0))
        shifted_bin = sft_batch(ctx, _batch(16), microbatch_id=0, optim_step_idx=0, grid_index_range=(250, 250))
        assert torch.equal(single_bin.timesteps["visual"], torch.full((16,), 1000.0))
        assert torch.equal(shifted_bin.timesteps["visual"], torch.full((16,), 900.0))

        tiny_ctx = _ctx({"transformer": nn.Identity()}, config=cfg_single)
        tiny_ctx.args.fsdp_flow_shift = {"visual": 1e-20}
        tiny_bin = sft_batch(tiny_ctx, _batch(16), microbatch_id=0, optim_step_idx=0, grid_index_range=(0, 0))
        assert torch.equal(tiny_bin.timesteps["visual"], torch.full((16,), 1000.0))
        assert bool(torch.isfinite(tiny_bin.latents["visual"]).all())

        class _FineGapConfig(_Config):
            num_train_timesteps = 10
            sft_beta_alpha_beta = (1.0, 1.0)

            def component_for_timestep(self, timestep):
                return "transformer_2" if 4.1 < timestep < 4.9 else "transformer"

        fine_cfg = _FineGapConfig()
        fine_ctx = DiffusionLossContext(
            models={"transformer": nn.Identity()},
            train_pipeline_config=fine_cfg,
            sde_backends={},
            args=Namespace(
                seed=42, log_loss_sigma_bucket=0, fsdp_flow_shift={"visual": 1.0}, fsdp_supervised_streams=["visual"]
            ),
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
            rollout_id=3,
            dp_rank=0,
        )
        fine_ts = sft_batch(fine_ctx, _batch(512), microbatch_id=0, optim_step_idx=0).timesteps["visual"].tolist()
        assert all(fine_cfg.component_for_timestep(float(t)) == "transformer" for t in fine_ts)
        assert set(fine_ts).isdisjoint({float(i) for i in range(1, 11)})

        class _AdjacentPointsConfig(_FineGapConfig):
            def component_for_timestep(self, timestep):
                return "transformer" if timestep in (5.0, 6.0) else "transformer_2"

        end_cfg = _AdjacentPointsConfig()
        end_ctx = dataclasses.replace(fine_ctx, train_pipeline_config=end_cfg)
        end_ts = sft_batch(end_ctx, _batch(32), microbatch_id=0, optim_step_idx=0).timesteps["visual"].tolist()
        assert set(end_ts) <= {5.0, 6.0}

    @pytest.mark.parametrize(
        "alpha_beta,expect_error,check_kind",
        [
            ((math.nextafter(0.0, 1.0), math.nextafter(0.0, 1.0)), False, "narrow"),
            ((1e-308, 1e-308), False, "narrow"),
            ((math.nextafter(0.0, 1.0), 2.0), False, "low_end"),
            ((2.0, math.nextafter(0.0, 1.0)), False, "high_end"),
            ((0.0001, 0.0001), False, "narrow"),
            ((0.01, 0.01), False, "wide"),
            ((1.5, 1.0), False, "finite"),
            ((1_000_000.0, 1_000_000.0), False, "mid"),
            ((0.0, 1.0), True, ""),
            ((1_000_001.0, 1.0), True, ""),
            ((1.0,), True, ""),
            ((True, 1.0), True, ""),
            ((float("nan"), 1.0), True, ""),
        ],
    )
    def test_beta_concentration_boundaries(self, alpha_beta, expect_error, check_kind):
        cfg = _SingleConfig()
        cfg.sft_beta_alpha_beta = alpha_beta
        ctx = DiffusionLossContext(
            models={"transformer": nn.Identity()},
            train_pipeline_config=cfg,
            sde_backends={},
            args=Namespace(
                seed=42, log_loss_sigma_bucket=0, fsdp_flow_shift={"visual": 1.0}, fsdp_supervised_streams=["visual"]
            ),
            forward_dtype=torch.float32,
            device=torch.device("cpu"),
            rollout_id=3,
            dp_rank=0,
        )
        n_rows = 4096 if check_kind in ("narrow", "wide") else 64
        rows = [
            {"latent": {"visual": torch.zeros(1)}, "cond_kwargs": {"encoder_hidden_states": torch.zeros(1, 1, 1)}}
            for _ in range(n_rows)
        ]
        if expect_error:
            with pytest.raises(ValueError, match="sft_beta_alpha_beta"):
                sft_batch(ctx, rows, microbatch_id=0, optim_step_idx=0)
            return
        out = sft_batch(ctx, rows, microbatch_id=0, optim_step_idx=0)
        sigmas = out.extras["sigmas"]["visual"]
        assert bool(torch.isfinite(out.timesteps["visual"]).all() and torch.isfinite(out.latents["visual"]).all())
        if check_kind == "narrow":
            assert int(((sigmas >= 0.49) & (sigmas <= 0.51)).sum().item()) <= 2
            assert int((sigmas < 0.05).sum().item()) > 1800 and int((sigmas > 0.95).sum().item()) > 1800
        elif check_kind == "wide":
            assert int(((sigmas >= 0.4) & (sigmas <= 0.6)).sum().item()) < 40
            assert int((sigmas < 0.05).sum().item()) > 1500 and int((sigmas > 0.95).sum().item()) > 1500
        elif check_kind == "low_end":
            assert torch.allclose(sigmas, torch.full_like(sigmas, 0.001999), atol=1e-6)
        elif check_kind == "high_end":
            assert torch.allclose(sigmas, torch.full_like(sigmas, 0.999001), atol=1e-6)
        elif check_kind == "mid":
            assert bool(((sigmas >= 0.49) & (sigmas <= 0.51)).all())


def _make_sft_cli_cfg(primary, extras=(), beta=None):
    class _CliCfg:
        model_backend_path = "external.Backend"
        primary_stream = primary
        forward_extra_streams = extras
        sft_beta_alpha_beta = beta
        supports_cfg_training = False
        tasks = ("vla",)

        @classmethod
        def validate_args(cls, cli_args):
            pass

    return _CliCfg


def _parse_sft_cli(monkeypatch, cfg_cls, extra_cli="", *, task="vla"):
    import shlex
    import sys

    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.backends.fsdp_utils.configs import train_pipeline_config
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    monkeypatch.setattr(train_pipeline_config, "get_train_pipeline_config_cls", lambda family: cfg_cls)
    cli = (
        f"test --hf-checkpoint external-ckpt --diffusion-model-family custom --diffusion-task {task} "
        "--train-only --loss-type sft_loss --prompt-data dataset.jsonl "
        "--rollout-function-path external.generate --diffusion-guidance-scale 1.0 "
        "--rollout-batch-size 1 --global-batch-size 1 --num-rollout 1 "
        "--actor-num-gpus-per-node 1 --micro-batch-size 1 "
        "--custom-convert-samples-to-train-data-path external.convert "
        "--custom-rollout-log-function-path external.log " + extra_cli
    )
    monkeypatch.setattr(sys, "argv", shlex.split(cli))
    parsed = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(parsed)
    miles_validate_args(parsed)
    return parsed


def _gloo_mixed_expert_worker(rank, init_file, out_file):
    import datetime
    import json
    import os

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=30)
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        records = []
        for label, streams_per_rank, shared_shifts, slot in (
            ("homogeneous", (("visual",), ("visual",)), {"visual": 3.0}, 0),
            ("mixed", (("visual", "audio"), ("audio",)), {"visual": 12.0, "audio": 3.0}, 2),
            ("equal", (("visual", "audio"), ("audio",)), {"visual": 3.0, "audio": 3.0}, 0),
        ):
            models = {}
            for name, weight in (("transformer", 1.0), ("transformer_2", 7.0)):
                linear = nn.Linear(2, 2, bias=False)
                nn.init.constant_(linear.weight, weight)
                models[name] = fully_shard(linear, mesh=mesh)
            ctx = _ctx(models, dp_rank=rank)
            ctx.args.fsdp_flow_shift = dict(shared_shifts)
            local_streams = streams_per_rank[rank]
            local_batch = [
                {
                    "latent": {s: torch.tensor([0.5, -1.0]) for s in local_streams},
                    "cond_kwargs": {"encoder_hidden_states": torch.ones(1, 6, 8)},
                }
            ]
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                prepared = prepare_sft_batch(ctx, local_batch, microbatch_id=slot, optim_step_idx=0).actor
            bcast_count = sum(e.count for e in prof.key_averages() if "broadcast" in e.key.lower())
            out = prepared.model(torch.ones(1, 2))
            out.sum().backward()
            choices = [None, None]
            values = [None, None]
            bcasts = [None, None]
            dist.all_gather_object(choices, prepared.component_name)
            dist.all_gather_object(values, out.detach().tolist()[0])
            dist.all_gather_object(bcasts, bcast_count)
            records.append((label, choices, values, bcasts))
        if rank == 0:
            with open(out_file, "w", encoding="utf-8") as handle:
                json.dump(records, handle)
    finally:
        dist.destroy_process_group()
