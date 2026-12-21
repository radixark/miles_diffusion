"""--loss-type dmd2 defaults and validation; validation rejects what DMD2 cannot run and never fills args.

    defaults      ──► the expand path, --critic-load = --teacher-load, --critic-lr = --lr, unless the user
                      set them; no hook path: the loss hub selects the generator's and the critic's hooks by role
    critic group  ──► scores with --teacher-load (no adapters), noises every stream the forward reads on its own
                      --fsdp-flow-shift grid, scores in a 0 <= MIN < MAX <= 1 --dmd2-score-sigma-range,
                      takes --dmd2-critic-steps-per-rollout steps over each DP shard
    other losses  ──► --critic-load / --critic-lr / --dmd2-pdmd have no consumer and are rejected
    teacher score ──► CFG --dmd2-teacher-guidance-scale >= 1
    actor         ──► unguided rollouts, one step per rollout, no old-log-prob recompute (no ratio)
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.utils.arguments import (
    resolve_dmd2_rollout_step_grids,
    rollout_merges_lora,
    rollout_skips_dit,
    set_default_diffusion_args,
    validate_dmd2_args,
    validate_flow_shifts,
)


def _args(**overrides):
    values = dict(
        loss_type="dmd2",
        critic_load="teacher",
        critic_lr=1e-6,
        teacher_load="teacher",
        teacher_lora_adapter_paths=None,
        dmd2_teacher_guidance_scale=4.5,
        dmd2_critic_steps_per_rollout=5,
        dmd2_score_sigma_range=[0.02, 0.98],
        fsdp_flow_shift={"visual": 3.0},
        primary_stream="visual",
        forward_extra_streams=[],
        diffusion_guidance_scale=1.0,
        diffusion_true_cfg_scale=None,
        use_lora=False,
        ref_mode="none",
        diffusion_recompute_old_log_prob=False,
        num_steps_per_rollout=1,
        global_batch_size=40,
        micro_batch_size=1,
        actor_num_gpus_per_node=4,
        actor_num_nodes=1,
        sequence_parallel_size=2,
        dmd2_backward_simulation="engine",
        dmd2_skip_engine_denoising=False,
        rollout_weights="actor",
    )
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize(
    ("user", "expected"),
    [({}, ("teacher", 2e-6)), ({"critic_load": "critic-init", "critic_lr": 8e-6}, ("critic-init", 8e-6))],
)
def test_dmd2_critic_defaults_to_the_teacher_and_the_actor_lr(user, expected):
    args = Namespace(
        sglang_tp_size=1,
        sglang_sp_degree=None,
        sglang_enable_cfg_parallel=False,
        rollout_num_gpus_per_engine=1,
        loss_type="dmd2",
        custom_expand_samples_to_train_pairs_path=None,
        ref_mode=None,
        diffusion_kl_beta={None: 0.0},
        teacher_load="teacher",
        lr=2e-6,
        **{"critic_load": None, "critic_lr": None, **user},
    )
    set_default_diffusion_args(args)
    assert (args.critic_load, args.critic_lr) == expected


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("critic_load", "critic-init", "configure the critic group of --loss-type dmd2"),
        ("critic_lr", 8e-6, "configure the critic group of --loss-type dmd2"),
        ("dmd2_pdmd", True, "projects the student update of --loss-type dmd2"),
        ("dmd2_backward_simulation", "trainer", "picks who samples the student of --loss-type dmd2"),
        ("dmd2_skip_engine_denoising", True, "skips engine denoising of --loss-type dmd2"),
    ],
)
def test_dmd2_flags_without_dmd2_are_rejected(flag, value, message):
    unset = {
        "loss_type": "nft",
        "critic_load": None,
        "critic_lr": None,
        "dmd2_pdmd": False,
        "dmd2_backward_simulation": "engine",
        "dmd2_skip_engine_denoising": False,
    }
    with pytest.raises(ValueError, match=message):
        validate_dmd2_args(Namespace(**{**unset, flag: value}))
    validate_dmd2_args(Namespace(**unset))


def test_dmd2_fills_the_expand_path_and_touches_no_hook_path():
    args = Namespace(
        sglang_tp_size=1,
        sglang_sp_degree=None,
        sglang_enable_cfg_parallel=False,
        rollout_num_gpus_per_engine=1,
        loss_type="dmd2",
        custom_expand_samples_to_train_pairs_path=None,
        ref_mode=None,
        diffusion_kl_beta={None: 0.0},
        teacher_load="teacher",
        lr=2e-6,
        critic_load=None,
        critic_lr=None,
    )
    original = vars(args).copy()
    set_default_diffusion_args(args)
    # A Namespace without the hook path attributes: a default that wrote one would add a key here.
    assert vars(args) == {
        **original,
        "custom_expand_samples_to_train_pairs_path": "miles.ray.data_conversion_hub.dmd2.expand_samples_to_train_pairs",
        "critic_load": "teacher",
        "critic_lr": 2e-6,
        "ref_mode": "none",
    }


@pytest.mark.parametrize(
    ("backward_simulation", "skip_engine_denoising"), [("engine", False), ("trainer", False), ("trainer", True)]
)
def test_valid_dmd2_args_pass_unchanged(backward_simulation, skip_engine_denoising):
    args = _args(dmd2_backward_simulation=backward_simulation, dmd2_skip_engine_denoising=skip_engine_denoising)
    original = vars(args).copy()
    validate_dmd2_args(args)
    assert vars(args) == original


def _streams(args):
    return (args.primary_stream, *args.forward_extra_streams)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"forward_extra_streams": ["audio"], "fsdp_flow_shift": {"visual": 3.0, "audio": 1.5}},
        # Only DMD2 noises every stream: another loss takes the shifts it is given, or none.
        {"loss_type": "sft_loss", "forward_extra_streams": ["audio"]},
        {"loss_type": "policy_loss", "fsdp_flow_shift": None},
    ],
)
def test_flow_shifts_that_cover_what_the_loss_noises_pass(overrides):
    args = _args(**overrides)
    validate_flow_shifts(args, _streams(args))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"fsdp_flow_shift": None}, "shift for each of \\['visual'\\]"),
        ({"fsdp_flow_shift": {"audio": 3.0}}, "shift for each of \\['visual'\\]"),
        # The critic noises the audio it is fed too, so a shift for the visual stream alone is not enough.
        ({"forward_extra_streams": ["audio"]}, "shift for each of \\['visual', 'audio'\\]"),
        ({"fsdp_flow_shift": {"visual": -3.0}}, "must be finite and positive"),
        ({"loss_type": "sft_loss", "fsdp_flow_shift": {"visual": float("inf")}}, "must be finite and positive"),
    ],
)
def test_flow_shifts_that_cannot_noise_the_streams_are_rejected(overrides, message):
    args = _args(**overrides)
    with pytest.raises(ValueError, match=message):
        validate_flow_shifts(args, _streams(args))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"teacher_load": None}, "requires --teacher-load"),
        ({"dmd2_teacher_guidance_scale": None}, "--dmd2-teacher-guidance-scale >= 1"),
        ({"dmd2_teacher_guidance_scale": 0.5}, "--dmd2-teacher-guidance-scale >= 1"),
        ({"dmd2_score_sigma_range": [0.5, 0.5]}, "0 <= MIN < MAX <= 1"),
        ({"dmd2_score_sigma_range": [0.9, 0.1]}, "0 <= MIN < MAX <= 1"),
        ({"dmd2_score_sigma_range": [-0.1, 0.5]}, "0 <= MIN < MAX <= 1"),
        ({"dmd2_score_sigma_range": [0.5, 1.5]}, "0 <= MIN < MAX <= 1"),
        ({"diffusion_guidance_scale": 4.5}, "samples the student unguided"),
        ({"diffusion_true_cfg_scale": 4.5}, "samples the student unguided"),
        ({"teacher_lora_adapter_paths": ["teacher-adapter"]}, "drop --teacher-lora-adapter-path"),
        ({"ref_mode": "ref"}, "uses no reference model"),
        ({"diffusion_recompute_old_log_prob": True}, "not DMD2"),
        ({"num_steps_per_rollout": 2}, "one actor step per rollout"),
        ({"dmd2_critic_steps_per_rollout": 0}, "must be >= 1"),
        # 40 samples over 2 DP shards = 20 per shard, which 3 critic steps cannot split.
        ({"dmd2_critic_steps_per_rollout": 3}, "split each of the 2 DP shards"),
        # 20 per shard over 5 critic steps = 4 per step, which micro-batches of 8 cannot split.
        ({"micro_batch_size": 8}, "whole --micro-batch-size 8 micro-batches"),
        # The simulation steps one sample per forward, so a two-sample micro-batch would not replay it.
        ({"dmd2_backward_simulation": "trainer", "micro_batch_size": 2}, "set --micro-batch-size 1, got 2"),
        ({"dmd2_backward_simulation": "trainer", "rollout_weights": "ema"}, "does not support --rollout-weights ema"),
        ({"dmd2_skip_engine_denoising": True}, "add --dmd2-backward-simulation trainer"),
        (
            {"dmd2_backward_simulation": "trainer", "dmd2_skip_engine_denoising": True, "rm_type": "hps"},
            "cannot decode media for a reward model",
        ),
        (
            {
                "dmd2_backward_simulation": "trainer",
                "dmd2_skip_engine_denoising": True,
                "custom_rm_path": "pkg.rm",
            },
            "cannot decode media for a reward model",
        ),
    ],
)
def test_unsupported_dmd2_args_are_rejected(overrides, message):
    args = _args(**overrides)
    original = vars(args).copy()
    with pytest.raises(ValueError, match=message):
        validate_dmd2_args(args)
    assert vars(args) == original


def test_resolve_dmd2_rollout_step_grids_rejects_families_without_grids():
    from miles.backends.fsdp_utils.configs.sd3 import SD3TrainPipelineConfig

    args = _args(
        dmd2_backward_simulation="trainer",
        dmd2_skip_engine_denoising=True,
        diffusion_num_steps=4,
    )
    with pytest.raises(ValueError, match="does not rebuild the rollout's step grids"):
        resolve_dmd2_rollout_step_grids(args, SD3TrainPipelineConfig)


def test_resolve_dmd2_rollout_step_grids_checks_streams_lengths_and_h3_shift():
    import torch

    from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig

    h3_args = _args(
        primary_stream="visual",
        forward_extra_streams=["audio"],
        dmd2_backward_simulation="trainer",
        dmd2_skip_engine_denoising=True,
        diffusion_num_steps=4,
        diffusion_flow_shift=12.0,
        diffusion_audio_flow_shift=3.0,
        debug_rollout_only=True,
    )
    resolved = resolve_dmd2_rollout_step_grids(h3_args, H3TrainPipelineConfig)
    expected = H3TrainPipelineConfig.rollout_step_grids(h3_args)
    assert set(resolved) == {"visual", "audio"}
    for stream_name, (exp_t, exp_s) in expected.items():
        t_vals, s_vals = resolved[stream_name]
        assert torch.equal(torch.tensor(t_vals, dtype=torch.float32), exp_t)
        assert torch.equal(torch.tensor(s_vals, dtype=torch.float32), exp_s)

    missing_shift = _args(**{**vars(h3_args), "diffusion_flow_shift": None})
    with pytest.raises(ValueError, match="needs --diffusion-flow-shift"):
        resolve_dmd2_rollout_step_grids(missing_shift, H3TrainPipelineConfig)

    class _MissingStream:
        @classmethod
        def rollout_step_grids(cls, args):
            return {"visual": (torch.zeros(4), torch.zeros(5))}

    with pytest.raises(ValueError, match="did not return grids for streams \\['audio'\\]"):
        resolve_dmd2_rollout_step_grids(h3_args, _MissingStream)

    class _WrongLength:
        @classmethod
        def rollout_step_grids(cls, args):
            return {
                "visual": (torch.zeros(3), torch.zeros(4)),
                "audio": (torch.zeros(4), torch.zeros(5)),
            }

    with pytest.raises(ValueError, match="returned 3 timesteps and 4 sigmas for --diffusion-num-steps 4"):
        resolve_dmd2_rollout_step_grids(h3_args, _WrongLength)


def test_rollout_skips_dit_only_when_skipping_engine_denoising_without_eval():
    assert rollout_skips_dit(Namespace(dmd2_skip_engine_denoising=True, eval_interval=None)) is True
    assert rollout_skips_dit(Namespace(dmd2_skip_engine_denoising=True, eval_interval=10)) is False
    assert rollout_skips_dit(Namespace(dmd2_skip_engine_denoising=False, eval_interval=None)) is False

    base_lora = dict(use_lora=True, train_only=False, lora_ipc_weight_sync=True, colocate=True)
    assert rollout_merges_lora(Namespace(**base_lora, dmd2_skip_engine_denoising=True, eval_interval=None)) is False
    assert rollout_merges_lora(Namespace(**base_lora, dmd2_skip_engine_denoising=True, eval_interval=10)) is True
