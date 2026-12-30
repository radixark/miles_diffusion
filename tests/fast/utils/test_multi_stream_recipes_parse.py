"""The in-tree recipes whose forward reads several streams pass argument validation.

A run over several streams has to name the ones its main objective trains, so a recipe that forgot to would stop on
the launch node. Each recipe runs here with its launcher stubbed out, and the trainer arguments it builds are parsed
and validated as train_diffusion.py does.

    MiniMax H3 Flow-GRPO              video trained; audio rolled out as ode and fed
    MiniMax H3 DMD2                   both streams distilled, the critic's two shifts paired as the rollout's are
    its --reference renders           train nothing; the audio is rolled out as ode next to the video
    MiniMax H3 Ref2VA SFT             the DiT is read from the checkpoint's transformer_ref component
    MiniMax H3 Ref2VA Flow-GRPO       video trained, scored by a colocated DOVER++; audio rolled out as ode
    MAGI-2 Ref2VA DiffusionART-Flash  video trained, scored by a colocated DOVER++; audio rolled out as ode
    MAGI-2 T2VA/Ref2VA DMD2 LoRA      both streams distilled at 720p, 5 s, shifts 5.0 / 2.142857, TTUR 5
    LTX-2.3 --audio (family ltx_av)   both streams trained
    LTX-2.3         (family ltx)      one stream, nothing to name
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import importlib.util
import shlex
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from miles.backends.fsdp_utils.arguments import load_fsdp_args
from miles.backends.fsdp_utils.models.diffusers import installed_flash_attn
from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _trainer_args(
    monkeypatch: pytest.MonkeyPatch,
    script_name: str,
    *,
    execute_args: tuple = ("/prompts",),
    captured_launch: dict | None = None,
    **script_args,
) -> Namespace:
    script_path = SCRIPTS / f"{script_name}.py"
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    launched = {}
    monkeypatch.setattr(
        script.U, "execute_train", lambda train_args, **kwargs: launched.update(train_args=train_args, **kwargs)
    )
    script.execute(script.ScriptArgs(**script_args), *execute_args)
    if captured_launch is not None:
        captured_launch.update(launched)
    monkeypatch.setattr(sys, "argv", ["train_diffusion.py", *shlex.split(launched["train_args"])])
    args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(args)
    miles_validate_args(args)
    return args


def test_h3_flow_grpo_trains_the_video_and_rolls_audio_out_as_ode(monkeypatch):
    args = _trainer_args(monkeypatch, "run_diffusion_grpo_h3_t2va_2gpu", eval_interval=0)
    assert args.forward_extra_streams == ["audio"]
    assert args.fsdp_supervised_streams == ["visual"]
    assert args.diffusion_sde_type == {"visual": "sde", "audio": "ode"}
    # the recipe passes no --video-fps; the video is still 24 fps, which media rewards read
    assert args.video_fps == 24


@pytest.mark.parametrize("reference", ["", "teacher", "fasth3"])
def test_h3_dmd2_and_its_reference_renders_parse(monkeypatch, reference):
    args = _trainer_args(monkeypatch, "run_diffusion_dmd2_h3_t2va_16gpu_multinode", reference=reference)
    assert args.forward_extra_streams == ["audio"]
    assert args.fsdp_supervised_streams == (["visual"] if reference else ["visual", "audio"])
    assert args.diffusion_sde_type["audio"] == "ode"


def test_h3_ref2va_sft_reads_its_dit_from_the_ref2va_component(monkeypatch):
    """H3 rejects any other spelling, and a recipe is first parsed on the launch node of an 8-GPU run."""
    args = _trainer_args(monkeypatch, "run_diffusion_sft_h3_ref2va", execute_args=(), prompt_data="/data/ref2va.jsonl")
    assert args.update_weight_target_modules == ["transformer"]
    assert args.hf_checkpoint_components == {"transformer": "transformer_ref"}


def test_h3_ref2va_flow_grpo_trains_the_video_on_a_colocated_dover_reward(monkeypatch):
    # CPU CI has no flash_attn.cute; deterministic mode checks for it before any actor starts.
    monkeypatch.setattr(installed_flash_attn, "installed_flash_attn_takes_deterministic", lambda backend: True)
    args = _trainer_args(
        monkeypatch,
        "h3_multiref_compass/run_diffusion_grpo_h3_ref2va_16gpu_multinode",
        execute_args=("/prompts", "/weights/DOVER_plus_plus.pth"),
        eval_interval=0,
    )
    # H3's 16:9 canvas at short edge 384, 5 s
    assert (args.diffusion_height, args.diffusion_width, args.diffusion_output_num_frames) == (384, 672, 120)
    assert args.fsdp_supervised_streams == ["visual"]
    assert args.diffusion_sde_type == {"visual": "cps", "audio": "ode"}
    # one scored stream, so no per-stream log-prob weights
    assert args.diffusion_log_prob_weight is None
    # Every GPU is in the colocated placement group: a reward pool outside it would never be placed.
    assert args.rm_type == "dover" and args.dover_reward_colocate


def test_magi2_ref2va_art_trains_the_video_on_a_colocated_dover_reward(monkeypatch):
    args = _trainer_args(
        monkeypatch,
        "run_diffusion_art_magi2_ref2va_8gpu",
        execute_args=(Path("/rows"), "/dover.pth"),
        rollout_batch_size=8,
    )
    assert args.forward_extra_streams == ["audio"]
    assert args.fsdp_supervised_streams == ["visual"]
    assert args.diffusion_step_strategy_path.endswith("random_step_subset_and_return_last")
    assert (args.diffusion_num_sde_steps, args.diffusion_sde_window_range) == (2, "0,4")
    assert args.rm_type == "dover" and args.dover_reward_colocate
    assert args.lr == 3e-4


@pytest.mark.parametrize(
    ("audio", "streams", "supervised"),
    [(True, ["audio"], ["visual", "audio"]), (False, [], ["visual"])],
)
def test_ltx_trains_every_stream_it_rolls_out(monkeypatch, audio, streams, supervised):
    args = _trainer_args(monkeypatch, "run_diffusion_grpo_ltx23_sglang", audio=audio)
    assert args.forward_extra_streams == streams
    assert args.fsdp_supervised_streams == supervised
    assert set(args.diffusion_sde_type.values()) == {"cps"}
    assert args.video_fps == 24


@pytest.mark.parametrize("reference", ["", "teacher", "base4"])
def test_magi2_t2va_dmd2_distills_both_streams_at_720p_5s_with_pdmd(monkeypatch, reference):
    args = _trainer_args(
        monkeypatch,
        "run_diffusion_dmd2_magi2_t2va_8gpu",
        execute_args=("/prompts",),
        reference=reference,
    )
    assert args.forward_extra_streams == ["audio"]
    assert (args.diffusion_width, args.diffusion_height, args.diffusion_output_num_frames, args.video_fps) == (
        1280,
        720,
        126,
        25,
    )
    if reference:
        assert args.debug_rollout_only
        assert args.diffusion_eval_num_steps == (16 if reference == "teacher" else 4)
        return
    assert args.loss_type == "dmd2"
    assert args.fsdp_supervised_streams == ["visual", "audio"]
    assert args.diffusion_num_steps == 4
    assert args.dmd2_critic_steps_per_rollout == 5
    assert args.dmd2_pdmd is True
    assert args.fsdp_flow_shift == {"visual": 5.0, "audio": 2.142857}
    assert args.use_lora and args.teacher_from_lora_base and args.fsdp_frozen_params_in_forward_dtype
    assert args.lora_implementation == "native" and args.lora_forward == "merged"
    assert args.rm_type == "none"
    assert args.offload_train and args.offload_rollout_drop_weights


def test_magi2_t2va_dmd2_non_expert_lora_and_multinode_parse(monkeypatch):
    """Non-expert LoRA, multi-node Ray/output-dir guards, save-total-limit, and Hopper alloc conf parse cleanly."""
    from miles.backends.fsdp_utils.configs.magi2 import EXPERT_LORA_TARGETS, NON_EXPERT_LORA_TARGETS

    monkeypatch.delenv("MILES_SCRIPT_EXTERNAL_RAY", raising=False)
    with pytest.raises(ValueError, match="MILES_SCRIPT_EXTERNAL_RAY=1"):
        _trainer_args(
            monkeypatch,
            "run_diffusion_dmd2_magi2_t2va_8gpu",
            execute_args=("",),
            num_nodes=4,
            output_dir="/shared/runs",
            prompt_data="/data/ref2va_t2va_train.jsonl",
            eval_interval=0,
        )

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    with pytest.raises(ValueError, match="explicit --output-dir on shared storage"):
        _trainer_args(
            monkeypatch,
            "run_diffusion_dmd2_magi2_t2va_8gpu",
            execute_args=("",),
            num_nodes=4,
            prompt_data="/data/ref2va_t2va_train.jsonl",
            eval_interval=0,
        )

    launched_hopper: dict = {}
    args = _trainer_args(
        monkeypatch,
        "run_diffusion_dmd2_magi2_t2va_8gpu",
        execute_args=("",),
        captured_launch=launched_hopper,
        num_nodes=4,
        num_gpus=8,
        output_dir="/shared/runs",
        attention_backend="_flash_3",
        non_expert_lora_only=True,
        save_total_limit=20,
        prompt_data="/data/ref2va_t2va_train.jsonl",
        input_key="prompt",
        eval_interval=0,
    )
    assert args.actor_num_nodes == 4
    assert args.actor_num_gpus_per_node == 8
    assert args.rollout_num_gpus == 32
    assert args.expert_parallel_size == 8
    assert args.expert_fsdp_size == 4
    assert args.save_total_limit == 20
    assert launched_hopper["extra_env_vars"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert args.lora_target_modules == list(NON_EXPERT_LORA_TARGETS)
    assert set(args.lora_target_modules).isdisjoint(EXPERT_LORA_TARGETS)
    assert args.prompt_data == "/data/ref2va_t2va_train.jsonl"
    assert args.input_key == "prompt"

    launched_blackwell: dict = {}
    unlimited = _trainer_args(
        monkeypatch,
        "run_diffusion_dmd2_magi2_t2va_8gpu",
        execute_args=("/prompts",),
        captured_launch=launched_blackwell,
        attention_backend="_flash_4",
        save_total_limit=0,
    )
    assert unlimited.save_total_limit is None
    assert launched_blackwell["extra_env_vars"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"

    with pytest.raises(ValueError, match="--save-total-limit must be >= 0"):
        _trainer_args(
            monkeypatch,
            "run_diffusion_dmd2_magi2_t2va_8gpu",
            execute_args=("/prompts",),
            save_total_limit=-1,
        )


def test_magi2_t2va_dmd2_trainer_rollout_parses(monkeypatch):
    """Trainer rollout mode switches to --diffusion-task t2va, drops --offload-rollout-drop-weights, and skips VAEs."""
    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    args = _trainer_args(
        monkeypatch,
        "run_diffusion_dmd2_magi2_t2va_8gpu",
        execute_args=("",),
        num_nodes=4,
        num_gpus=8,
        output_dir="/shared/runs",
        attention_backend="_flash_3",
        rollout_denoise_backend="trainer",
        non_expert_lora_only=True,
        prompt_data="/data/ref2va_t2va_train.jsonl",
        input_key="prompt",
        eval_interval=0,
    )
    assert args.rollout_denoise_backend == "trainer"
    assert args.rollout_vae_load_mode == "none"
    assert args.diffusion_task == "t2va"
    assert args.offload_rollout_drop_weights is False
    assert args.expert_fsdp_size == 4

    with pytest.raises(ValueError, match="--rollout-denoise-backend must be"):
        _trainer_args(
            monkeypatch,
            "run_diffusion_dmd2_magi2_t2va_8gpu",
            execute_args=("/prompts",),
            rollout_denoise_backend="invalid",
        )


def test_magi2_ref2va_dmd2_trainer_rollout_parses(monkeypatch):
    """Ref2VA trainer-rollout mode resolves encoder_only VAE loading, 4x8 H200 expert FSDP, and rejects bad configs."""
    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    launched: dict = {}
    args = _trainer_args(
        monkeypatch,
        "run_diffusion_dmd2_magi2_t2va_8gpu",
        execute_args=("",),
        captured_launch=launched,
        num_nodes=4,
        num_gpus=8,
        output_dir="/shared/runs",
        attention_backend="_flash_3",
        diffusion_task="ref2va",
        rollout_denoise_backend="trainer",
        non_expert_lora_only=True,
        save_total_limit=20,
        width=896,
        height=512,
        prompt_data="/data/ref2va/magi2_ref2va/train.jsonl",
        input_key="prompt",
        eval_interval=0,
    )
    assert args.diffusion_task == "ref2va"
    assert args.rollout_denoise_backend == "trainer"
    assert args.rollout_vae_load_mode == "encoder_only"
    assert args.offload_rollout_drop_weights is False
    assert args.expert_fsdp_size == 4
    assert args.save_total_limit == 20
    assert launched["extra_env_vars"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert (args.diffusion_width, args.diffusion_height) == (896, 512)
    assert args.rm_type == "none"
    assert args.eval_interval is None

    with pytest.raises(ValueError, match="--diffusion-task must be"):
        _trainer_args(
            monkeypatch,
            "run_diffusion_dmd2_magi2_t2va_8gpu",
            execute_args=("",),
            diffusion_task="i2v",
            prompt_data="/data/ref2va.jsonl",
            eval_interval=0,
        )
    with pytest.raises(ValueError, match="requires --prompt-data"):
        _trainer_args(
            monkeypatch,
            "run_diffusion_dmd2_magi2_t2va_8gpu",
            execute_args=("",),
            diffusion_task="ref2va",
            eval_interval=0,
        )
    with pytest.raises(ValueError, match="pass --eval-interval 0"):
        _trainer_args(
            monkeypatch,
            "run_diffusion_dmd2_magi2_t2va_8gpu",
            execute_args=("",),
            diffusion_task="ref2va",
            prompt_data="/data/ref2va.jsonl",
            eval_interval=10,
        )
