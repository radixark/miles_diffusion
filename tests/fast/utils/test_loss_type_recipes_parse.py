"""One representative command line per --loss-type parses, takes its defaults and passes validation.

    policy_loss   Flow-GRPO SDE rollout
    nft           ODE rollout with --use-ema --rollout-weights ema
    sft_loss      --train-only with an external producer; the SFT prepare / loss hooks need no path
    dmd2          --teacher-load, ODE rollout stopped at a random step; the critic group's and the actor's hooks
                  come from the loss hub by role, so the trainer args carry no hook path
    art           DiffusionART: ODE rollout whose every step sde_window makes a train pair, two optimizer steps

Per-stream SDE settings and KL betas: one value for every stream, or one for each stream of the run, each named
once. One KL beta > 0 over ode and scored streams is rejected: their KL terms differ in scale. Any stream's beta > 0
turns on the lora_base reference by default.
The log-prob form the request asks for follows the SDE type; a custom step backend goes to the scored streams.
One rejected command line per validator shows the parser still calls it. A family's lora_implementation reaches
args, and native LoRA's rules run after a replayed rollout has turned the weight sync off.

--fsdp-supervised-streams names the streams the main objective trains: a rollout loss on a forward that reads one
stream trains it, on one that reads several it must name them. One --diffusion-sde-type value is every stream's;
Flow-GRPO trains exactly the streams rolled out with sde or cps, so a stream that is fed and not trained is written
out as ode.

A model whose forward reads an extra stream (the fake family echo_model) rolls it out under every rollout loss; SFT
sends no rollout request. NFT and DiffusionART still train the primary stream alone; DMD2 distills the streams it
names.
MiniMax H3 is such a model: its Flow-GRPO recipe trains the video and writes the audio stream out as ode; its DMD2
recipe distills both streams.

The run's extra streams come from the model config alone: the old flag, a key of that name in either config file
and the old config attribute are each an error.

--hf-checkpoint-component names the checkpoint component a trained module is read from; a module it does not list
reads the component of its own name. A malformed term, a module named twice and a module the run does not train are
each an error. MiniMax H3 trains its DiT as ``transformer`` for both tasks and asserts the component of the task.
An H3 Ref2VA Flow-GRPO command line on Ref2VA engines passes every validator.

The arguments pass through load_fsdp_args, set_default_diffusion_args and miles_validate_args exactly as parse_args
runs them, so a validator that reads a value the defaults no longer fill fails here, not on the launch node.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

import shlex
import sys
from argparse import Namespace

import pytest

from miles.backends.fsdp_utils.arguments import load_fsdp_args
from miles.backends.fsdp_utils.loss_hub import LOSS_HOOKS, get_loss_hooks
from miles.rollout.sglang_diffusion_rollout import build_rollout_sampling_params
from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args
from miles.utils.trainer_config import compute_trainer_args, compute_trainer_configs

COMMON_ARGV = (
    "test --hf-checkpoint checkpoint --diffusion-model-family sd3 --diffusion-task t2i --prompt-data prompts.jsonl "
    "--rollout-batch-size 4 --n-samples-per-prompt 2 --global-batch-size 8 --num-rollout 1 --num-steps-per-rollout 1 "
    "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 --micro-batch-size 1 "
    "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout --rm-type pickscore "
)
# The last --diffusion-model-family wins: this picks the fake family whose forward reads the stream "echo".
ECHO_MODEL = " --diffusion-model-family echo_model"
# With the stream echo fed and not trained, the dynamics each rollout loss gives the two streams.
SDE_TYPES = {"policy_loss": "main=sde,echo=ode", "nft": "ode", "dmd2": "ode", "art": "ode"}
# DMD2's critic noises every stream the forward reads, each through its own shift.
ECHO_FLOW_SHIFT = " --fsdp-flow-shift main=3.0,echo=1.5"
ARGV_BY_LOSS_TYPE = {
    "policy_loss": COMMON_ARGV + "--loss-type policy_loss --diffusion-sde-type sde",
    "nft": COMMON_ARGV
    + "--loss-type nft --diffusion-sde-type ode --diffusion-noise-level 0.0 --use-ema --rollout-weights ema",
    "sft_loss": (
        "test --hf-checkpoint checkpoint --diffusion-model-family wan2_2 --diffusion-task t2v --train-only "
        "--loss-type sft_loss --prompt-data dataset.yaml --rollout-function-path external.generate "
        "--fsdp-flow-shift 5 --rollout-batch-size 1 --global-batch-size 1 --num-rollout 1 "
        "--actor-num-gpus-per-node 1 --micro-batch-size 1 "
        "--custom-convert-samples-to-train-data-path external.convert "
        "--custom-rollout-log-function-path external.log"
    ),
    "dmd2": COMMON_ARGV
    + "--loss-type dmd2 --teacher-load teacher --dmd2-teacher-guidance-scale 1.0 --dmd2-critic-steps-per-rollout 2 "
    "--fsdp-flow-shift main=3.0 --diffusion-sde-type ode --diffusion-guidance-scale 1.0 --rm-type none "
    "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.stop_at_random_step",
    # The last --num-steps-per-rollout and --global-batch-size win: each optimizer step trains one of a prompt's two
    # samples.
    "art": COMMON_ARGV
    + "--loss-type art --diffusion-sde-type ode --diffusion-num-steps 4 --diffusion-num-sde-steps 4 "
    "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.sde_window "
    "--num-steps-per-rollout 2 --global-batch-size 4",
}


@pytest.fixture
def parse(monkeypatch: pytest.MonkeyPatch):
    from miles.backends.fsdp_utils.configs import train_pipeline_config

    class _FakePipelineConfig:
        model_backend_path = "external.Backend"
        primary_stream = "main"
        forward_extra_streams = ()
        supports_cfg_training = True
        tasks = ("t2i", "t2v")
        lora_target_modules = ("to_q",)
        lora_implementation = "peft"

        default_video_fps = None

        @classmethod
        def validate_args(cls, args: Namespace) -> None:
            pass

    class _FakeEchoPipelineConfig(_FakePipelineConfig):
        forward_extra_streams = ("echo",)

    configs = {"echo_model": _FakeEchoPipelineConfig}
    monkeypatch.setattr(
        train_pipeline_config, "get_train_pipeline_config_cls", lambda family: configs.get(family, _FakePipelineConfig)
    )

    def run(argv: str) -> Namespace:
        monkeypatch.setattr(sys, "argv", shlex.split(argv))
        args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
        set_default_diffusion_args(args)
        miles_validate_args(args)
        return args

    run.config = _FakePipelineConfig
    return run


@pytest.mark.parametrize("loss_type", list(ARGV_BY_LOSS_TYPE))
def test_each_loss_type_recipe_parses_and_validates(parse, loss_type):
    args = parse(ARGV_BY_LOSS_TYPE[loss_type])
    assert args.loss_type == loss_type


def test_the_video_fps_is_the_familys_default_unless_given(parse, monkeypatch):
    """Rewards cut clips and saved media play at args.video_fps; a rounded value would shift a 12.5 fps clock. The old
    --diffusion-fps spelling still sets it."""
    monkeypatch.setattr(parse.config, "default_video_fps", 24)
    assert parse(ARGV_BY_LOSS_TYPE["policy_loss"]).video_fps == 24
    assert parse(ARGV_BY_LOSS_TYPE["policy_loss"] + " --video-fps 12.5").video_fps == 12.5
    assert parse(ARGV_BY_LOSS_TYPE["policy_loss"] + " --diffusion-fps 30").video_fps == 30


def test_the_models_primary_stream_is_resolved_into_args(parse):
    """The rollout side keys train pairs by ``args.primary_stream``; left unresolved, it fails on the first GPU rollout."""
    assert parse(ARGV_BY_LOSS_TYPE["policy_loss"]).primary_stream == "main"


@pytest.mark.parametrize("loss_type", ["policy_loss", "custom_loss"])
def test_the_streams_the_models_forward_reads_are_resolved_into_args(parse, loss_type):
    """Rejecting custom_loss would lock out custom converters, which read the streams from Sample.extra_streams."""
    argv = ARGV_BY_LOSS_TYPE["policy_loss"].replace("--loss-type policy_loss", f"--loss-type {loss_type}")
    assert parse(argv + ECHO_MODEL + " --fsdp-supervised-streams main,echo").forward_extra_streams == ["echo"]
    assert parse(argv).forward_extra_streams == []


def test_the_removed_stream_flag_is_not_parsed(parse, capsys):
    """A flag argparse still swallowed would let an old audio-video command train the video-only family."""
    with pytest.raises(SystemExit):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"] + " --rollout-extra-streams echo")
    assert "unrecognized arguments: --rollout-extra-streams echo" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--config", "--custom-config-path"])
@pytest.mark.parametrize("key", ["rollout_extra_streams", "forward_extra_streams"])
def test_a_stream_list_typed_in_a_config_file_is_rejected(parse, tmp_path, flag, key):
    """--config sets every key the parser does not define, and the model's list would overwrite the typed one unseen;
    --custom-config-path overrides after validation, so the request would follow the file and the per-stream
    settings the model."""
    config = tmp_path / "config.yaml"
    config.write_text(f"{key}: [echo]\n")
    with pytest.raises(ValueError, match=key):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"] + f" {flag} {config}")


def test_a_config_that_still_declares_the_old_stream_attribute_is_rejected(parse, monkeypatch):
    """A custom config written for the flag would otherwise lose its extra stream without a word."""
    monkeypatch.setattr(parse.config, "trainable_extra_streams", ("echo",), raising=False)
    with pytest.raises(ValueError, match="trainable_extra_streams is now forward_extra_streams"):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"])


def test_h3_rolls_out_its_audio_stream_under_every_rollout_loss(parse, monkeypatch):
    """Without a controller on the audio stream, the trainer could not feed the forward the audio rows the rollout saw."""
    from miles.backends.fsdp_utils.configs import train_pipeline_config
    from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig

    monkeypatch.setattr(train_pipeline_config, "get_train_pipeline_config_cls", lambda family: H3TrainPipelineConfig)

    def h3(loss_type: str) -> str:
        return ARGV_BY_LOSS_TYPE[loss_type].replace("--diffusion-task t2i", "--diffusion-task t2va") + (
            " --diffusion-guidance-scale 1.0 --diffusion-height 768 --diffusion-width 1344"
            " --diffusion-output-num-frames 96"
        )

    args = parse(h3("policy_loss") + " --fsdp-supervised-streams visual --diffusion-sde-type visual=sde,audio=ode")
    assert args.forward_extra_streams == ["audio"]
    assert args.diffusion_sde_type == {"visual": "sde", "audio": "ode"}
    assert args.sde_step_backend_path.keys() == {"visual"}
    assert args.rollout_extra_stream_sde_args == {
        "audio": {"rollout_sde_type": "ode", "rollout_noise_level": 0.7, "rollout_log_prob_no_const": True}
    }
    assert build_rollout_sampling_params(args)["rollout_extra_streams"] == ["audio"]

    with pytest.raises(ValueError, match="name the ones the main objective trains"):
        parse(h3("policy_loss"))

    args = parse(
        h3("dmd2")
        + " --fsdp-supervised-streams visual --fsdp-flow-shift visual=3.0,audio=0.75 --diffusion-flow-shift 12.0"
    )
    assert build_rollout_sampling_params(args)["rollout_extra_streams"] == ["audio"]
    assert args.rollout_extra_stream_sde_args == {}


def test_h3_names_the_checkpoint_component_of_the_tasks_dit(parse, monkeypatch):
    """An old Ref2VA command, or one without the component, would train the t2va DiT or push to a module no engine has."""
    from miles.backends.fsdp_utils.configs import train_pipeline_config
    from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig

    monkeypatch.setattr(train_pipeline_config, "get_train_pipeline_config_cls", lambda family: H3TrainPipelineConfig)
    sft = ARGV_BY_LOSS_TYPE["sft_loss"].replace(
        "--fsdp-flow-shift 5", "--fsdp-flow-shift visual=8,audio=3 --diffusion-guidance-scale 1.0"
    )
    ref2va = sft.replace("--diffusion-task t2v", "--diffusion-task ref2va")
    t2va = sft.replace("--diffusion-task t2v", "--diffusion-task t2va")
    component = " --hf-checkpoint-component transformer=transformer_ref"

    args = parse(ref2va + component)
    assert args.update_weight_target_modules == ["transformer"]
    assert args.hf_checkpoint_components == {"transformer": "transformer_ref"}
    assert parse(t2va).hf_checkpoint_components == {"transformer": "transformer"}

    for argv in (ref2va, ref2va + " --update-weight-target-module transformer_ref"):
        with pytest.raises(ValueError, match="pass .* --hf-checkpoint-component transformer=transformer_ref, got"):
            parse(argv)
    with pytest.raises(ValueError, match="pass .* --hf-checkpoint-component transformer=transformer, got"):
        parse(t2va + component)


def test_an_h3_ref2va_flow_grpo_command_line_passes_validation(parse, monkeypatch):
    """A validator left SFT-only for ref2va would stop the run on the launch node."""
    from miles.backends.fsdp_utils.configs import train_pipeline_config
    from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig

    monkeypatch.setattr(train_pipeline_config, "get_train_pipeline_config_cls", lambda family: H3TrainPipelineConfig)
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"].replace("--diffusion-task t2i", "--diffusion-task ref2va")
        + " --diffusion-guidance-scale 1.0 --fsdp-supervised-streams visual --diffusion-sde-type visual=sde,audio=ode"
        + " --hf-checkpoint-component transformer=transformer_ref --sglang-model-variant ref2va"
        + " --diffusion-height 768 --diffusion-width 1344 --diffusion-output-num-frames 96"
    )
    assert args.diffusion_sde_type == {"visual": "sde", "audio": "ode"}


def test_every_trained_module_gets_a_checkpoint_component(parse):
    """The loader reads one entry per trained module: a module left out would fail there, on every rank."""
    argv = ARGV_BY_LOSS_TYPE["policy_loss"] + " --update-weight-target-module transformer,transformer_2"
    assert parse(argv).hf_checkpoint_components == {"transformer": "transformer", "transformer_2": "transformer_2"}
    assert parse(argv + " --hf-checkpoint-component transformer_2=low_noise").hf_checkpoint_components == {
        "transformer": "transformer",
        "transformer_2": "low_noise",
    }


@pytest.mark.parametrize(
    "value, message",
    [
        ("transformer_ref", "expected <module>=<component>"),
        ("transformer=", "expected <module>=<component>"),
        ("transformer=a=b", "expected <module>=<component>"),
        ("transformer=a,transformer=b", "a module is named twice"),
    ],
)
def test_a_malformed_checkpoint_component_term_is_rejected(parse, capsys, value, message):
    """A term read loosely would train another component's weights than the command shows."""
    with pytest.raises(SystemExit):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"] + f" --hf-checkpoint-component {value}")
    assert message in capsys.readouterr().err


def test_a_checkpoint_component_for_a_module_the_run_does_not_train_is_rejected(parse):
    """Ignored, a mistyped module name would leave the run on the weights of the default component."""
    with pytest.raises(ValueError, match=r"names \['transfomer'\], which --update-weight-target-module"):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"] + " --hf-checkpoint-component transfomer=transformer_ref")


@pytest.mark.parametrize("loss_type", ["policy_loss", "nft", "dmd2", "art"])
def test_a_rollout_run_over_one_stream_trains_that_stream(parse, loss_type):
    assert parse(ARGV_BY_LOSS_TYPE[loss_type]).fsdp_supervised_streams == ["main"]


def test_a_rollout_run_over_several_streams_must_name_the_supervised_ones(parse):
    """A default would decide for the user which streams the main objective trains."""
    with pytest.raises(ValueError, match="name the ones the main objective trains"):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"] + " --diffusion-model-family echo_model")


@pytest.mark.parametrize(
    "supervised",
    [
        pytest.param("other", id="a stream the forward does not read"),
        pytest.param("main,main", id="a stream named twice"),
    ],
)
def test_supervised_streams_are_streams_the_forward_reads(parse, supervised):
    with pytest.raises(ValueError, match=r"names streams _FakeEchoPipelineConfig's forward reads, \['main', 'echo'\]"):
        parse(
            ARGV_BY_LOSS_TYPE["policy_loss"]
            + f" --diffusion-model-family echo_model --fsdp-supervised-streams {supervised}"
        )


def test_a_stream_that_is_fed_and_not_trained_is_written_out_as_ode(parse):
    """One --diffusion-sde-type value is every stream's. Filling ode into the stream the user left unsupervised would
    put a value nobody typed into the request, so the command line has to say it."""
    argv = ARGV_BY_LOSS_TYPE["policy_loss"] + ECHO_MODEL + " --fsdp-supervised-streams main"
    with pytest.raises(ValueError, match=r"rolls \['echo'\] out as sde or cps.*fed and not trained rolls out as ode$"):
        parse(argv)

    args = parse(argv + " --diffusion-sde-type main=sde,echo=ode")
    assert args.diffusion_sde_type == {"main": "sde", "echo": "ode"}
    assert args.sde_step_backend_path == {"main": "miles.backends.fsdp_utils.sde_step_backend.FlowSdeStepBackend"}
    assert args.rollout_extra_stream_sde_args["echo"]["rollout_sde_type"] == "ode"


def test_a_custom_loss_the_launcher_cannot_import_parses_when_its_streams_agree(parse):
    """The stream checks look the loss formula up only when the streams disagree: a hook module that only the
    trainers can import must not be loaded at parse time."""
    custom = "--loss-type custom_loss --custom-loss-function-path not_installed.losses.formula"
    parse(ARGV_BY_LOSS_TYPE["policy_loss"].replace("--loss-type policy_loss", custom))


def test_every_stream_of_the_run_gets_the_sde_settings(parse):
    """A stream missing from these maps raises a KeyError on the first rollout request or training step."""
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"]
        + " --diffusion-noise-level 0.4 --diffusion-model-family echo_model --fsdp-supervised-streams main,echo"
    )
    assert args.diffusion_sde_type == {"main": "sde", "echo": "sde"}
    assert args.diffusion_noise_level == {"main": 0.4, "echo": 0.4}
    assert args.diffusion_log_prob_no_const == {"main": False, "echo": False}
    backend = "miles.backends.fsdp_utils.sde_step_backend.FlowSdeStepBackend"
    assert args.sde_step_backend_path == {"main": backend, "echo": backend}
    # The echo stream inherits the primary's settings, so the request sends it none of its own.
    assert args.rollout_extra_stream_sde_args == {}


def test_an_extra_stream_differing_only_in_noise_level_is_sent_its_own(parse):
    """Comparing only the dynamics would send no override: the engine would roll the stream out at the primary's noise
    level while the loss scores it at its own, and with no override nothing checks the echo."""
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"]
        + " --diffusion-model-family echo_model --fsdp-supervised-streams main,echo --diffusion-noise-level main=0.7,echo=0.3"
    )
    assert args.rollout_extra_stream_sde_args == {
        "echo": {"rollout_sde_type": "sde", "rollout_noise_level": 0.3, "rollout_log_prob_no_const": False}
    }


def test_the_sde_defaults_hold_for_every_stream(parse):
    """The defaults are strings the per-stream parsers turn into values; a changed default moves every recipe."""
    args = parse(ARGV_BY_LOSS_TYPE["policy_loss"].replace("--diffusion-sde-type sde", ""))
    assert args.diffusion_sde_type == {"main": "sde"}
    assert args.diffusion_noise_level == {"main": 0.7}


def test_no_kl_beta_means_no_kl_on_any_stream_and_no_reference(parse):
    """A default that left a stream unresolved, or turned the reference on, would change every recipe without KL."""
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"] + " --diffusion-model-family echo_model --fsdp-supervised-streams main,echo"
    )
    assert args.diffusion_kl_beta == {"main": 0.0, "echo": 0.0}
    assert args.ref_mode == "none"


def test_each_stream_takes_its_own_sde_settings(parse):
    """The request must carry the extra stream's own kernel, and an ode stream gets no backend to score it with."""
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"]
        + " --diffusion-model-family echo_model --fsdp-supervised-streams main --diffusion-sde-type main=sde,echo=ode --diffusion-noise-level main=0.7,echo=0.2"
    )

    assert args.diffusion_sde_type == {"main": "sde", "echo": "ode"}
    assert args.diffusion_log_prob_no_const == {"main": False, "echo": True}
    assert args.sde_step_backend_path == {"main": "miles.backends.fsdp_utils.sde_step_backend.FlowSdeStepBackend"}
    assert args.rollout_extra_stream_sde_args == {
        "echo": {"rollout_sde_type": "ode", "rollout_noise_level": 0.2, "rollout_log_prob_no_const": True}
    }


@pytest.mark.parametrize(
    "sde_type",
    [
        pytest.param("main=sde", id="a stream left out"),
        pytest.param("main=sde,echo=sde,other=sde", id="an unknown stream"),
    ],
)
def test_per_stream_sde_settings_must_name_every_stream(parse, sde_type):
    """Filling a missing stream from a default would hide a typo in a stream name."""
    with pytest.raises(ValueError, match="give one value, or one for each of"):
        parse(
            ARGV_BY_LOSS_TYPE["policy_loss"]
            + f" --diffusion-model-family echo_model --fsdp-supervised-streams main,echo --diffusion-sde-type {sde_type}"
        )


def test_one_kl_beta_covers_every_scored_stream(parse):
    """The recipes pass one positive beta; a rule against one beta over mixed forms must not catch scored streams."""
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"]
        + " --diffusion-model-family echo_model --fsdp-supervised-streams main,echo --diffusion-kl-beta 0.04 --use-lora"
    )
    assert args.diffusion_kl_beta == {"main": 0.04, "echo": 0.04}
    assert args.ref_mode == "lora_base"


def test_a_kl_beta_on_the_ode_stream_alone_turns_on_the_lora_base_reference(parse):
    """Reading one beta for the reference default would leave a run with only an extra stream's KL without one."""
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"]
        + " --diffusion-model-family echo_model --fsdp-supervised-streams main --diffusion-sde-type main=sde,echo=ode --diffusion-kl-beta main=0,echo=0.04"
        + " --use-lora"
    )
    assert args.diffusion_kl_beta == {"main": 0.0, "echo": 0.04}
    assert args.ref_mode == "lora_base"


@pytest.mark.parametrize(
    ("kl_beta", "loss", "raises"),
    [
        pytest.param("0.04", "--loss-type policy_loss", True, id="one beta over both"),
        pytest.param("0", "--loss-type policy_loss", False, id="no KL"),
        pytest.param("main=0.04,echo=0.04", "--loss-type policy_loss", False, id="a beta per stream"),
        pytest.param(
            "0.04",
            "--loss-type custom_loss --custom-loss-function-path miles.backends.fsdp_utils.loss_hub.nft.nft_loss_formula",
            False,
            id="a custom formula with its own KL",
        ),
    ],
)
def test_one_kl_beta_over_ode_and_scored_streams_is_rejected(parse, kl_beta, loss, raises):
    """One beta would hold the ode stream's velocity MSE 60-1000x harder per element than the scored stream's KL."""
    argv = (
        ARGV_BY_LOSS_TYPE["policy_loss"].replace("--loss-type policy_loss", loss)
        + f" --diffusion-model-family echo_model --fsdp-supervised-streams main --diffusion-sde-type main=sde,echo=ode --diffusion-kl-beta {kl_beta}"
        + " --use-lora"
    )
    if raises:
        with pytest.raises(ValueError, match="differ in scale; give one per stream"):
            parse(argv)
    else:
        parse(argv)


@pytest.mark.parametrize("loss_type", list(ARGV_BY_LOSS_TYPE))
def test_the_streams_the_forward_reads_are_rolled_out_under_every_loss(parse, monkeypatch, loss_type):
    """A loss whose request left one out would train a forward the rollout did not run."""
    monkeypatch.setattr(parse.config, "forward_extra_streams", ("echo",))
    if loss_type == "sft_loss":
        # SFT sends no rollout request, and supervises the streams of its dataset pairs.
        assert parse(ARGV_BY_LOSS_TYPE[loss_type]).forward_extra_streams == ["echo"]
        return
    args = parse(
        ARGV_BY_LOSS_TYPE[loss_type]
        + " --fsdp-supervised-streams main --diffusion-sde-type "
        + SDE_TYPES[loss_type]
        + (ECHO_FLOW_SHIFT if loss_type == "dmd2" else "")
    )
    # The fake config cannot be imported by path, and a config adds nothing to these fields.
    args.train_pipeline_config_path = None
    assert build_rollout_sampling_params(args)["rollout_extra_streams"] == ["echo"]


@pytest.mark.parametrize("supervised", ["main", "main,echo"])
def test_dmd2_distills_the_named_streams(parse, supervised):
    argv = ARGV_BY_LOSS_TYPE["dmd2"] + ECHO_MODEL + ECHO_FLOW_SHIFT + f" --fsdp-supervised-streams {supervised}"
    assert parse(argv).fsdp_supervised_streams == supervised.split(",")


@pytest.mark.parametrize(
    "loss",
    [
        pytest.param("--loss-type nft", id="nft"),
        pytest.param(
            "--loss-type custom_loss --custom-loss-function-path miles.backends.fsdp_utils.loss_hub.nft.nft_loss_formula",
            id="the NFT formula as a custom loss",
        ),
    ],
)
def test_nft_accepts_kl_beta_on_unsupervised_forward_stream(parse, loss):
    """Self-regularization (--diffusion-kl-beta) is independent of external supervision (--fsdp-supervised-streams)."""
    argv = (
        ARGV_BY_LOSS_TYPE["nft"].replace("--loss-type nft", loss)
        + ECHO_MODEL
        + " --fsdp-supervised-streams main --use-lora --diffusion-kl-beta "
    )
    assert parse(argv + "main=0,echo=0.5").diffusion_kl_beta == {"main": 0.0, "echo": 0.5}
    assert parse(argv + "main=0.5,echo=0").diffusion_kl_beta == {"main": 0.5, "echo": 0.0}


def test_stream_mode_and_filter_policy_validation(parse):
    """Catches silent acceptance of --stream-mode on non-stream-view losses or --stream-filter-policy on 1 view."""
    with pytest.raises(ValueError, match="--stream-mode and --stream-loss-weight are not supported"):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"] + " --stream-mode separate")
    with pytest.raises(ValueError, match="--stream-mode and --stream-loss-weight are not supported"):
        parse(ARGV_BY_LOSS_TYPE["dmd2"] + " --stream-mode separate")
    with pytest.raises(ValueError, match="--stream-mode and --stream-loss-weight are not supported"):
        parse(
            ARGV_BY_LOSS_TYPE["policy_loss"].replace("--loss-type policy_loss", "--loss-type custom_loss")
            + " --stream-mode flatten"
        )
    with pytest.raises(ValueError, match="require multiple supervised streams"):
        parse(ARGV_BY_LOSS_TYPE["nft"] + " --stream-mode separate")
    with pytest.raises(ValueError, match="require multiple supervised streams"):
        parse(ARGV_BY_LOSS_TYPE["art"] + " --stream-mode separate")
    with pytest.raises(ValueError, match="--stream-filter-policy requires --dynamic-sampling-filter-path"):
        parse(ARGV_BY_LOSS_TYPE["nft"] + " --stream-filter-policy all")
    dyn_filter = (
        " --dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std"
    )
    with pytest.raises(ValueError, match="--stream-filter-policy 'any' requires multiple stream views"):
        parse(ARGV_BY_LOSS_TYPE["nft"] + dyn_filter + " --stream-filter-policy any")


def test_h3_t2va_accepts_multistream_nft_and_art_and_ref2va_accepts_only_policy_loss_art_and_dmd2(monkeypatch):
    """H3 t2va opts into multistream NFT and ART; H3 ref2va trains under Flow-GRPO, ART or DMD2 and rejects NFT."""

    def run_real(argv: str) -> Namespace:
        monkeypatch.setattr(sys, "argv", shlex.split(argv))
        args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
        set_default_diffusion_args(args)
        miles_validate_args(args)
        return args

    h3_base = (
        "test --hf-checkpoint MiniMaxAI/MiniMax-H3 --diffusion-model-family h3 "
        "--update-weight-target-module transformer --prompt-data prompts.jsonl "
        "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 --micro-batch-size 1 "
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--diffusion-height 768 --diffusion-width 1344 --diffusion-output-num-frames 96 --diffusion-guidance-scale 1.0 "
        "--loss-type nft --diffusion-sde-type ode --diffusion-noise-level 0.0 --use-ema --rollout-weights ema"
    )
    args = run_real(
        h3_base
        + " --diffusion-task t2va --hf-checkpoint-component transformer=transformer"
        + " --fsdp-supervised-streams visual,audio --stream-mode separate --rm-type visual=pickscore,audio=clap"
    )
    assert tuple(view.name for view in args.stream_views) == ("visual", "audio")

    h3_art = (
        "test --hf-checkpoint MiniMaxAI/MiniMax-H3 --diffusion-model-family h3 "
        "--update-weight-target-module transformer --prompt-data prompts.jsonl "
        "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 2 --num-steps-per-rollout 2 --num-rollout 1 "
        "--actor-num-gpus-per-node 2 --rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 --micro-batch-size 1 "
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        "--diffusion-height 768 --diffusion-width 1344 --diffusion-output-num-frames 96 --diffusion-guidance-scale 1.0 "
        "--loss-type art --diffusion-sde-type ode --diffusion-num-steps 4 --diffusion-num-sde-steps 4 "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.sde_window"
    )
    art_args = run_real(
        h3_art
        + " --diffusion-task t2va --hf-checkpoint-component transformer=transformer"
        + " --fsdp-supervised-streams visual,audio --stream-mode separate --rm-type visual=pickscore,audio=clap"
    )
    assert tuple(view.name for view in art_args.stream_views) == ("visual", "audio")

    # Ref2VA's reference rows ride in the rollout cond, which ART prepares through Flow-GRPO's hook
    ref2va_art_args = run_real(
        h3_art
        + " --diffusion-task ref2va --hf-checkpoint-component transformer=transformer_ref --sglang-model-variant ref2va"
        + " --fsdp-supervised-streams visual,audio --stream-mode separate --rm-type visual=pickscore,audio=clap"
    )
    assert tuple(view.name for view in ref2va_art_args.stream_views) == ("visual", "audio")

    with pytest.raises(ValueError, match=r"H3 Ref2VA rollouts train under --loss-type policy_loss \(Flow-GRPO\), art"):
        run_real(
            h3_base
            + " --diffusion-task ref2va --hf-checkpoint-component transformer=transformer_ref --sglang-model-variant ref2va"
            + " --fsdp-supervised-streams visual,audio --stream-mode separate --rm-type visual=pickscore,audio=clap"
        )


def test_a_stream_named_twice_in_a_per_stream_flag_is_rejected(parse, capsys):
    """A dict keeps the last of the two values, so the repeat would pass the check against the run's streams."""
    with pytest.raises(SystemExit):
        parse(
            ARGV_BY_LOSS_TYPE["policy_loss"]
            + " --diffusion-model-family echo_model --diffusion-noise-level main=0.7,echo=0.3,echo=0.5"
        )
    assert "a stream is named twice" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param("--diffusion-sde-type cps", True, id="cps drops the constants"),
        pytest.param(
            "--diffusion-sde-type sde --diffusion-log-prob-no-const --sde-step-backend-path my_pkg.NoConstBackend",
            True,
            id="the flag drops them for sde",
        ),
        pytest.param("--diffusion-sde-type sde", False, id="sde keeps them"),
    ],
)
def test_the_request_asks_for_the_log_prob_form_the_trainer_scores(parse, flags, expected):
    """A cps rollout that kept the constants would be scored by a backend that drops them: every ratio would be off."""
    argv = ARGV_BY_LOSS_TYPE["policy_loss"].replace("--diffusion-sde-type sde", flags)
    assert parse(argv).diffusion_log_prob_no_const == {"main": expected}


def test_a_custom_step_backend_is_given_to_the_scored_streams_only(parse):
    """An ode stream with a backend would be scored: a zero-noise transition in the joint log-prob."""
    args = parse(
        ARGV_BY_LOSS_TYPE["policy_loss"]
        + " --sde-step-backend-path my_pkg.Backend --diffusion-model-family echo_model --fsdp-supervised-streams main --diffusion-sde-type main=sde,echo=ode"
    )
    assert args.sde_step_backend_path == {"main": "my_pkg.Backend"}


@pytest.mark.parametrize(
    ("flags", "match"),
    [
        pytest.param(
            "--diffusion-sde-type cps --diffusion-noise-level 0", "must be positive", id="the SDE scoring rules"
        ),
        pytest.param(
            "--diffusion-score-centering --diffusion-debug-mode --diffusion-model-family echo_model "
            "--fsdp-supervised-streams main,echo",
            "closes one stream's Gaussian integral",
            id="the score-centering rules",
        ),
        pytest.param(
            "--diffusion-sde-type sde --fsdp-flow-shift main=0",
            "must be finite and positive",
            id="the flow-shift rules",
        ),
        pytest.param(
            "--loss-type art --diffusion-sde-type ode",
            "sde_window.*random_step_subset_and_return_last",
            id="the art rules",
        ),
        pytest.param(
            "--diffusion-sde-type sde --teacher-from-lora-base",
            "requires --teacher-load",
            id="the LoRA-base teacher rules",
        ),
        pytest.param(
            "--diffusion-sde-type sde --fsdp-frozen-params-in-forward-dtype",
            "has nothing to store",
            id="the frozen-parameter dtype rules",
        ),
    ],
)
def test_the_validators_run_on_a_parsed_command_line(parse, flags, match):
    """Each rule is tested on a hand-built namespace; a validator the parser no longer calls would reject nothing."""
    with pytest.raises(ValueError, match=match):
        parse(ARGV_BY_LOSS_TYPE["policy_loss"].replace("--diffusion-sde-type sde", "") + " " + flags)


def test_a_replayed_rollout_syncs_no_weights_so_its_lora_base_may_take_the_forward_dtype(parse):
    """--load-debug-rollout-data turns the weight sync off late in validation; a rule read before that would see the
    merged sync of --colocate and reject the run."""
    argv = ARGV_BY_LOSS_TYPE["policy_loss"] + " --use-lora --colocate --fsdp-frozen-params-in-forward-dtype"
    with pytest.raises(ValueError, match="merges the adapters into the base weights"):
        parse(argv)
    assert parse(argv + " --load-debug-rollout-data rollout_{rollout_id}.pt").train_only


def test_a_native_lora_family_resolves_and_validates_on_a_parsed_command_line(parse, monkeypatch):
    """A validator called before --load-debug-rollout-data sets train_only would reject a replay that syncs nothing."""
    monkeypatch.setattr(parse.config, "lora_implementation", "native")
    argv = ARGV_BY_LOSS_TYPE["policy_loss"] + " --use-lora"
    assert parse(argv + " --colocate").lora_implementation == "native"
    with pytest.raises(ValueError, match="cannot do itself"):
        parse(argv)
    assert parse(argv + " --load-debug-rollout-data rollout_{rollout_id}.pt").train_only


def test_dmd2_trainer_groups_get_their_hooks_by_role(parse):
    args = parse(ARGV_BY_LOSS_TYPE["dmd2"])

    critic_config, actor_config = compute_trainer_configs(args)
    critic = compute_trainer_args(args, critic_config)
    actor = compute_trainer_args(args, actor_config)

    assert get_loss_hooks(critic, critic_config.role) is LOSS_HOOKS[("dmd2", "critic")]
    assert get_loss_hooks(actor, actor_config.role) is LOSS_HOOKS[("dmd2", "actor")]
    # No hook path in the parsed args: the overrides are the whole critic / actor difference.
    assert vars(critic) == {
        **vars(args),
        "hf_checkpoint": "teacher",
        "num_steps_per_rollout": 2,
        "global_batch_size": 4,
    }
    assert vars(actor) == {**vars(args), "teacher_load": None}


def test_a_hook_path_outside_custom_loss_fails_validation(parse):
    with pytest.raises(ValueError, match="read only under --loss-type custom_loss"):
        parse(ARGV_BY_LOSS_TYPE["nft"] + " --teacher-load teacher --custom-loss-function-path my.formula")
