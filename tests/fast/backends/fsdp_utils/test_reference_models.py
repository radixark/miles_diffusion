"""Independent model roles keep actor parameters and gradients isolated.

    full / new / saved LoRA -> actor (trainable) ---> loss ---> gradients + optimizer step
                           +-> reference (full or LoRA) --no_grad--/
                           +-> teacher (LoRA) -----------no_grad--/   runs first, when prepare asks for it
    two components         ---> select the matching role component
    LoRA base reference    ---> disable adapter ---> adapters and their gradients back on the actor
    native LoRA base       ---> reference and teacher through the native model's disable_adapter, adapters back on
    native merged forward  ---> its adapters computed in float32; a target the family keeps in another dtype than
                                the forward's refused
    LoRA base teacher      ---> disable adapter, eval mode ---> the loaded teacher's prediction, bit for bit
    FSDP2 kept-gathered    ---> lora_base forward ---> next step still trains the adapters
    FSDP2 mixed precision  ---> lazy init at load ---> fp32 adapter gradients whatever runs first
    frozen in forward dtype ---> LoRA base and frozen roles cast once at load; a full-parameter actor is left alone
    NFT                    ---> old_pred = actor with EMA weights (pi_old), ref_pred = --ref-mode (KL)
    loaded adapter r/alpha ---> IPC publication metadata (ignores CLI init defaults)
    FSDP boundary          ---> TinyBlock containing the complete LoRA projection
    checkpoint_path        ---> backend loads base; loader applies the role's LoRA
    family hook            ---> the bare component, before attention backend, checkpointing, LoRA and FSDP

The CPU tests exercise real PEFT checkpoint loading and the production actor forward,
whose inputs and predictions are {"visual": tensor} stream dicts.
Loader tests replace FSDP collectives; the CUDA worker uses the real sharded loader.
The IPC test captures transport metadata without launching a rollout engine.
Dense model copies provide an independent output and gradient oracle.
"""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-cpu", labels=["fsdp"])

import ast
import copy
import dataclasses
import logging
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.testing._internal.distributed.fake_pg  # noqa: F401
from peft import LoraConfig, PeftModel, get_peft_model
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from miles.backends.fsdp_utils import model_loader
from miles.backends.fsdp_utils.ema import EMAOptimizer, reshard_model
from miles.backends.fsdp_utils.input_dtype_policy import InputDtypes
from miles.backends.fsdp_utils.loss_hub.types import PreparedBatch, PreparedBatches
from miles.backends.fsdp_utils.models.parallel_plan import FSDPParallelPlan
from miles.utils.train_data_utils import check_single_shape


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 4, bias=False)

    def forward(self, inputs):
        return self.proj(inputs).tanh()


class TinyComponent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = TinyBlock()
        self.register_buffer("forward_count", torch.zeros((), dtype=torch.int64), persistent=False)

    def forward(self, inputs):
        self.forward_count.add_(1)
        return self.block(inputs)


class TinyBackend:
    def __init__(self):
        self.component_load_requests = []

    def load_component(self, component, *, checkpoint_path, master_dtype, materialize_weights):
        self.component_load_requests.append((component, checkpoint_path))
        model = TinyComponent().to(dtype=master_dtype)
        if materialize_weights:
            value = {"actor": 0.1, "reference": 0.2, "teacher": 0.3}[checkpoint_path]
            value += 0.05 if component == "transformer_2" else 0.0
            with torch.no_grad():
                model.block.proj.weight.fill_(value)
        return model

    def safetensors_files(self, component, *, checkpoint_path):
        return None

    def checkpoint_name(self, name):
        return name

    def fsdp_parallel_plan(self, model):
        return FSDPParallelPlan(no_split_modules=("TinyBlock",))


class TinyPipelineConfig:
    input_dtype_policy = {}
    cfg_batching = False

    def __init__(self):
        self.noise_pred_calls = []

    def postprocess_model_after_build(self, model):
        pass

    def compute_noise_pred(self, *, model, latents_input, **kwargs):
        self.noise_pred_calls.append((model, kwargs))
        return {"visual": model(latents_input["visual"])}


def make_model_loader_args():
    return Namespace(
        hf_checkpoint="actor",
        use_lora=True,
        update_weight_target_modules=["transformer", "transformer_2"],
        hf_checkpoint_components={"transformer": "transformer", "transformer_2": "transformer_2"},
        fsdp_master_dtype="fp32",
        fsdp_reduce_dtype="fp32",
        diffusion_forward_dtype="fp32",
        fsdp_attention_backend=None,
        gradient_checkpointing=False,
        offload_train=False,
        fsdp_frozen_params_in_forward_dtype=False,
        lora_implementation="peft",
    )


def component_adapter_paths(path):
    """One plain PEFT adapter directory per component, in --update-weight-target-module order."""
    return [str(path / component) for component in make_model_loader_args().update_weight_target_modules]


def save_component_lora_adapters(path):
    adapter_paths = component_adapter_paths(path)
    for index, adapter_path in enumerate(adapter_paths):
        model = get_peft_model(TinyComponent(), LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
        with torch.no_grad():
            model.base_model.model.block.proj.lora_A.default.weight.fill_(0.15 + 0.1 * index)
            model.base_model.model.block.proj.lora_B.default.weight.fill_(0.25 + 0.1 * index)
        model.save_pretrained(adapter_path)
    return adapter_paths


def load_actor_forward_method(reshard_model=reshard_model):
    path = Path(__file__).resolve().parents[4] / "miles/backends/fsdp_utils/actor.py"
    source = ast.parse(path.read_text())
    helper = next(
        node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "_compute_noise_pred"
    )
    actor = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "FSDPTrainRayActor")
    method = next(
        node for node in actor.body if isinstance(node, ast.FunctionDef) and node.name == "_forward_train_pair_batch"
    )
    namespace = dict(
        Any=object,
        InputDtypes=InputDtypes,
        torch=torch,
        reshard_model=reshard_model,
        eval_mode_context=model_loader.eval_mode_context,
        PreparedBatches=PreparedBatches,
        check_single_shape=check_single_shape,
        DiffusionLossContext=object,
        MetricBuffer=object,
    )
    exec(compile(ast.Module(body=[helper, method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name]


def make_actor_forward_harness(
    models,
    reference_models,
    component,
    inputs,
    ref_mode,
    *,
    loss_type="policy_loss",
    ema_optimizer=None,
    teacher_models=None,
    teacher_is_lora_base=False,
    teacher_guidance_scale=None,
    true_cfg_scale=None,
):
    observed = {}
    timesteps = {"visual": torch.ones(inputs.shape[0], device=inputs.device)}
    prepared = PreparedBatch(
        latents={"visual": inputs},
        timesteps=timesteps,
        timesteps_for_model=timesteps,
        model=models[component],
        component_name=component,
        guidance_scale=1.0,
        use_cfg=False,
        cfg_batching=False,
        true_cfg_scale=true_cfg_scale,
        pos_cond=None,
        neg_cond=None,
        joint_cond=None,
    )
    config = TinyPipelineConfig()
    # Stages a test adds besides the training forward, by name.
    extra_stages = observed["extra_stages"] = {}

    def prepare(ctx, batch, **kwargs):
        observed["prepare_kwargs"] = kwargs
        teacher = extra_stages.get("teacher")
        if teacher_guidance_scale is not None:
            # The teacher's input: this batch at the teacher's CFG, as dmd2's prepare hook builds it.
            use_cfg = teacher_guidance_scale > 1.0
            teacher = dataclasses.replace(
                prepared,
                use_cfg=use_cfg,
                cfg_batching=use_cfg and config.cfg_batching,
                guidance_scale=teacher_guidance_scale,
                true_cfg_scale=None,
            )
        return PreparedBatches(actor=prepared, teacher=teacher, actor_forward=extra_stages.get("actor_forward"))

    def loss_formula(ctx, batch, prepared, *, new_pred, old_pred, ref_pred, teacher_pred, **kwargs):
        predictions = {"new_pred": new_pred, "old_pred": old_pred, "ref_pred": ref_pred, "teacher_pred": teacher_pred}
        observed.update({name: pred["visual"] for name, pred in predictions.items() if pred is not None})
        observed["formula_kwargs"] = kwargs
        target = torch.zeros_like(new_pred["visual"]) if ref_pred is None else ref_pred["visual"]
        return (new_pred["visual"] - target).square().mean()

    harness = SimpleNamespace(
        args=Namespace(ref_mode=ref_mode, loss_type=loss_type),
        models=models,
        ema_optimizer=ema_optimizer,
        model=torch.nn.ModuleDict(models),
        reference_models=reference_models,
        teacher_models={} if teacher_models is None else teacher_models,
        teacher_is_lora_base=teacher_is_lora_base,
        train_pipeline_config=config,
        _forward_dtype=torch.float32,
        _input_dtypes=InputDtypes.resolve(config.input_dtype_policy, torch.float32),
        loss_hooks=SimpleNamespace(prepare=prepare, formula=loss_formula),
    )
    return harness, observed


@pytest.fixture
def unsharded_model_loader(monkeypatch):
    calls = []
    monkeypatch.setattr(model_loader.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(model_loader.checkpoint, "sync_model_dtypes", lambda model: None)
    monkeypatch.setattr(model_loader.checkpoint, "holds_on_every_rank", lambda condition, **_: condition)
    monkeypatch.setattr(model_loader.checkpoint, "broadcast_full_state_to_fsdp", lambda *args, **kwargs: None)

    def record_fsdp(model, plan, *, mesh, expert_mesh, cpu_offload, args):
        calls.append((mesh, cpu_offload))
        return model

    monkeypatch.setattr(model_loader, "apply_fsdp2", record_fsdp)
    monkeypatch.setattr(model_loader, "finish_fsdp_lazy_init", lambda model: None)
    parallel = SimpleNamespace(get_mesh=lambda name: "shared-fsdp-mesh", get_optional_mesh=lambda name: None)
    return parallel, calls


@pytest.mark.parametrize("actor_mode", ["full", "new_lora", "saved_lora"])
@pytest.mark.parametrize("reference_has_adapter", [False, True])
def test_loaded_reference_and_teacher_are_independent_and_frozen(
    tmp_path, unsharded_model_loader, actor_mode, reference_has_adapter
):
    parallel, calls = unsharded_model_loader
    adapter_paths = save_component_lora_adapters(tmp_path)
    args, backend, config = make_model_loader_args(), TinyBackend(), TinyPipelineConfig()
    actor_has_adapter = actor_mode != "full"
    args.use_lora = actor_has_adapter
    args.lora_rank = 1
    args.lora_alpha = 2
    args.lora_target_modules = ["proj"]
    args.lora_init_weights = "kaiming-uniform"
    actor = model_loader.load_fsdp_models(
        args,
        backend,
        config,
        parallel,
        checkpoint_path="actor",
        lora_adapter_paths=adapter_paths if actor_mode == "saved_lora" else None,
        trainable=True,
    )
    reference = model_loader.load_fsdp_models(
        args,
        backend,
        config,
        parallel,
        checkpoint_path="reference",
        lora_adapter_paths=adapter_paths if reference_has_adapter else None,
        cpu_offload=True,
    )
    teacher = model_loader.load_fsdp_models(
        args,
        backend,
        config,
        parallel,
        checkpoint_path="teacher",
        lora_adapter_paths=adapter_paths,
    )
    assert args.hf_checkpoint == "actor" and args.use_lora is actor_has_adapter
    assert calls == [("shared-fsdp-mesh", flag) for flag in (False, False, True, True, False, False)]
    assert backend.component_load_requests == [
        (component, checkpoint_path)
        for checkpoint_path in ("actor", "reference", "teacher")
        for component in args.update_weight_target_modules
    ]
    inputs = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 10
    for component in args.update_weight_target_modules:
        assert isinstance(actor[component], PeftModel) is actor_has_adapter
        if actor_has_adapter:
            adapter_config = actor[component].peft_config["default"]
            assert adapter_config.r == (2 if actor_mode == "saved_lora" else args.lora_rank)
            assert adapter_config.lora_alpha == (4 if actor_mode == "saved_lora" else args.lora_alpha)
        assert isinstance(reference[component], PeftModel) is reference_has_adapter
        oracle = copy.deepcopy(actor[component])
        frozen_parameters_before_update = {
            (role, name): value.detach().clone()
            for role, model in (("ref", reference[component]), ("teacher", teacher[component]))
            for name, value in model.named_parameters()
        }
        with torch.no_grad():
            target = reference[component](inputs)
            teacher_output = teacher[component](inputs)
        assert not torch.equal(target, teacher_output)
        harness, observed = make_actor_forward_harness(actor, reference, component, inputs, "ref")
        load_actor_forward_method()(
            harness,
            None,
            [],
            microbatch_id=0,
            optim_step_idx=0,
            train_output_inputs=[],
            metrics=None,
        ).backward()
        oracle_output = oracle(inputs)
        (oracle_output - target).square().mean().backward()
        torch.testing.assert_close(observed["new_pred"], oracle_output)
        torch.testing.assert_close(observed["ref_pred"], target)
        assert not observed["ref_pred"].requires_grad
        for actual, expected in zip(actor[component].parameters(), oracle.parameters(), strict=True):
            if actual.requires_grad:
                torch.testing.assert_close(actual.grad, expected.grad)
        torch.optim.AdamW(actor[component].parameters(), lr=0.01).step()
        torch.optim.AdamW(oracle.parameters(), lr=0.01).step()
        for actual, expected in zip(actor[component].parameters(), oracle.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)
        for role, model in (("ref", reference[component]), ("teacher", teacher[component])):
            assert not model.training
            for name, parameter in model.named_parameters():
                assert not parameter.requires_grad and parameter.grad is None
                torch.testing.assert_close(parameter, frozen_parameters_before_update[role, name])


def test_the_family_hook_runs_on_the_built_component_before_lora_and_fsdp(unsharded_model_loader, monkeypatch):
    # A forward the family swaps in after LoRA would miss a PEFT-wrapped target, and one after the attention
    # backend and checkpointing are set would drop them on the modules it replaces.
    parallel, _ = unsharded_model_loader
    events = []

    class RecordingPipelineConfig(TinyPipelineConfig):
        def postprocess_model_after_build(self, model):
            events.append(("after_build", type(model).__name__))

    class RecordingBackend(TinyBackend):
        def set_attention_backend(self, model, backend):
            events.append(("attention_backend", backend))

        def enable_gradient_checkpointing(self, model):
            events.append(("gradient_checkpointing", type(model).__name__))

        def enable_attention_output_cache(self, model, *, max_nbytes):
            events.append(("attention_output_cache", type(model).__name__))

    def record_fsdp(model, plan, *, mesh, expert_mesh, cpu_offload, args):
        events.append(("fsdp", type(model).__name__))
        return model

    monkeypatch.setattr(model_loader, "apply_fsdp2", record_fsdp)
    args = make_model_loader_args()
    args.update_weight_target_modules = ["transformer"]
    args.fsdp_attention_backend = "flash"
    args.gradient_checkpointing = True
    args.gradient_checkpointing_attention_output_cache_gib = 1.0
    args.lora_rank, args.lora_alpha, args.lora_target_modules = 1, 2, ["proj"]
    args.lora_init_weights = "kaiming-uniform"
    model_loader.load_fsdp_models(
        args, RecordingBackend(), RecordingPipelineConfig(), parallel, checkpoint_path="actor", trainable=True
    )

    assert events == [
        ("after_build", "TinyComponent"),
        ("attention_backend", "flash"),
        ("gradient_checkpointing", "TinyComponent"),
        ("attention_output_cache", "TinyComponent"),
        ("fsdp", "PeftModel"),
    ]


def test_the_attention_output_cache_budget_reaches_the_trainable_models_alone(unsharded_model_loader):
    """A flag that parsed and never reached the backend would keep nothing without a word; a frozen model has no
    backward to keep anything for."""
    parallel, _ = unsharded_model_loader
    cache_max_nbytes = []

    class CachingBackend(TinyBackend):
        def enable_gradient_checkpointing(self, model):
            pass

        def enable_attention_output_cache(self, model, *, max_nbytes):
            cache_max_nbytes.append(max_nbytes)

    args, backend, config = make_model_loader_args(), CachingBackend(), TinyPipelineConfig()
    args.use_lora = False
    args.gradient_checkpointing = True
    args.gradient_checkpointing_attention_output_cache_gib = 1.5
    model_loader.load_fsdp_models(
        args, backend, config, parallel, checkpoint_path="actor", lora_adapter_paths=None, trainable=True
    )
    model_loader.load_fsdp_models(
        args, backend, config, parallel, checkpoint_path="reference", lora_adapter_paths=None
    )
    assert cache_max_nbytes == [3 * 2**29] * len(args.update_weight_target_modules)


@pytest.mark.parametrize(
    ("role", "stored_dtypes"),
    [
        pytest.param(
            {"trainable": True},
            {
                "base_layer.weight": torch.bfloat16,
                "lora_A.default.weight": torch.float32,
                "lora_B.default.weight": torch.float32,
            },
            id="LoRA actor",
        ),
        pytest.param({"trainable": False}, {"weight": torch.bfloat16}, id="frozen role"),
        # Its checkpoints and its weight sync send every parameter, a frozen one too, in the master dtype.
        pytest.param({"trainable": True, "use_lora": False}, {"weight": torch.float32}, id="full-parameter actor"),
    ],
)
def test_the_loader_stores_frozen_parameters_in_the_forward_dtype(unsharded_model_loader, role, stored_dtypes):
    parallel, _ = unsharded_model_loader

    class FrozenWeightBackend(TinyBackend):
        """A parameter the model itself freezes, as a family's frozen tower is, and one its plan keeps in fp32."""

        def load_component(self, component, **kwargs):
            model = super().load_component(component, **kwargs)
            model.block.proj.weight.requires_grad_(False)
            model.block.pinned = torch.nn.Parameter(torch.full((2,), 0.1), requires_grad=False)
            return model

        def fsdp_parallel_plan(self, model):
            return FSDPParallelPlan(no_split_modules=("TinyBlock",), param_dtype_patterns={"*block.pinned": "fp32"})

    def load(**flags):
        args = make_model_loader_args()
        args.diffusion_forward_dtype = "bf16"
        args.use_lora = role.get("use_lora", True)
        args.lora_rank, args.lora_alpha, args.lora_target_modules = 1, 2, ["proj"]
        args.lora_init_weights = "kaiming-uniform"
        vars(args).update(flags)
        torch.manual_seed(0)
        models = model_loader.load_fsdp_models(
            args,
            FrozenWeightBackend(),
            TinyPipelineConfig(),
            parallel,
            checkpoint_path="actor",
            trainable=role["trainable"],
        )
        return {
            name.removeprefix("base_model.model.").removeprefix("block."): param
            for name, param in models["transformer"].named_parameters()
        }

    in_master_dtype = load()
    stored = load(fsdp_frozen_params_in_forward_dtype=True)

    assert {name: param.dtype for name, param in stored.items()} == {
        "pinned": torch.float32,
        **{f"proj.{name}": dtype for name, dtype in stored_dtypes.items()},
    }
    for name, param in stored.items():
        assert in_master_dtype[name].dtype == torch.float32
        assert param.requires_grad == in_master_dtype[name].requires_grad
        # what FSDP's cast at each all-gather gives the forward
        assert torch.equal(param, in_master_dtype[name].to(param.dtype)), name


def test_lora_base_forward_restores_adapters_and_actor_gradients(tmp_path, unsharded_model_loader):
    parallel, _ = unsharded_model_loader
    adapter_paths = save_component_lora_adapters(tmp_path)
    actor = model_loader.load_fsdp_models(
        make_model_loader_args(),
        TinyBackend(),
        TinyPipelineConfig(),
        parallel,
        checkpoint_path="actor",
        lora_adapter_paths=adapter_paths,
        trainable=True,
    )
    component = "transformer_2"
    model, inputs = actor[component], torch.ones(2, 3)
    oracle = copy.deepcopy(model)
    base = TinyComponent()
    base.block.proj.weight.data.copy_(model.base_model.model.block.proj.base_layer.weight)
    with torch.no_grad():
        target = base(inputs)
    harness, observed = make_actor_forward_harness(actor, {}, component, inputs, "lora_base")
    load_actor_forward_method()(
        harness,
        None,
        [],
        microbatch_id=0,
        optim_step_idx=0,
        train_output_inputs=[],
        metrics=None,
    ).backward()
    oracle_output = oracle(inputs)
    (oracle_output - target).square().mean().backward()
    torch.testing.assert_close(observed["ref_pred"], target)
    torch.testing.assert_close(observed["new_pred"], oracle_output)
    assert not torch.equal(target, oracle_output)
    assert model.training and not model.base_model.model.block.proj.disable_adapters
    assert model.base_model.model.forward_count.item() == 2  # reference forward + actor forward
    assert actor["transformer"].base_model.model.forward_count.item() == 0
    for actual, expected in zip(model.parameters(), oracle.parameters(), strict=True):
        if actual.requires_grad:
            torch.testing.assert_close(actual.grad, expected.grad)

    # ART's recompute pass stores the actor's own prediction: a reference forward there would go unread.
    for loss_type, forwards in (("policy_loss", 2), ("art", 1)):
        harness.args.loss_type = loss_type
        before = model.base_model.model.forward_count.item()
        load_actor_forward_method()(
            harness,
            None,
            [],
            microbatch_id=1,
            optim_step_idx=1,
            train_output_inputs=[],
            metrics=None,
            write_old_log_prob=True,
        )
        assert model.base_model.model.forward_count.item() - before == forwards, loss_type


def test_first_forward_with_adapters_disabled_keeps_master_dtype_gradients():
    # FSDP2 fixes each group's gradient dtype at its lazy init from the parameters that require grad:
    #   load --finish_fsdp_lazy_init (adapters trainable)--> lora_base forward FIRST --> actor backward
    #   --> fp32 adapter gradients on the fp32 shards, whichever forward runs first
    dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        model = get_peft_model(TinyComponent(), LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        fully_shard(model.base_model.model.block, mesh=mesh, mp_policy=policy)
        fully_shard(model, mesh=mesh, mp_policy=policy)
        model_loader.finish_fsdp_lazy_init(model)
        inputs = torch.ones(2, 3)
        with torch.no_grad(), model.disable_adapter():
            model(inputs)
        reshard_model(model)
        model(inputs).square().mean().backward()
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                assert parameter.grad is not None and parameter.grad.dtype == torch.float32, name
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "lora_base_stage",
    [
        pytest.param({"ref_mode": "lora_base"}, id="reference"),
        pytest.param({"ref_mode": "none", "teacher_is_lora_base": True, "teacher_guidance_scale": 1.0}, id="teacher"),
    ],
)
def test_a_lora_base_forward_keeps_adapter_gradients_on_fsdp_shards(lora_base_stage):
    # FSDP2 with reshard_after_forward=False keeps the gathered parameters registered after forward:
    #   lora_base forward --PEFT re-enables adapter gradients on exit--> must land on the shards
    #   --> every following training step still produces adapter gradients
    dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        model = get_peft_model(TinyComponent(), LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
        fully_shard(model.base_model.model.block, mesh=mesh, reshard_after_forward=False)
        fully_shard(model, mesh=mesh, reshard_after_forward=False)
        adapter_parameters = {name: parameter for name, parameter in model.named_parameters() if "lora_" in name}
        forward = load_actor_forward_method()
        for step in range(2):
            harness, _ = make_actor_forward_harness(
                {"transformer": model}, {}, "transformer", torch.ones(2, 3), **lora_base_stage
            )
            forward(
                harness,
                None,
                [],
                microbatch_id=0,
                optim_step_idx=0,
                train_output_inputs=[],
                metrics=None,
            ).backward()
            for name, parameter in adapter_parameters.items():
                assert parameter.requires_grad and parameter.grad is not None, (step, name)
            model.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


def test_nft_gets_ema_as_old_and_lora_base_as_kl_reference(tmp_path, unsharded_model_loader):
    # actor adapters moved away from their EMA copy:
    #   old_pred = actor with EMA weights (pi_old), ref_pred = actor with adapters disabled, all three differ
    parallel, _ = unsharded_model_loader
    adapter_paths = save_component_lora_adapters(tmp_path)
    actor = model_loader.load_fsdp_models(
        make_model_loader_args(),
        TinyBackend(),
        TinyPipelineConfig(),
        parallel,
        checkpoint_path="actor",
        lora_adapter_paths=adapter_paths,
        trainable=True,
    )
    component = "transformer"
    model, inputs = actor[component], torch.ones(2, 3)
    ema_optimizer = EMAOptimizer(model)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(0.5)
        expected_new = model(inputs)
        with ema_optimizer.use_weights(model):
            expected_old = model(inputs)
        with model.disable_adapter():
            expected_ref = model(inputs)
    harness, observed = make_actor_forward_harness(
        actor, {}, component, inputs, "lora_base", loss_type="nft", ema_optimizer=ema_optimizer
    )
    load_actor_forward_method()(
        harness,
        None,
        [],
        microbatch_id=0,
        optim_step_idx=0,
        train_output_inputs=[],
        metrics=None,
    )
    torch.testing.assert_close(observed["new_pred"], expected_new)
    torch.testing.assert_close(observed["old_pred"], expected_old)
    torch.testing.assert_close(observed["ref_pred"], expected_ref)
    assert not torch.equal(expected_old, expected_ref) and not torch.equal(expected_old, expected_new)


def test_ipc_publication_uses_loaded_adapter_config(tmp_path, unsharded_model_loader):
    parallel, _ = unsharded_model_loader
    adapter_paths = save_component_lora_adapters(tmp_path)
    models = model_loader.load_fsdp_models(
        make_model_loader_args(),
        TinyBackend(),
        TinyPipelineConfig(),
        parallel,
        checkpoint_path="actor",
        lora_adapter_paths=adapter_paths,
        trainable=True,
    )
    path = Path(__file__).resolve().parents[4] / "miles/backends/fsdp_utils/diffusion_update_weight_utils.py"
    source = ast.parse(path.read_text())
    updater = next(
        node
        for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == "DiffusionUpdateWeightFromTensor"
    )
    method = next(
        node for node in updater.body if isinstance(node, ast.FunctionDef) and node.name == "update_bucket_weights"
    )
    sent = []

    def gather_object(*, obj, object_gather_list, **kwargs):
        object_gather_list[0] = obj

    namespace = dict(
        logger=logging.getLogger(__name__),
        monkey_patch_torch_reductions=lambda: None,
        FlattenedTensorBucket=lambda named_tensors: SimpleNamespace(
            get_metadata=lambda: [],
            get_flattened_tensor=lambda: named_tensors[0][1],
        ),
        MultiprocessingSerializer=SimpleNamespace(serialize=lambda *args, **kwargs: "payload"),
        dist=SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda group: 1, gather_object=gather_object),
        get_physical_gpu_id=lambda: "gpu-0",
        ray=SimpleNamespace(get=lambda result: result),
        torch=torch,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    harness = SimpleNamespace(
        args=Namespace(lora_rank=64, lora_alpha=64),
        models=models,
        weight_version=1,
        sgl_d_weight_update_mode="lora_merge",
        _ipc_gather_src=0,
        _ipc_gather_group=None,
        _ipc_engine=SimpleNamespace(
            update_weights_from_tensor=SimpleNamespace(remote=lambda **kwargs: sent.append(kwargs))
        ),
    )
    namespace[method.name](harness, [("block.proj.lora_A.weight", torch.ones(2, 3))], "transformer")
    assert len(sent) == 1
    assert sent[0]["lora_rank"] == 2 and sent[0]["lora_alpha"] == 4


def test_the_trunk_hands_the_hooks_their_own_counters_and_the_one_list():
    model = torch.nn.Linear(3, 3)
    harness, observed = make_actor_forward_harness(
        {"block": model}, {"block": model}, "block", torch.ones(2, 3), "ref"
    )
    train_output_inputs = []

    load_actor_forward_method()(
        harness,
        None,
        [],
        microbatch_id=7,
        optim_step_idx=2,
        train_output_inputs=train_output_inputs,
        metrics=None,
    )

    assert observed["prepare_kwargs"] == {"microbatch_id": 7, "optim_step_idx": 2, "pad_to_len": None}
    assert observed["formula_kwargs"]["optim_step_idx"] == 2
    assert observed["formula_kwargs"]["train_output_inputs"] is train_output_inputs


def _teacher_harness(teacher_guidance_scale, *, with_teacher=True, true_cfg_scale=None):
    actor, teacher = TinyComponent(), TinyComponent()
    order = []
    actor.register_forward_hook(lambda *_: order.append("actor"))
    teacher.register_forward_hook(lambda *_: order.append("teacher"))
    harness, observed = make_actor_forward_harness(
        {"transformer": actor},
        {},
        "transformer",
        torch.ones(2, 3),
        "none",
        teacher_models={"transformer": teacher} if with_teacher else None,
        teacher_guidance_scale=teacher_guidance_scale,
        true_cfg_scale=true_cfg_scale,
    )
    observed["order"] = order
    return harness, observed, actor, teacher


def _run_forward(harness, reshard_model=reshard_model):
    return load_actor_forward_method(reshard_model=reshard_model)(
        harness, None, [], microbatch_id=0, optim_step_idx=0, train_output_inputs=[], metrics=None
    )


@pytest.mark.parametrize("cfg_batching", [False, True])
def test_the_teacher_runs_first_without_grad_with_its_own_cfg(cfg_batching):
    # true_cfg_scale overrides guidance_scale in cfg_combine, so the student's must not reach the teacher.
    harness, observed, actor, teacher = _teacher_harness(3.0, true_cfg_scale=7.0)
    harness.train_pipeline_config.cfg_batching = cfg_batching
    resharded = []

    _run_forward(harness, reshard_model=resharded.append).backward()

    assert observed["order"] == ["teacher", "actor"]
    assert resharded == [teacher]
    assert not observed["teacher_pred"].requires_grad
    with torch.no_grad():
        torch.testing.assert_close(observed["teacher_pred"], teacher(torch.ones(2, 3)))
    assert actor.block.proj.weight.grad is not None and teacher.block.proj.weight.grad is None
    [(teacher_model, teacher_call), (actor_model, actor_call)] = harness.train_pipeline_config.noise_pred_calls
    assert teacher_model is teacher and actor_model is actor
    assert (teacher_call["use_cfg"], teacher_call["cfg_batching"], teacher_call["guidance_scale"]) == (
        True,
        cfg_batching,
        3.0,
    )
    assert teacher_call["true_cfg_scale"] is None
    assert (actor_call["use_cfg"], actor_call["cfg_batching"], actor_call["guidance_scale"]) == (False, False, 1.0)
    assert actor_call["true_cfg_scale"] == 7.0


def test_an_unguided_teacher_runs_without_cfg():
    harness, _, _, teacher = _teacher_harness(1.0)
    harness.train_pipeline_config.cfg_batching = True

    _run_forward(harness, reshard_model=lambda model: None)

    [(teacher_model, teacher_call), _] = harness.train_pipeline_config.noise_pred_calls
    assert teacher_model is teacher
    assert (teacher_call["use_cfg"], teacher_call["cfg_batching"], teacher_call["guidance_scale"]) == (
        False,
        False,
        1.0,
    )


def test_an_actor_forward_batch_runs_without_grad_before_the_training_forward():
    harness, observed, actor, teacher = _teacher_harness(None)
    other_inputs = torch.full((2, 3), 2.0)
    other = dataclasses.replace(harness.loss_hooks.prepare(None, []).actor, latents={"visual": other_inputs})
    observed["extra_stages"].update(teacher=other, actor_forward=other)

    _run_forward(harness, reshard_model=lambda model: None).backward()

    # The teacher on its batch, the model on the actor-forward batch, then the training forward.
    assert observed["order"] == ["teacher", "actor", "actor"]
    actor_forward_pred = observed["formula_kwargs"]["actor_forward_pred"]["visual"]
    assert not actor_forward_pred.requires_grad and not observed["teacher_pred"].requires_grad
    with torch.no_grad():
        torch.testing.assert_close(actor_forward_pred, actor(other_inputs))
        torch.testing.assert_close(observed["teacher_pred"], teacher(other_inputs))
        torch.testing.assert_close(observed["new_pred"], actor(torch.ones(2, 3)))


def test_no_teacher_forward_unless_the_prepare_hook_asks():
    harness, observed, _, teacher = _teacher_harness(None)

    _run_forward(harness)

    assert teacher.forward_count.item() == 0 and "teacher_pred" not in observed
    assert observed["order"] == ["actor"]


def test_a_teacher_request_without_a_teacher_is_rejected():
    harness, _, _, _ = _teacher_harness(3.0, with_teacher=False)
    with pytest.raises(ValueError, match="--teacher-load"):
        _run_forward(harness)


@pytest.mark.parametrize("stage", ["reference", "teacher"])
def test_a_native_lora_base_forward_runs_the_base_and_turns_the_adapters_back_on(unsharded_model_loader, stage):
    """The actor turns a native model's adapters off through the disable_adapter PEFT models have."""
    parallel, _ = unsharded_model_loader
    args, inputs = make_model_loader_args(), torch.ones(2, 3)
    lora = dict(lora_rank=1, lora_alpha=1, lora_target_modules=["proj"], lora_init_weights="kaiming-uniform", seed=0)
    lora["lora_forward"] = "unmerged"
    vars(args).update(lora_implementation="native", **lora)
    actor = model_loader.load_fsdp_models(
        args, TinyBackend(), TinyPipelineConfig(), parallel, checkpoint_path="actor", trainable=True
    )
    model = actor["transformer"]
    with torch.no_grad():
        model.block.proj.lora_B.weight.fill_(0.5)
        base = TinyComponent()
        base.block.proj.weight.copy_(model.block.proj.weight)
        target, adapted = base(inputs), model(inputs)
    assert not torch.equal(target, adapted)
    harness, observed = make_actor_forward_harness(
        actor,
        {},
        "transformer",
        inputs,
        "lora_base" if stage == "reference" else "none",
        teacher_is_lora_base=stage == "teacher",
    )
    if stage == "teacher":
        observed["extra_stages"]["teacher"] = harness.loss_hooks.prepare(None, []).actor
    _run_forward(harness, reshard_model=lambda model: None).backward()
    torch.testing.assert_close(observed["ref_pred" if stage == "reference" else "teacher_pred"], target)
    torch.testing.assert_close(observed["new_pred"], adapted)
    assert model.block.proj.lora_enabled and model.block.proj.lora_B.weight.grad is not None


def load_native_lora_actor(monkeypatch, lora_forward, backend, forward_dtype="fp32"):
    plans = []
    monkeypatch.setattr(model_loader.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(model_loader.checkpoint, "sync_model_dtypes", lambda model: None)
    monkeypatch.setattr(model_loader.checkpoint, "holds_on_every_rank", lambda condition, **_: condition)
    monkeypatch.setattr(model_loader.checkpoint, "broadcast_full_state_to_fsdp", lambda *args, **kwargs: None)
    monkeypatch.setattr(model_loader, "apply_fsdp2", lambda model, plan, **_: plans.append(plan) or model)
    monkeypatch.setattr(model_loader, "finish_fsdp_lazy_init", lambda model: None)
    parallel = SimpleNamespace(get_mesh=lambda name: None, get_optional_mesh=lambda name: None)
    args = make_model_loader_args()
    vars(args).update(
        lora_implementation="native",
        lora_rank=1,
        lora_alpha=1,
        lora_target_modules=["proj"],
        lora_init_weights="kaiming-uniform",
        seed=0,
        lora_forward=lora_forward,
        diffusion_forward_dtype=forward_dtype,
    )
    models = model_loader.load_fsdp_models(
        args, backend, TinyPipelineConfig(), parallel, checkpoint_path="actor", trainable=True
    )
    return models, plans


@pytest.mark.parametrize("lora_forward, adapter_dtype", [("unmerged", None), ("merged", "fp32")])
def test_a_merged_forward_computes_with_float32_adapters(monkeypatch, lora_forward, adapter_dtype):
    """The merged forward must read the adapters as the weight sync does, in float32, to send the weight it ran on."""
    models, plans = load_native_lora_actor(monkeypatch, lora_forward, TinyBackend())
    assert all(plan.param_dtype_patterns.get("*.lora_*") == adapter_dtype for plan in plans)
    assert all(model.block.proj.lora_merged_forward == (lora_forward == "merged") for model in models.values())


class Float32ProjBackend(TinyBackend):
    def fsdp_parallel_plan(self, model):
        return FSDPParallelPlan(no_split_modules=("TinyBlock",), param_dtype_patterns={"*proj.weight": "fp32"})


def test_a_merged_forward_refuses_a_weight_the_family_keeps_in_another_dtype(monkeypatch):
    """The sync merges into the weight in the forward dtype; a weight kept in float32 would reach the rollout rounded."""
    load_native_lora_actor(monkeypatch, "unmerged", Float32ProjBackend(), forward_dtype="bf16")
    load_native_lora_actor(monkeypatch, "merged", Float32ProjBackend(), forward_dtype="fp32")
    with pytest.raises(ValueError, match="keeps .*block.proj.weight.* in another"):
        load_native_lora_actor(monkeypatch, "merged", Float32ProjBackend(), forward_dtype="bf16")


def test_a_lora_base_teacher_predicts_what_the_loaded_teacher_predicts(tmp_path, unsharded_model_loader):
    """The trained model in train mode, or with its adapters left on, is another function than the loaded teacher."""
    parallel, _ = unsharded_model_loader
    args, inputs = make_model_loader_args(), torch.ones(2, 3)
    # The teacher's stage names another component than the one this micro-batch trains.
    trained_component, teacher_component = "transformer_2", "transformer"

    def load(**role):
        return model_loader.load_fsdp_models(args, TinyBackend(), TinyPipelineConfig(), parallel, **role)

    def run(actor, **teacher):
        harness, observed = make_actor_forward_harness(actor, {}, trained_component, inputs, "none", **teacher)
        observed["extra_stages"]["teacher"] = dataclasses.replace(
            harness.loss_hooks.prepare(None, []).actor, component_name=teacher_component
        )
        _run_forward(harness).backward()
        return observed

    actor_role = dict(
        checkpoint_path="actor", lora_adapter_paths=save_component_lora_adapters(tmp_path), trainable=True
    )
    actor, actor_with_loaded_teacher = load(**actor_role), load(**actor_role)
    model = actor[teacher_component]
    # One module the family keeps in eval mode while it trains, and gets back so.
    model.base_model.model.block.eval()
    modes = []
    model.register_forward_hook(
        lambda *_: modes.append((model.training, model.base_model.model.block.proj.disable_adapters))
    )

    observed = run(actor, teacher_is_lora_base=True)
    expected = run(actor_with_loaded_teacher, teacher_models=load(checkpoint_path="actor"))

    assert torch.equal(observed["teacher_pred"], expected["teacher_pred"])
    with torch.no_grad():
        assert not torch.equal(observed["teacher_pred"], model(inputs))
    # (training, adapters disabled) at the teacher's forward
    assert modes[0] == (False, True)
    assert model.training and not model.base_model.model.block.training
    assert not model.base_model.model.block.proj.disable_adapters
    for component in (trained_component, teacher_component):
        for actual, loaded in zip(
            actor[component].parameters(), actor_with_loaded_teacher[component].parameters(), strict=True
        ):
            assert actual.requires_grad == loaded.requires_grad
            assert actual.grad is None if loaded.grad is None else torch.equal(actual.grad, loaded.grad)
