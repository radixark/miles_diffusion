"""Distributed counterpart to the independent-reference CPU contract.

    real PEFT checkpoint --> rank 0 CPU / rank 1 meta --> same FSDP mesh
       |                         |                          |
       +--> dense oracle         +--> full / LoRA ref       +--> LoRA actor
                                        frozen                  gradients + AdamW
    role checkpoint_path --> base component --> optional pretrained adapter (one PEFT directory per component)

Native CPU offload and GPU-resident references must produce the same outputs.
LoRA-base evaluation must leave adapter execution and adapter gradients intact.
A LoRA-base teacher must predict what the teacher loaded from the actor's checkpoint predicts, bit for bit.
Frozen parameters stored in the forward dtype must give the outputs and adapter gradients of master-dtype ones, bit
for bit.
"""

import itertools
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from peft import PeftModel
from tests.fast.backends.fsdp_utils.test_reference_models import (
    TinyBackend,
    TinyPipelineConfig,
    component_adapter_paths,
    load_actor_forward_method,
    make_actor_forward_harness,
    make_model_loader_args,
    save_component_lora_adapters,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from miles.backends.fsdp_utils.model_loader import load_fsdp_models


def load_dense_model(checkpoint_path, component, adapter_path, *, trainable=False):
    model = TinyBackend().load_component(
        component, checkpoint_path=checkpoint_path, master_dtype=torch.float32, materialize_weights=True
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=trainable)
    model.train(trainable)
    return model.cuda()


def local_tensor(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def check_roles(mesh, adapter_paths, reference_has_adapter, cpu_offload):
    args, backend, config = make_model_loader_args(), TinyBackend(), TinyPipelineConfig()
    parallel = SimpleNamespace(get_mesh=lambda name: mesh, get_optional_mesh=lambda name: None)
    actor = load_fsdp_models(
        args, backend, config, parallel, checkpoint_path="actor", lora_adapter_paths=adapter_paths, trainable=True
    )
    reference = load_fsdp_models(
        args,
        backend,
        config,
        parallel,
        checkpoint_path="reference",
        lora_adapter_paths=adapter_paths if reference_has_adapter else None,
        cpu_offload=cpu_offload,
    )
    teacher = load_fsdp_models(
        args,
        backend,
        config,
        parallel,
        checkpoint_path="teacher",
        lora_adapter_paths=adapter_paths,
        cpu_offload=cpu_offload,
    )
    teacher_of_actor_checkpoint = load_fsdp_models(args, backend, config, parallel, checkpoint_path="actor")
    inputs = torch.arange(6, dtype=torch.float32, device="cuda").reshape(2, 3) / 10
    for component, adapter_path in zip(args.update_weight_target_modules, adapter_paths, strict=True):
        oracle = load_dense_model("actor", component, adapter_path, trainable=True)
        reference_oracle = load_dense_model("reference", component, adapter_path if reference_has_adapter else None)
        teacher_oracle = load_dense_model("teacher", component, adapter_path)
        optimizer = torch.optim.AdamW(actor[component].parameters(), lr=0.01)
        oracle_optimizer = torch.optim.AdamW(oracle.parameters(), lr=0.01)
        expected_device = "cpu" if cpu_offload else "cuda"
        frozen_parameters_before_update = {}
        for role, model in (("ref", reference[component]), ("teacher", teacher[component])):
            assert not model.training
            for name, parameter in model.named_parameters():
                assert not parameter.requires_grad and local_tensor(parameter).device.type == expected_device
                if cpu_offload:
                    assert local_tensor(parameter).is_pinned()
                frozen_parameters_before_update[role, name] = local_tensor(parameter).detach().clone()
        with torch.no_grad():
            target = reference_oracle(inputs)
            torch.testing.assert_close(teacher[component](inputs), teacher_oracle(inputs))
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
        expected_actor_output = oracle(inputs)
        (expected_actor_output - target).square().mean().backward()
        torch.testing.assert_close(observed["ref_pred"], target)
        torch.testing.assert_close(observed["new_pred"], expected_actor_output)
        for actual, expected in zip(actor[component].parameters(), oracle.parameters(), strict=True):
            if actual.requires_grad:
                torch.testing.assert_close(actual.grad.full_tensor(), expected.grad, atol=2e-6, rtol=2e-6)
        optimizer.step()
        oracle_optimizer.step()
        for actual, expected in zip(actor[component].parameters(), oracle.parameters(), strict=True):
            torch.testing.assert_close(actual.full_tensor(), expected, atol=2e-6, rtol=2e-6)
        for role, model in (("ref", reference[component]), ("teacher", teacher[component])):
            for name, parameter in model.named_parameters():
                assert parameter.grad is None
                torch.testing.assert_close(local_tensor(parameter), frozen_parameters_before_update[role, name])

        actor[component].zero_grad(set_to_none=True)
        oracle.zero_grad(set_to_none=True)
        base_oracle = load_dense_model("actor", component, None)
        with torch.no_grad():
            base_target = base_oracle(inputs)
        forward_count = actor[component].base_model.model.forward_count.item()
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
        expected_actor_output = oracle(inputs)
        (expected_actor_output - base_target).square().mean().backward()
        torch.testing.assert_close(observed["ref_pred"], base_target)
        assert actor[component].training
        assert not actor[component].base_model.model.block.proj.disable_adapters
        assert actor[component].base_model.model.forward_count.item() == forward_count + 2  # reference + actor
        for actual, expected in zip(actor[component].parameters(), oracle.parameters(), strict=True):
            if actual.requires_grad:
                torch.testing.assert_close(actual.grad.full_tensor(), expected.grad, atol=2e-6, rtol=2e-6)
        optimizer.step()
        oracle_optimizer.step()
        for actual, expected in zip(actor[component].parameters(), oracle.parameters(), strict=True):
            torch.testing.assert_close(actual.full_tensor(), expected, atol=2e-6, rtol=2e-6)

        teacher_preds, adapter_grads = [], []
        for teacher_source in ({"teacher_models": teacher_of_actor_checkpoint}, {"teacher_is_lora_base": True}):
            actor[component].zero_grad(set_to_none=True)
            harness, observed = make_actor_forward_harness(
                actor, {}, component, inputs, "none", teacher_guidance_scale=1.0, **teacher_source
            )
            load_actor_forward_method()(
                harness,
                None,
                [],
                microbatch_id=0,
                optim_step_idx=0,
                train_output_inputs=[],
                metrics=None,
            ).backward()
            teacher_preds.append(observed["teacher_pred"])
            adapter_grads.append(
                [
                    parameter.grad.full_tensor()
                    for parameter in actor[component].parameters()
                    if parameter.requires_grad
                ]
            )
        assert torch.equal(*teacher_preds)
        assert not torch.equal(teacher_preds[0], observed["new_pred"])
        assert actor[component].training
        assert not actor[component].base_model.model.block.proj.disable_adapters
        assert adapter_grads[0] and all(map(torch.equal, *adapter_grads))


def check_frozen_params_in_forward_dtype(mesh, adapter_paths):
    """fp32 master, bf16 forward: the LoRA actor's base and a frozen teacher stored in bf16, against both in fp32."""
    parallel = SimpleNamespace(get_mesh=lambda name: mesh, get_optional_mesh=lambda name: None)
    inputs = (torch.arange(6, dtype=torch.float32, device="cuda").reshape(2, 3) / 10).to(torch.bfloat16)
    observed = []
    for stored_in_forward_dtype in (False, True):
        args, backend, config = make_model_loader_args(), TinyBackend(), TinyPipelineConfig()
        args.diffusion_forward_dtype = "bf16"
        args.fsdp_frozen_params_in_forward_dtype = stored_in_forward_dtype
        actor = load_fsdp_models(
            args, backend, config, parallel, checkpoint_path="actor", lora_adapter_paths=adapter_paths, trainable=True
        )
        teacher = load_fsdp_models(args, backend, config, parallel, checkpoint_path="teacher")
        frozen_dtype = torch.bfloat16 if stored_in_forward_dtype else torch.float32
        for component in args.update_weight_target_modules:
            for parameter in actor[component].parameters():
                assert parameter.dtype == (torch.float32 if parameter.requires_grad else frozen_dtype)
            assert {parameter.dtype for parameter in teacher[component].parameters()} == {frozen_dtype}
            output = actor[component](inputs)
            output.float().square().mean().backward()
            with torch.no_grad():
                teacher_output = teacher[component](inputs)
            adapter_grads = [
                parameter.grad.full_tensor() for parameter in actor[component].parameters() if parameter.requires_grad
            ]
            assert adapter_grads and all(grad.dtype == torch.float32 and grad.any() for grad in adapter_grads)
            observed.append((component, stored_in_forward_dtype, [output.detach(), teacher_output, *adapter_grads]))
    num_components = len(observed) // 2
    for (component, _, in_master_dtype), (same_component, _, stored) in zip(
        observed[:num_components], observed[num_components:], strict=True
    ):
        assert component == same_component
        assert all(map(torch.equal, in_master_dtype, stored)), component


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    adapter_root = Path(sys.argv[1])
    if dist.get_rank() == 0:
        save_component_lora_adapters(adapter_root)
    dist.barrier()
    for reference_has_adapter, cpu_offload in itertools.product((False, True), repeat=2):
        check_roles(mesh, component_adapter_paths(adapter_root), reference_has_adapter, cpu_offload)
    check_frozen_params_in_forward_dtype(mesh, component_adapter_paths(adapter_root))
    dist.barrier()
    if dist.get_rank() == 0:
        print("OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
