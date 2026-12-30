"""Two ranks read their own halves of a safetensors checkpoint.

    files hold the state dict   --> both ranks on meta --> rows [0:2] on rank 0, rows [2:4] on rank 1, GPU or CPU offload
                                    in fp32 shards, or in bf16 ones when frozen parameters take the forward dtype
                                    a buffer no file holds --> the value this rank's constructor computed
    another name in the files   --> ValueError on both ranks
    another name on rank 1 only --> the same error on both ranks: the ranks agree before either reads
    files seen by rank 1 only   --> ValueError on both ranks before either builds
"""

import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from tests.fast.backends.fsdp_utils.test_reference_models import TinyPipelineConfig, make_model_loader_args
from tests.fast.backends.fsdp_utils.test_safetensors_load import FileBackend, save_checkpoint, saved_weight
from torch.distributed.device_mesh import init_device_mesh

from miles.backends.fsdp_utils import checkpoint
from miles.backends.fsdp_utils.model_loader import load_fsdp_models
from miles.backends.fsdp_utils.parallel import isolate_from_default_group
from miles.utils.distributed_utils import group_timeout, init_gloo_group


class RankTaggedBackend(FileBackend):
    """A buffer outside the state dict whose constructor value differs between the ranks; rank 0 sees no files
    under a checkpoint named `rank1-only`."""

    def safetensors_files(self, component, *, checkpoint_path):
        if Path(checkpoint_path).name == "rank1-only" and dist.get_rank() == 0:
            return None
        return super().safetensors_files(component, checkpoint_path=checkpoint_path)

    def load_component(self, component, **kwargs):
        model = super().load_component(component, **kwargs)
        model.register_buffer("built_on_rank", torch.tensor(float(dist.get_rank())), persistent=False)
        return model


def load(mesh, path, cpu_offload, stored_dtype=torch.float32):
    parallel = SimpleNamespace(get_mesh=lambda name: mesh, get_optional_mesh=lambda name: None)
    args, backend = make_model_loader_args(), RankTaggedBackend()
    args.use_lora = False
    if stored_dtype == torch.bfloat16:
        args.diffusion_forward_dtype, args.fsdp_frozen_params_in_forward_dtype = "bf16", True
    models = load_fsdp_models(
        args, backend, TinyPipelineConfig(), parallel, checkpoint_path=str(path), cpu_offload=cpu_offload
    )
    for model in models.values():
        shard = model.block.proj.weight.to_local()
        assert shard.shape == (2, 3) and shard.dtype == stored_dtype
        assert shard.device.type == ("cpu" if cpu_offload else "cuda")
        assert model.forward_count.device.type == "cuda" and model.forward_count.item() == 0
        assert model.built_on_rank.device.type == "cuda" and model.built_on_rank.item() == dist.get_rank()
    return models, backend.materialize_requests


def check_checkpoint_round_trip(model, root, rank):
    expected = model.block.proj.weight.to_local().detach().clone()
    ckpt_dir = root / "round_trip"
    actor = SimpleNamespace(
        model=model,
        optimizer=None,
        ema_optimizer=None,
        lr_scheduler=None,
        global_step=3,
        micro_step=5,
        train_pipeline_config=SimpleNamespace(optimizer_state_allowed_missing=()),
        args=SimpleNamespace(
            save=str(ckpt_dir),
            load=str(ckpt_dir),
            ckpt_step=1,
            use_lora=False,
            no_save_optim=True,
            no_load_optim=True,
            no_load_rng=True,
            save_total_limit=None,
            start_rollout_id=None,
        ),
    )
    checkpoint.save(actor, iteration=0)
    with torch.no_grad():
        model.block.proj.weight.to_local().zero_()
    payload = checkpoint.load(actor)
    assert payload is not None
    checkpoint.finalize_load(actor, payload)
    assert torch.equal(model.block.proj.weight.to_local(), expected), f"rank {rank} mismatch after DCP reload"


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    backend = sys.argv[2] if len(sys.argv) > 2 else "nccl"
    timeout = timedelta(minutes=42)
    dist.init_process_group(backend, timeout=timeout, device_id=torch.device("cuda", torch.cuda.current_device()))
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    assert mesh.get_group() is dist.group.WORLD
    isolated = isolate_from_default_group(mesh.get_group())
    assert isolated is not dist.group.WORLD
    assert group_timeout(isolated) == timeout
    rank, root = dist.get_rank(), Path(sys.argv[1])
    if rank == 0:
        save_checkpoint(root / "state")
        save_checkpoint(root / "renamed", name="block.proj.kernel")
        save_checkpoint(root / "rank1-only")
    dist.barrier()
    inputs = torch.ones(2, 3, device="cuda")
    gpu_model = None
    for cpu_offload in (False, True):
        models, materialize_requests = load(mesh, root / "state", cpu_offload)
        assert materialize_requests == [False, False]
        if not cpu_offload:
            gpu_model = models["transformer"]
        for component, model in models.items():
            expected = saved_weight(component).float()
            assert torch.equal(model.block.proj.weight.to_local().cpu(), expected[2 * rank : 2 * rank + 2])
            with torch.no_grad():
                torch.testing.assert_close(model(inputs).cpu(), (inputs.cpu() @ expected.T).tanh())
        # frozen parameters stored in the forward dtype: each rank reads its slice into bf16 shards
        models, _ = load(mesh, root / "state", cpu_offload, stored_dtype=torch.bfloat16)
        for component, model in models.items():
            expected = saved_weight(component)[2 * rank : 2 * rank + 2]
            assert torch.equal(model.block.proj.weight.to_local().cpu(), expected)

        for path in ("renamed", "renamed" if rank == 1 else "state"):
            # Both ranks raise, also when only rank 1's copy holds another name: rank 0 must not enter the read alone.
            try:
                load(mesh, root / path, cpu_offload)
            except ValueError as error:
                assert "do not hold the model's state dict" in str(error) and "rank 1" in str(error)
            else:
                raise AssertionError(f"{path}: expected a ValueError on every rank")
        try:
            load(mesh, root / "rank1-only", cpu_offload)
        except ValueError as error:
            assert "are seen on ranks [1] only" in str(error)
        else:
            raise AssertionError("rank1-only: expected a ValueError on every rank")
    check_checkpoint_round_trip(gpu_model, root, rank)
    assert group_timeout(init_gloo_group()) == timeout
    dist.barrier()
    if rank == 0:
        print("OK")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
