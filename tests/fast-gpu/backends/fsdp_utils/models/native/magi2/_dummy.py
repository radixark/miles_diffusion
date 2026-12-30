"""A small MAGI-2 with random weights, saved as the release is, and random packed inputs for it."""

import json

import torch
from safetensors.torch import save_file

from miles.backends.fsdp_utils.models.native.magi2 import loading, modeling

# FlashAttention-3 is built for Hopper alone, 4 is what Blackwell runs.
ATTENTION_BACKEND = (
    "_flash_4" if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (10, 0) else "_flash_3"
)

# Every kind of layer, with the released model's head and expert widths: the kernels' own code paths depend on them.
CONFIG = dict(
    num_layers=4,
    hidden_size=2048,
    num_heads=16,
    num_kv_heads=8,
    head_dim=128,
    intermediate_size=4096,
    modality_layers=(0, 3),
    moe_layers=(1, 2),
    moe_dim=2048,
    num_moe_heads=4,
    experts_per_head=32,
    top_k=8,
    expert_intermediate_size=2048,
    shared_expert_intermediate_size=1024,
    modality_expert_intermediate_size=1024,
    text_channels=256,
)


def sglang_config(config=CONFIG):
    """sglang-diffusion's config of the same model."""
    from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2BaseArchConfig, Magi2BaseConfig

    return Magi2BaseConfig(
        arch_config=Magi2BaseArchConfig(
            num_layers=config["num_layers"],
            hidden_size=config["hidden_size"],
            num_attention_heads=config["num_heads"],
            num_query_groups=config["num_kv_heads"],
            head_dim=config["head_dim"],
            mm_layers=config["modality_layers"],
            moe_layers=config["moe_layers"],
            dense_intermediate_size=config["intermediate_size"],
            split_merge_intermediate_size=config["moe_dim"],
            moe_num_heads=config["num_moe_heads"],
            moe_num_experts=config["experts_per_head"],
            moe_top_k=config["top_k"],
            moe_expert_intermediate_size=config["expert_intermediate_size"],
            moe_shared_expert_intermediate_size=config["shared_expert_intermediate_size"],
            moe_modality_expert_intermediate_size=config["modality_expert_intermediate_size"],
            text_in_channels=config["text_channels"],
        )
    )


def released_config(config):
    """``config``, ``Magi2Transformer``'s arguments, as the release's config.json names them."""
    if unknown := set(config) - set(loading.CONFIG_ARGUMENTS.values()):
        raise ValueError(f"the release's config.json has no entry for {sorted(unknown)}")
    released = {}
    for key, argument in loading.CONFIG_ARGUMENTS.items():
        if argument in config:
            section, _, name = key.rpartition(".")
            (released.setdefault(section, {}) if section else released)[name] = config[argument]
    return released


def save_checkpoint(folder, config=CONFIG):
    """Write ``<folder>/transformer`` with ``config`` and random weights in the release's dtypes."""
    torch.manual_seed(0)
    model = modeling.Magi2Transformer(**config)
    state = {}
    for name, tensor in model.state_dict().items():
        if "norm.weight" in name:
            tensor = 1 + 0.1 * torch.randn(tensor.shape)
        elif name.endswith(".sinks"):
            tensor = torch.rand(tensor.shape) * 10 - 2
        elif name.endswith((".bias", "expert_bias")):
            tensor = 0.1 * torch.randn(tensor.shape)
        else:
            tensor = torch.randn(tensor.shape) / tensor.shape[-1] ** 0.5
            if "gate_up" in name:
                tensor = 6 * tensor  # some features reach SwiGLU's clamp at 7
        state[loading.checkpoint_name(name)] = tensor.to(loading.tensor_dtype(name, torch.bfloat16)).contiguous()
    component = folder / "transformer"
    component.mkdir(parents=True)
    save_file(state, component / "model.safetensors")
    index = {"weight_map": dict.fromkeys(state, "model.safetensors")}
    (component / "model.safetensors.index.json").write_text(json.dumps(index))
    (component / "config.json").write_text(json.dumps(released_config(config)))


def packed_inputs(
    num_video=1500, num_audio=60, num_text=120, num_reference=90, num_padding=8, text_channels=256, seed=1
):
    """Keyword arguments of the model's forward: [video] [audio] [text] [reference audio] [reference video] [padding].

    The reference rows make a rank's modalities interleave.
    """
    generator = torch.Generator().manual_seed(seed)
    parts = [
        (modeling.VIDEO, num_video),
        (modeling.AUDIO, num_audio),
        (modeling.TEXT, num_text),
        (modeling.AUDIO, num_reference // 3),
        (modeling.VIDEO, num_reference - num_reference // 3),
        (modeling.TEXT, num_padding),
    ]
    modality = torch.cat([torch.full((count,), tag) for tag, count in parts])
    is_text = modality == modeling.TEXT
    latents = torch.randn(len(modality), 64, generator=generator) * ~is_text[:, None]
    latents[modality == modeling.VIDEO, 48:] = 0
    position = torch.arange(len(modality), dtype=torch.float32)
    coords = torch.ones(len(modality), 10)
    coords[:, :4] = torch.stack([position % 97, position // 150, position // 15 % 10, position % 15], dim=1)
    coords[:, 4:] = torch.tensor([12.0, 10, 15, 12, 10, 15])
    coords[is_text, 1:] = torch.tensor([0.0, 0, 0, num_text, 1, 1, 1, 1, 1])
    time_features = torch.rand(len(modality), 64, generator=generator)
    num_valid = len(modality) - num_padding
    time_features[num_valid:] = 0
    inputs = dict(
        latents=latents,
        text=torch.randn(int(is_text.sum()), text_channels, generator=generator),
        text_index=is_text.cumsum(0) - 1,
        coords=coords,
        modality=modality,
        time_features=time_features,
    )
    return {name: x.cuda() for name, x in inputs.items()} | {"num_valid": num_valid}
