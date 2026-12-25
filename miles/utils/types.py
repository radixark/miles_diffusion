from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch
from safetensors.torch import load

if TYPE_CHECKING:
    from miles.utils.output_store import StoredTensor
    from miles.streams.groups import StreamGroup


def decode_tensor(data: bytes) -> torch.Tensor:
    """Deserialize safetensors raw bytes to a CPU tensor (single key ``t``)."""
    return load(data)["t"]


@dataclass
class RolloutDebugTensors:
    """Rollout debug tensors on ``Sample``; each tensor has a leading timestep dimension."""

    rollout_variance_noises: torch.Tensor | None = None
    rollout_prev_sample_means: torch.Tensor | None = None
    rollout_noise_std_devs: torch.Tensor | None = None
    rollout_model_outputs: torch.Tensor | None = None


@dataclass
class CondKwargs:
    txt_seq_lens: list[int] | None = None
    freqs_cis: list[torch.Tensor] | None = None
    img_shapes: list[list[tuple[int, int, int]]] | None = None
    encoder_hidden_states: list[torch.Tensor] | None = None
    audio_encoder_hidden_states: list[torch.Tensor] | None = None
    encoder_attention_mask: list[torch.Tensor] | None = None
    audio_encoder_attention_mask: list[torch.Tensor] | None = None
    pooled_projections: list[torch.Tensor] | None = None
    # MiniMax H3 packed-sequence replay metadata (from rollout denoising_env).
    h3_packed_layout: dict | None = None
    h3_token_tags: torch.Tensor | None = None
    # MiniMax H3 Ref2VA: the request's reference rows as the rollout fed them, and their times (1 is clean).
    h3_reference_visual: torch.Tensor | None = None
    h3_reference_audio: torch.Tensor | None = None
    h3_reference_visual_timestep: float | None = None
    h3_reference_audio_timestep: float | None = None
    # Krea2: joint text+image 3-axis RoPE coordinates (seq_len, 3).
    pos: torch.Tensor | None = None
    # Krea2: joint text+image key mask (seq_len,); None when every text token is valid.
    mask: torch.Tensor | None = None
    # Cosmos3: token-level conditioning (no separate text encoder).
    text_ids: torch.Tensor | None = None
    text_mask: torch.Tensor | None = None
    fps: float | None = None
    # Model-specific conditioning fields not listed above (populated generically during rollout parsing).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DenoisingEnv:
    image_kwargs: Any | None = None
    pos_cond_kwargs: CondKwargs | None = None
    neg_cond_kwargs: CondKwargs | None = None
    guidance: Any | None = None


@dataclass
class DiTTrajectory:
    latents: torch.Tensor | None = None
    timesteps: torch.Tensor | None = None
    sigmas: torch.Tensor | None = None
    # [K] original step index of each latent; None means the full 0..T trajectory.
    latent_step_indices: torch.Tensor | None = None


@dataclass
class RolloutStreamData:
    """One latent stream's rollout data; the primary stream's is the same three fields at a response's top level."""

    rollout_log_probs: torch.Tensor | None = None
    rollout_debug_tensors: RolloutDebugTensors | None = None
    dit_trajectory: DiTTrajectory | None = None
    # An extra stream's rollout settings as the engine applied them, echoed in its response.
    rollout_sde_kernel: dict[str, Any] | None = None


@dataclass(frozen=True)
class GeneratedMedia:
    """What one sample generated, by stream name; the record every reward scores.

    ``visual`` is ``Sample.generated_output`` and ``audio`` is ``Sample.generated_audio``, renamed only in
    `Sample.generated_media`. With ``--use-output-store`` a tensor field is a ``StoredTensor`` until a reward actor
    reads it.
    """

    # [C, F, H, W]; F == 1 for an image.
    visual: torch.Tensor | StoredTensor | None = None
    # [C, L] waveform at audio_sample_rate.
    audio: torch.Tensor | StoredTensor | None = None
    audio_sample_rate: int | None = None
    # Decoded media for any additional modality stream (e.g. "action", "depth") and per-stream metadata.
    extra_media: dict[str, torch.Tensor | StoredTensor] = field(default_factory=dict)
    extra_media_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get_stream(self, name: str) -> torch.Tensor | StoredTensor | None:
        if name == "visual":
            return self.visual
        if name == "audio":
            return self.audio
        return self.extra_media.get(name)


@dataclass
class Sample:
    """The sample generated.

    Diffusion image rollout: fill from sglang-diffusion ``POST /rollout/generate`` via
    `apply_rollout_image_response`
    """

    group_index: int | None = None
    index: int | None = None
    # correlation id from rollout engine (e.g. UUID string)
    request_id: str | None = None
    # prompt
    prompt: str = ""
    # Reference media {"type", "uri", "role", ...}; <Picture i> in the prompt is the i-th entry.
    conditions: list[dict[str, Any]] = field(default_factory=list)
    # SFT supervised media: {"visual": video or image, "audio"?: ...}.
    target: dict[str, Any] = field(default_factory=dict)
    # reproducibility
    seed: int | None = None
    # Per-group resolution set by --diffusion-shape-strategy-path; None when fixed.
    height: int | None = field(default=None, kw_only=True)
    width: int | None = field(default=None, kw_only=True)
    # Per-group frame count drawn from --diffusion-num-frames-buckets; None when fixed.
    num_frames: int | None = field(default=None, kw_only=True)
    # Eager tensor on CPU. Image rollout shape: ``[C, T, H, W]`` (``T==1`` typical).
    # With --use-output-store, a StoredTensor from generation until its reward, then None (or a tensor kept for media).
    generated_output: torch.Tensor | None = None
    # [C, L] waveform at audio_sample_rate, for engines that also return audio (e.g. H3 t2va).
    # With --use-output-store it is stored and released with generated_output.
    generated_audio: torch.Tensor | None = None
    audio_sample_rate: int | None = None
    # Decoded outputs & metadata for non-visual/non-audio streams (e.g. "action", "depth").
    extra_generated_media: dict[str, Any] = field(default_factory=dict)
    extra_media_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    rollout_log_probs: torch.Tensor | None = None
    rollout_debug_tensors: RolloutDebugTensors | None = None
    denoising_env: DenoisingEnv | None = None
    dit_trajectory: DiTTrajectory | None = None
    # The other latent streams the engine rolled out, by name; rollout_log_probs, rollout_debug_tensors and
    # dit_trajectory above are the primary stream's.
    extra_streams: dict[str, RolloutStreamData] = field(default_factory=dict)
    # The output store object holding this sample's stored tensors (a radix_transfer_plugins StoreRef).
    rollout_store_ref: Any | None = None

    inference_time_s: float | None = None
    # dispatch-time backlog observed when this sample's parse / reward was submitted
    parser_max_queue_depth: float | None = None
    # per reward pool, keyed by pool name
    reward_max_queue_depth: dict[str, float] | None = None
    peak_memory_mb: float | None = None

    # Scalar from single RM (e.g. pickscore) or dict when combining multiple RMs
    # (--reward-key selects the scalar used for GRPO / logging).
    reward: float | dict[str, Any] | None = None

    class Status(Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        ABORTED = "aborted"
        # Indicates a recoverable or non-critical failure during generation (e.g., tool call failure,
        # external API error, parsing error). Unlike ABORTED, FAILED samples may still contain partial
        # valid output and can be retried or handled gracefully.
        FAILED = "failed"

    status: Status = Status.PENDING

    metadata: dict = field(default_factory=dict)
    # metadata used during training, e.g., what loss to use for this sample.
    train_metadata: dict | None = None

    non_generation_time: float = 0.0  # time spent in non-generation steps

    def to_dict(self):
        value = self.__dict__.copy()
        value["status"] = self.status.value
        return value

    @staticmethod
    def from_dict(data: dict):
        data = dict(data)
        data["status"] = Sample.Status(data["status"])
        field_names = set(Sample.__dataclass_fields__.keys())
        init_data = {k: v for k, v in data.items() if k in field_names}
        sample = Sample(**init_data)

        for key, value in data.items():
            if key not in field_names:
                setattr(sample, key, value)

        return sample

    def get_reward_value(self, args, group: StreamGroup | None = None) -> float:
        if group is not None:
            if isinstance(self.reward, dict):
                if group.name in self.reward:
                    return float(self.reward[group.name])
                if group.reward_key and group.reward_key in self.reward:
                    return float(self.reward[group.reward_key])
            elif self.reward is not None:
                return float(self.reward)
        reward_key = getattr(args, "reward_key", None)
        if isinstance(self.reward, dict) and reward_key:
            return float(self.reward[reward_key])
        return self.reward if not reward_key else self.reward[reward_key]

    @property
    def generated_media(self) -> GeneratedMedia:
        """What this sample generated, as rewards score it."""
        return GeneratedMedia(
            visual=self.generated_output,
            audio=self.generated_audio,
            audio_sample_rate=self.audio_sample_rate,
            extra_media=dict(self.extra_generated_media) if self.extra_generated_media else {},
            extra_media_metadata={k: dict(v) for k, v in (self.extra_media_metadata or {}).items()},
        )
