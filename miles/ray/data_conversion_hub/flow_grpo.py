"""Convert Flow-GRPO rollout samples into flat train-pair payloads."""

from typing import Any

import torch

from miles.ray.data_conversion_hub import labels_rollout_shape, rollout_shape_labels
from miles.ray.data_conversion_hub.streams import own_row, stream_rollouts
from miles.utils.types import RolloutDebugTensors, RolloutStreamData, Sample


@labels_rollout_shape
def expand_samples_to_train_pairs(
    args,
    samples: list[Sample],
    rewards: list[float],
    raw_rewards: list[float],
) -> dict[str, Any]:
    """Flat train pairs in sample-major order (all pairs for sample 0, then sample 1, ...).

    A pair's per-step fields are keyed by latent stream name, like an SFT pair's ``latent``.
    """
    train_data: list[dict[str, Any]] = []
    for sample, rew, raw_r in zip(samples, rewards, raw_rewards, strict=True):
        if sample.denoising_env is None:
            raise ValueError("Sample missing denoising_env")
        per_sample_features = _build_per_sample_features(
            sample,
            reward=rew,
            raw_reward=raw_r,
            denoising_env=sample.denoising_env,
        )
        use_noise_replay = bool(getattr(args, "diffusion_sde_noise_replay", False))
        scored_streams = getattr(args, "sde_step_backend_path", None)
        stream_steps = {
            stream_name: _build_stream_steps(
                sample,
                stream_rollout,
                stream_name=stream_name,
                require_sde_rng_states=use_noise_replay
                and (scored_streams is None or stream_name in scored_streams),
                keep_log_prob_rollout=use_noise_replay,
            )
            for stream_name, stream_rollout in stream_rollouts(args, sample).items()
        }
        # The engine rolls every stream out over the same SDE steps, so the streams' step lists line up.
        for step_by_stream in zip(*stream_steps.values(), strict=True):
            pair: dict[str, Any] = dict(per_sample_features)
            for stream_name, per_step in zip(stream_steps, step_by_stream, strict=True):
                for key, value in per_step.items():
                    pair.setdefault(key, {})[stream_name] = value
            train_data.append(pair)

    if not train_data:
        raise ValueError("No train pairs were produced from rollout samples")

    return {"train_data": train_data}


def _to_cpu(value):
    return value.detach().cpu() if isinstance(value, torch.Tensor) else value


def _build_stream_steps(
    sample: Sample,
    stream_rollout: RolloutStreamData,
    *,
    stream_name: str = "visual",
    require_sde_rng_states: bool = False,
    keep_log_prob_rollout: bool = False,
) -> list[dict[str, Any]]:
    """One stream's per-step pair fields, one dict per selected SDE step."""
    traj = stream_rollout.dit_trajectory
    rollout_log_probs = stream_rollout.rollout_log_probs
    if traj is None or traj.timesteps is None or traj.sigmas is None or rollout_log_probs is None:
        raise ValueError("Sample missing dit_trajectory timesteps/sigmas or rollout_log_probs")
    per_timestep_features, idx = _build_per_timestep_features(
        sample,
        traj=traj,
        rollout_log_probs=rollout_log_probs,
        keep_log_prob_rollout=keep_log_prob_rollout,
    )
    steps = [{key: _to_cpu(tensor[t]) for key, tensor in per_timestep_features.items()} for t in range(len(idx))]
    if stream_rollout.rollout_sde_rng_states is not None:
        rng = stream_rollout.rollout_sde_rng_states
        rng_pos = {int(step): pos for pos, step in enumerate(rng.step_indices.tolist())}
        missing_steps = [int(s) for s in idx.tolist() if int(s) not in rng_pos]
        if missing_steps:
            raise ValueError(
                f"rollout_sde_rng_states for stream {stream_name!r} lacks steps {missing_steps} "
                f"(have {sorted(rng_pos)}, sample_index={sample.index})"
            )
        for per_step, step_idx in zip(steps, idx.tolist(), strict=True):
            per_step["sde_rng_state"] = own_row(rng.states[rng_pos[int(step_idx)]])
            per_step["sde_rng_device"] = rng.generator_device
    elif require_sde_rng_states:
        raise ValueError(
            f"--diffusion-sde-noise-replay requires rollout_sde_rng_states for scored stream {stream_name!r} "
            f"(sample_index={sample.index}); ensure the rollout engine supports rollout_return_sde_rng_states"
        )
    pair_debug_steps = None
    if stream_rollout.rollout_debug_tensors is not None:
        pair_debug_steps = _slice_rollout_debug_for_train_pairs(stream_rollout.rollout_debug_tensors, sde_idx=idx)
    if pair_debug_steps is not None:
        if len(pair_debug_steps) != len(steps):
            raise ValueError(
                f"rollout_debug_tensors step count {len(pair_debug_steps)} != train pairs {len(steps)} "
                f"(sample_index={sample.index})"
            )
        for per_step, debug_step in zip(steps, pair_debug_steps, strict=True):
            per_step["rollout_debug_tensors"] = debug_step
    return steps


def _build_per_sample_features(
    sample: Sample,
    *,
    reward: float,
    raw_reward: float,
    denoising_env,
) -> dict[str, Any]:
    """Fields shared by every train pair produced from one sample."""
    features = {
        "advantage": float(reward),
        "denoising_env": denoising_env,
        "sample_index": sample.index,
        "prompt": sample.prompt,
        "raw_reward": float(raw_reward),
    }
    features.update(rollout_shape_labels(sample))
    return features


def _build_per_timestep_features(
    sample: Sample,
    *,
    traj,
    rollout_log_probs: torch.Tensor,
    keep_log_prob_rollout: bool = False,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Fields with one row per selected denoising step.

    ``traj.latents`` is either the full 0..T trajectory or the filtered window
    the rollout requested; ``latent_step_indices`` maps original step numbers
    to array positions, so pairing never assumes the array is contiguous.
    Timesteps and sigmas are the full [T+1] schedule (terminal included) and
    log_probs the full [T]; all are indexed by original step number.
    """
    sde_idx = (sample.train_metadata or {}).get("sde_step_indices")
    assert sde_idx is not None, "SDE step indices are required for training"
    # Keep producer dtype: the train actor casts on consumption (stack_train_pair_field).
    all_latents = traj.latents
    timesteps = traj.timesteps
    sigmas = traj.sigmas

    if traj.latent_step_indices is None:
        position = {step: step for step in range(len(all_latents))}
    else:
        position = {int(step): pos for pos, step in enumerate(traj.latent_step_indices.tolist())}
    needed = sorted({int(s) for s in sde_idx} | {int(s) + 1 for s in sde_idx})
    missing = [step for step in needed if step not in position]
    if missing:
        provenance = "echoed" if traj.latent_step_indices is not None else "absent (engine must echo it)"
        raise ValueError(
            f"trajectory lacks latents for steps {missing} (have {sorted(position)}); "
            f"latent_step_indices {provenance}"
        )

    idx = torch.as_tensor(sde_idx, dtype=torch.long)
    features = {
        "latent": [own_row(all_latents[position[int(s)]]) for s in sde_idx],
        "next_latent": [own_row(all_latents[position[int(s) + 1]]) for s in sde_idx],
        "timestep": timesteps[idx],
        "sigma": sigmas[idx],
        "next_sigma": sigmas[idx + 1],
        # The first sigma below 1 on this sample's grid; the SDE kernel substitutes it at sigma == 1.
        "sigma_max": sigmas[1].expand(len(idx)),
        "log_prob_old": rollout_log_probs[idx],
    }
    if rollout_shape_labels(sample) or keep_log_prob_rollout:
        # Recompute reassigns log_prob_old, so this alias keeps the original rollout value.
        features["log_prob_rollout"] = features["log_prob_old"]
    return features, idx


def _slice_rollout_debug_for_train_pairs(
    dbg: RolloutDebugTensors,
    *,
    sde_idx: torch.Tensor | None = None,
) -> list[dict[str, torch.Tensor]] | None:
    """Slice per-sample rollout debug tensors into one debug payload per train pair."""
    rollout_to_train_pair_fields = {
        "rollout_variance_noises": "rollout_step_variance_noise",
        "rollout_prev_sample_means": "rollout_step_prev_sample_mean",
        "rollout_noise_std_devs": "rollout_step_noise_std_dev",
        "rollout_model_outputs": "rollout_step_model_output",
    }
    indexed: dict[str, Any] = {}
    for rollout_key, train_pair_key in rollout_to_train_pair_fields.items():
        tensor = getattr(dbg, rollout_key, None)
        if tensor is None:
            continue
        tensor = _to_cpu(tensor)
        if sde_idx is not None:
            tensor = [own_row(tensor[int(s)]) for s in sde_idx]
        indexed[train_pair_key] = tensor

    if not indexed:
        return None

    num_steps = len(next(iter(indexed.values())))
    for key, tensor in indexed.items():
        if len(tensor) != num_steps:
            raise ValueError(f"Rollout debug field {key!r} has {len(tensor)} steps, expected {num_steps}")

    return [{key: tensor[step] for key, tensor in indexed.items()} for step in range(num_steps)]
