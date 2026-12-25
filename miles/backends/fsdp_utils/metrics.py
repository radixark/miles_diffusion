"""What the FSDP train loop logs, and how each metric reduces across ranks."""

from collections.abc import Collection

import torch

from miles.utils.metric_buffer import MetricBuffer, MetricReduce

# Declaring metrics here also fixes the cross-rank layout the reduction packs into.
SCHEMA = {
    "loss": MetricReduce.MEAN,
    "loss_visual": MetricReduce.MEAN,
    "loss_audio": MetricReduce.MEAN,
    "policy_loss": MetricReduce.MEAN,
    "kl_loss": MetricReduce.MEAN,
    "loss_abs_mean": MetricReduce.MEAN,
    "adv_abs_mean": MetricReduce.MEAN,
    "ratio_abs_minus_1": MetricReduce.MEAN,
    "approx_kl": MetricReduce.MEAN,
    "clipfrac": MetricReduce.MEAN,
    "log_prob_new_idx_0": MetricReduce.MEAN,
    "log_prob_old_idx_0": MetricReduce.MEAN,
    "log_prob_mean_abs_diff": MetricReduce.MEAN,
    "model_output_mean_abs_diff": MetricReduce.MEAN,
    "model_output_max_abs_diff": MetricReduce.MAX,
    "model_output_rel_max": MetricReduce.MAX,
    "prev_mean_diff_over_noise_std": MetricReduce.MEAN,
    "score_center_expected_clipped_ratio": MetricReduce.MEAN,
    "score_center_density_abs_diff": MetricReduce.MEAN,
    "grad_norm": MetricReduce.REPLICATED,
    "nft_loss": MetricReduce.MEAN,
    "nft_loss_per_pair": MetricReduce.MEAN,
    "nft_r_mean": MetricReduce.MEAN,
    "nft_pos_loss": MetricReduce.MEAN,
    "nft_neg_loss": MetricReduce.MEAN,
    "nft_adv_mean": MetricReduce.MEAN,
    "nft_t_mean": MetricReduce.MEAN,
    "nft_num_timesteps": MetricReduce.MEAN,
    "art_guided_frac": MetricReduce.MEAN,
    "art_masked_frac": MetricReduce.MEAN,
    "art_step_kl": MetricReduce.MEAN,
    "dmd2_grad_abs_mean": MetricReduce.MEAN,
    "dmd2_score_gap_abs_mean": MetricReduce.MEAN,
    "dmd2_teacher_dist_abs_mean": MetricReduce.MEAN,
    "dmd2_grad_kept_norm_ratio": MetricReduce.MEAN,
    "dmd2_x0_mean": MetricReduce.MEAN,
    "dmd2_x0_std": MetricReduce.MEAN,
    "x0_mean_abs_diff": MetricReduce.MEAN,
    "x0_max_abs_diff": MetricReduce.MAX,
    "x0_rel_max": MetricReduce.MAX,
    "peak_memory_allocated_gb": MetricReduce.MAX,
    "device_memory_used_gb": MetricReduce.MAX,
}

# Also logged per rollout denoising step, under step_metric_key; a step no pair trained on is not logged.
STEP_SCHEMA = {
    "dmd2_grad_abs_mean": MetricReduce.MEAN,
    "dmd2_score_gap_abs_mean": MetricReduce.MEAN,
    "dmd2_teacher_dist_abs_mean": MetricReduce.MEAN,
    "dmd2_grad_kept_norm_ratio": MetricReduce.MEAN,
    "x0_mean_abs_diff": MetricReduce.MEAN,
}


# Also logged per latent stream, as <key>_<stream>, by a run over several streams.
STREAM_SCHEMA = {
    "loss": MetricReduce.MEAN,
    "kl_loss": MetricReduce.MEAN,
    "log_prob_mean_abs_diff": MetricReduce.MEAN,
    "model_output_mean_abs_diff": MetricReduce.MEAN,
    "x0_mean_abs_diff": MetricReduce.MEAN,
    "dmd2_grad_abs_mean": MetricReduce.MEAN,
    "dmd2_score_gap_abs_mean": MetricReduce.MEAN,
    "dmd2_teacher_dist_abs_mean": MetricReduce.MEAN,
    "dmd2_grad_kept_norm_ratio": MetricReduce.MEAN,
    "dmd2_x0_mean": MetricReduce.MEAN,
    "dmd2_x0_std": MetricReduce.MEAN,
}


def step_metric_key(key: str, step_index: int) -> str:
    return f"{key}_step{step_index}"


def sigma_bucket_key(stream_name: str, bucket: int, num_buckets: int) -> str:
    # Keep integer edges as floats (0.0, 1.0) so key names stay stable across bucket counts.
    def edge(value: float) -> str:
        text = f"{value:g}"
        return text if "." in text else f"{value:.1f}"

    return f"loss_{stream_name}_sigma_{edge(bucket / num_buckets)}_{edge((bucket + 1) / num_buckets)}"


# Each loss measures its replay in its own terms: Flow-GRPO the log-prob, DMD2 the x0.
SHAPE_DRIFT_KEYS = ("log_prob_mean_abs_diff", "x0_mean_abs_diff")


def resolution_metric_key(prefix: str, resolution: tuple[int, int]) -> str:
    height, width = resolution
    return f"{prefix}_res_{height}x{width}"


def num_frames_metric_key(prefix: str, num_frames: int) -> str:
    return f"{prefix}_frames_{num_frames}"


def shape_metric_keys(
    prefix: str, pair: dict, *, resolutions: Collection[tuple[int, int]], num_frames: Collection[int]
) -> list[str]:
    """The per-bucket keys a train pair feeds: its resolution's and its frame count's, each one a run declared."""
    keys = []
    if pair.get("resolution") in resolutions:
        keys.append(resolution_metric_key(prefix, pair["resolution"]))
    if pair.get("num_frames") in num_frames:
        keys.append(num_frames_metric_key(prefix, pair["num_frames"]))
    return keys


_BASE_SCHEMA = {
    "loss": MetricReduce.MEAN,
    "grad_norm": MetricReduce.REPLICATED,
    "peak_memory_allocated_gb": MetricReduce.MAX,
    "device_memory_used_gb": MetricReduce.MAX,
}


def _resolve_metric_schema(
    *,
    algo_plugin=None,
    args=None,
    role: str = "actor",
    stream_groups: Collection = (),
    components: Collection[str] = (),
    sigma_buckets: int = 0,
    num_rollout_steps: int = 0,
    streams: Collection[str] = (),
    resolutions: Collection[tuple[int, int]] = (),
    num_frames: Collection[int] = (),
) -> dict[str, MetricReduce]:
    groups = tuple(stream_groups or ())
    resolved_streams = tuple(
        dict.fromkeys(
            s
            for s in (
                *streams,
                getattr(args, "primary_stream", None) if args is not None else None,
                *(getattr(args, "forward_extra_streams", None) or () if args is not None else ()),
                *(getattr(args, "fsdp_supervised_streams", None) or () if args is not None else ()),
                *(s for g in groups for s in g.streams),
            )
            if s
        )
    )
    if algo_plugin is None:
        schema = dict(SCHEMA)
        step_schema = STEP_SCHEMA
        stream_schema = STREAM_SCHEMA
    else:
        if algo_plugin.metric_schema is None:
            schema = dict(SCHEMA)
        else:
            schema = dict(_BASE_SCHEMA)
            schema.update(algo_plugin.metric_schema)
        step_schema = algo_plugin.step_metric_schema
        stream_schema = algo_plugin.stream_metric_schema

    for key, reduce in step_schema.items():
        for step_index in range(num_rollout_steps):
            schema[step_metric_key(key, step_index)] = reduce

    if sigma_buckets > 0:
        bucket_streams = resolved_streams if resolved_streams else ("visual", "audio")
        for stream_name in bucket_streams:
            for bucket in range(sigma_buckets):
                schema[sigma_bucket_key(stream_name, bucket, sigma_buckets)] = MetricReduce.MEAN

    if len(components) > 1:
        for diff_key in ("log_prob_mean_abs_diff", "model_output_mean_abs_diff"):
            if diff_key in schema:
                for component in components:
                    schema[f"{diff_key}_{component}"] = MetricReduce.MEAN

    group_names = tuple(g.name for g in groups)
    suffixes = tuple(dict.fromkeys((*resolved_streams, *group_names)))
    if len(resolved_streams) > 1 or len(group_names) > 1:
        for suffix in suffixes:
            for key, reduce in stream_schema.items():
                schema[f"{key}_{suffix}"] = reduce

    active_drift_keys = tuple(k for k in SHAPE_DRIFT_KEYS if k in schema)
    for resolution in resolutions:
        for prefix in active_drift_keys:
            schema[resolution_metric_key(prefix, resolution)] = MetricReduce.MEAN
    for frames in num_frames:
        for prefix in active_drift_keys:
            schema[num_frames_metric_key(prefix, frames)] = MetricReduce.MEAN
    return schema


def new_metric_buffer(
    group,
    device: torch.device,
    components: Collection[str],
    sigma_buckets: int = 0,
    num_rollout_steps: int = 0,
    streams: Collection[str] = (),
    resolutions: Collection[tuple[int, int]] = (),
    num_frames: Collection[int] = (),
    *,
    algo_plugin=None,
    args=None,
    role: str = "actor",
    stream_groups: Collection = (),
) -> MetricBuffer:
    """Buffer for one optimizer step, reducing over the DP group.

    Expands the active ``AlgorithmPlugin``'s declared metric, step, stream, sigma-bucket, and shape-drift
    schemas; falls back to the built-in union schema when ``algo_plugin`` is None.
    """
    schema = _resolve_metric_schema(
        algo_plugin=algo_plugin,
        args=args,
        role=role,
        stream_groups=stream_groups,
        components=components,
        sigma_buckets=sigma_buckets,
        num_rollout_steps=num_rollout_steps,
        streams=streams,
        resolutions=resolutions,
        num_frames=num_frames,
    )
    return MetricBuffer(group=group, device=device, schema=schema)


def record_prev_mean_diff_over_noise_std(
    metrics: MetricBuffer,
    rollout_prev_mean: torch.Tensor,
    prev_mean: torch.Tensor,
    noise_std: torch.Tensor,
) -> None:
    """Record the trainer-vs-rollout SDE transition-mean gap per pair, RMS in units of the step's noise std."""
    bsz = prev_mean.shape[0]
    with torch.no_grad():
        # flattened per pair like model_output, so logging never depends on the debug layout
        noise_std = noise_std.reshape(bsz, -1)
        mean_diff = rollout_prev_mean.reshape(bsz, -1) - prev_mean.reshape(bsz, -1)
        diff_over_std = torch.where(noise_std > 0, mean_diff / noise_std, 0.0)
        metrics.emit_mean(
            "prev_mean_diff_over_noise_std", total=diff_over_std.pow(2).mean(dim=1).sqrt().sum(), count=bsz
        )


def record_rollout_train_abs_diff(
    metrics: MetricBuffer,
    prefix: str,
    train: torch.Tensor,
    rollout: torch.Tensor,
    component: str | None = None,
    stream: str | None = None,
) -> None:
    """Record the train-vs-rollout deviation, also split by `component` and by `stream` when given."""
    bsz = train.shape[0]
    reference = rollout.reshape(bsz, -1).float()
    diff = (train.reshape(bsz, -1).float() - reference).abs()
    total, worst, count = diff.sum(), diff.max(), diff.numel()
    metrics.emit_max(f"{prefix}_max_abs_diff", worst)
    metrics.emit_mean(f"{prefix}_mean_abs_diff", total=total, count=count)
    metrics.emit_max(f"{prefix}_rel_max", worst / (reference.abs().max() + 1e-30))
    for suffix in (component, stream):
        if suffix is not None:
            metrics.emit_mean(f"{prefix}_mean_abs_diff_{suffix}", total=total, count=count)
