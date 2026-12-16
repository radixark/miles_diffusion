"""Frozen-encoder logic per model family and --diffusion-task, decoupled from the training-side TrainPipelineConfig.

Each family module provides:
- ``load_encoder(args, device)``: load the frozen encode components (tokenizer/text
  encoder/VAE) from the ``--sft-encoder-checkpoint`` HF name or path;
- ``EncoderOutputs``: the named values one sample's train pair is built from, everything that needs the encoder
  weights, the decoded media or a random draw;
- ``compute_encoder_outputs(encoder, sample, media_clip, generator, args)``: encode one SFT ``Sample`` (``prompt``,
  ``conditions``, ``target``, all media already local) and its target clip
  ``{"video": [C, T, H, W] uint8, "fps", "frame_times_seconds", "audio_sample_rate"}`` into ``EncoderOutputs``.
  Inputs the family cannot train on (e.g. conditions) are rejected, never dropped;
- ``assemble_train_pair(sample, encoder_outputs)``: lay ``EncoderOutputs`` out as the cached train sample (clean
  latents keyed by stream name, e.g. ``{"visual": ...}``, + cond kwargs), needing none of those three;
- ``validate_args(args)``: family-specific encode constraints.

A family that ``--sft-encoder-backend sglang`` can serve also provides:
- ``sglang_encoder_pools()``: each encoder pool's sglang stage by role;
- ``sglang_stage_specs()``: the stage contracts of the family's sglang pipeline, which hold those stages. Argument
  validation reads both into ``args.sft_encoder_pool_stages``, the one place that imports sglang's pipeline for them;
- ``sglang_encoder_server_args(args)``: the server args every process of the deployment starts with, from ``args``
  alone;
- ``sglang_encoder_requests(sample, media_clip, args)``: one ``EncodingClient`` request per pool for a sample, from
  its probed clip (``sft_rollout.probe_media_clip``): the pools read the media themselves, so its path must be one
  their nodes can open;
- ``encoder_outputs_from_sglang(sample, media_clip, replies_by_role)``: the pools' replies as ``EncoderOutputs``.
"""


def get_encoder(family: str | None, task: str | None):
    if family == "wan2_2":
        from miles.rollout.encoder_hub import wan2_2

        return wan2_2
    if family == "h3" and task == "ref2va":
        from miles.rollout.encoder_hub.h3 import ref2va

        return ref2va
    if family == "h3":
        from miles.rollout.encoder_hub.h3 import t2va

        return t2va
    raise ValueError(f"no encoder_hub entry for model family {family!r}")
