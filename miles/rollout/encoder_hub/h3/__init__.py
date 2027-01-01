"""MiniMax H3 offline SFT encode: ``common`` holds what every task shares, one module per --diffusion-task.

Each task module ends with the encoder hub interface sft_rollout calls: ``validate_args``, ``load_encoder``,
``EncoderOutputs``, ``compute_encoder_outputs`` and ``assemble_train_pair``; everything above it is private to the
module.
"""
