"""Disable LTX A2V/V2A cross-attention in sglang rollout (video-only parity).

The ltx family trains the video-only ltx_core forward; the sglang LTX rollout
otherwise runs audio-video cross-attention. This injects the disable flags into
the DiT forward so the rollout video branch matches train. The ltx_av family
trains the joint forward and runs without this patch.
"""

from __future__ import annotations

_APPLIED = False


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return

    from sglang.multimodal_gen.runtime.models.dits import ltx_2 as ltx2_mod

    model_cls = ltx2_mod.LTX2VideoTransformer3DModel
    orig_forward = model_cls.forward

    def forward(self, *args, **kwargs):
        kwargs["disable_a2v_cross_attn"] = True
        kwargs["disable_v2a_cross_attn"] = True
        return orig_forward(self, *args, **kwargs)

    model_cls.forward = forward
    _APPLIED = True
