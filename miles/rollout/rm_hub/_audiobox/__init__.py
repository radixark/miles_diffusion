"""Vendored ``audiobox_aesthetics`` model code (Meta, facebookresearch/audiobox-aesthetics).

Faithful copy of ``src/audiobox_aesthetics/model/{aes,utils,wavlm}.py`` so the AudioBox
reward scores bit-exact with the official package without an ``audiobox_aesthetics`` pip
install. The WavLM encoder is Microsoft's (MIT); the ``AesMultiOutput`` wrapper and MLP
heads are Meta's (CC-BY 4.0). See the per-file headers and the LICENSE and NOTICE files.
"""

from .aes import AXES_NAME, AesMultiOutput, Normalize
from .wavlm import WavLM, WavLMConfig

__all__ = ["AXES_NAME", "AesMultiOutput", "Normalize", "WavLM", "WavLMConfig"]
