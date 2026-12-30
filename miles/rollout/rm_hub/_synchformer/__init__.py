"""Vendored Synchformer model code (hkchengrex/av-benchmark, ``av_bench/synchformer``).

Faithful copy so the DeSync reward scores like av-benchmark without an ``av_bench`` pip install, which
would pull its CLAP / PaSST / ImageBind git dependencies. Only the package-relative imports and one
transformers 5 fix in ``hf_src/modeling_ast.py`` differ. See the LICENSE and NOTICE files.
"""

from .synchformer import Synchformer, make_class_grid

__all__ = ["Synchformer", "make_class_grid"]
