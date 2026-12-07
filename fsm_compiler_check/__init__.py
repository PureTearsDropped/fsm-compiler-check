# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""fsm-compiler-check: a state machine in the middle, the compiler at the end."""
from . import fsm
from .fsm import TOKENS, step, state_of, row, allowed, late_point
from .checker import Checker, compiler_ok, compiler_row, compiles_prefix, compiles_full

__version__ = '1.0.0'
