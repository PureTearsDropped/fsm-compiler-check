# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Check the assumption of Checker.locate: once a prefix cannot be continued, adding tokens never
makes it continuable again. Sequences: random tokens (length 2..40). Also compares the binary
search with a linear search from the start.
Usage: python tools/monotone.py <seed> <n>"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fsm_compiler_check import Checker, compiles_prefix, fsm   # noqa: E402

seed, n = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
T = fsm.TOKENS[2:]
ck = Checker()
back, diff = [], 0
for _ in range(n):
    s = [T[i] for i in rng.integers(0, len(T), rng.integers(2, 41))]
    v = [compiles_prefix(' '.join(s[:k])) for k in range(len(s) + 1)]
    if any((not v[k]) and v[k2] for k in range(len(v)) for k2 in range(k + 1, len(v))):
        back.append(' '.join(s))
        continue
    lin = next((k for k in range(len(v)) if not v[k]), None)
    if lin is not None and ck.locate(s + ['EOS']) != lin - 1:
        diff += 1
print(json.dumps(dict(python=sys.version.split()[0], seed=seed, seqs=n, nonmonotone=len(back), binary_vs_linear_diff=diff, examples=back[:10])))
