# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Compare the state machine with the compiler on every prefix of random walks.
A walk follows tokens the compiler allows (length 1..40), so prefixes stay inside the language.
Usage: python tools/compare.py <seed> <walks>     (prints one JSON line and up to 25 mismatches)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fsm_compiler_check import fsm, compiler_row   # noqa: E402

seed, walks = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
rows, prefixes = {}, set()


def crow(p):
    if p not in rows:
        rows[p] = compiler_row(list(p))
    return rows[p]


for _ in range(walks):
    p = ()
    for _ in range(rng.integers(1, 41)):
        prefixes.add(p)
        c = [i for i, ok in enumerate(crow(p)) if ok and fsm.TOKENS[i] != 'EOS']
        if not c:
            break
        p = p + (fsm.TOKENS[rng.choice(c)],)
    prefixes.add(p)
bad = []
for p in sorted(prefixes, key=len):
    a, b = crow(p), fsm.allowed(list(p))
    if a != b:
        bad.append(dict(prefix=' '.join(p), compiler_only=[t for t, x, y in zip(fsm.TOKENS, a, b) if x and not y],
                        fsm_only=[t for t, x, y in zip(fsm.TOKENS, a, b) if y and not x]))
print(json.dumps(dict(python=sys.version.split()[0], seed=seed, prefixes=len(prefixes), mismatch=len(bad))))
for d in bad[:25]:
    print(json.dumps(d))
