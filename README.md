# fsm-compiler-check

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24968288.svg)](https://doi.org/10.5281/zenodo.24968288)

⚠️ 生成AI使用・要検証 / AI-assisted; verify.

A checker for generating code token by token: **a state machine in the middle, the compiler at
the end.** The language is a small piece of Python — one line, 26 tokens:

```
<s> EOS ( ) [ ] x y f z 0 1 + * == = , : ; if else while break def return not
```

For each prefix `w`, the checker answers the two questions the real compiler (`codeop`) answers:

```
allowed(t | w) = compile_command(w t + ' \') is not a SyntaxError   # w t can still become a program
EOS(w)         = w compiles as a finished program
```

The state machine gives the same answers by table look-up. On every prefix of 24,000 random
walks through the language (256,197 prefixes, CPython 3.14.4) the two disagree **0** times.
A look-up takes 0.015 ms against 0.32 ms for asking the compiler about all 26 tokens.

## Why both

When the answers are used to train a model, the two kinds of mistake cost different amounts:

| mistake | what it does to training |
| --- | --- |
| wrong ban (a token that may come is refused) | teaches the model to close a path that exists — costly |
| wrong pass (a token that may not come is allowed) | leaves the question open — cheap |

So:

- **may come**: the state machine, used as it is (`Checker.allowed`);
- **may end here (EOS)**: always the compiler;
- **may not come**: the state machine proposes, the compiler confirms
  (`Checker.confirm_ban`); only confirmed bans are used as refutations;
- **a finished program that fails**: the compiler says so, and `locate` finds where;
- **disagreement**: the state machine's row for that state is patched with the compiler's answer
  and recorded in `Checker.disagreements`.

## The state machine (`fsm`)

The state is a tuple of frames — one per open bracket or construct (a line, `def` parameters,
type parameters, a sequence of expressions in a statement / call / subscript / list ...). It is
the path from the root of the partial parse tree to the current position. Counters are capped,
and brackets are bounded by the length, so the set of states is finite.

```python
from fsm_compiler_check import fsm
s = fsm.state_of('def f ( x'.split())
fsm.row(s)                     # allowed set: a tuple of bools in the order of fsm.TOKENS
fsm.step(s, ')')               # next state (None if the token may not come)
fsm.step(s, 'EOS')             # True/False
```

Properties of the real compiler that the machine reproduces:

- `x not` is allowed (`not in` could follow), but `in` is not a token, so it is a dead end here.
- Some errors are only visible when the program is finished: `return` outside a function,
  `break` outside a loop, repeated parameter / type-parameter / keyword-argument names, a lone
  starred expression, two starred assignment targets. The machine carries them as a **late**
  mark: tokens are allowed, EOS is refused. `fsm.late_point(seq)` gives the token at which such
  an error became certain.
- Type parameters `def f[T](...)` (3.12+), `x[*y]`, `f(*x == y)`, and `(f)[0]: x` refused while
  `((f)[0]): x` is allowed.

These follow CPython 3.14; other versions may differ (run `tools/compare.py`).

## The checker (`Checker`)

```python
from fsm_compiler_check import Checker
ck = Checker()
ck.allowed('x ='.split())                       # state machine (EOS: compiler)
ck.confirm_ban('x ='.split(), '=')              # True: the compiler agrees '=' may not come
ck.locate('x = = 1 EOS'.split())                # 2: the first token that may not come
ck.locate_ctx('x = 1 ; return x EOS'.split())   # 4: 'return' (context error), not EOS
ck.stats, ck.disagreements
```

`locate` is a binary search with the compiler. It needs monotonicity: a prefix that cannot be
continued stays so when tokens are added. On 12,000 random token sequences there was no
exception, and the binary search agreed with a linear search every time (`tools/monotone.py`).

`locate_ctx` handles programs that fail only when finished: it takes the state machine's
`late_point` if the compiler's error offset lies at or before it, and EOS otherwise.

## Checks

```
python tests/test_fsm_compiler_check.py        # 5 tests
python tools/compare.py <seed> <walks>         # state machine vs compiler on random walks
python tools/monotone.py <seed> <n>            # the assumption of locate
```

| check | result (CPython 3.14.4) |
| --- | --- |
| `compare.py` seeds 1–8 × 3,000 walks | 256,197 prefixes, 0 mismatches |
| `monotone.py` seeds 1–4 × 3,000 | 0 non-monotone, binary = linear search |

numpy is used only by the tools and tests.

## Related

Constraining generation by a grammar is well established for full languages: Outlines, SynCode,
and llama.cpp GBNF grammars mask tokens a parser cannot accept. This repository is a small,
fully checked example of a different split of the job — the machine answers fast, the compiler
has the last word on everything that will be used as a refutation.

## Citation

See [CITATION.cff](CITATION.cff). DOI for 1.0.0: [10.5281/zenodo.24968288](https://doi.org/10.5281/zenodo.24968288).

## License

0BSD.
