# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Run: python tests/test_fsm_compiler_check.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fsm_compiler_check import Checker, compiler_row, compiles_full, fsm, late_point   # noqa: E402


def S(s):
    return s.split()


def test_agrees_with_compiler_on_walks():
    rng = np.random.default_rng(0)
    seen = 0
    for _ in range(150):
        p = []
        for _ in range(rng.integers(1, 30)):
            r = compiler_row(p)
            assert fsm.allowed(p) == r, ' '.join(p)
            seen += 1
            c = [i for i, ok in enumerate(r) if ok and fsm.TOKENS[i] != 'EOS']
            if not c:
                break
            p.append(fsm.TOKENS[rng.choice(c)])
    assert seen > 500


def test_known_cases():
    cases = ['x = 1', 'def f ( x , * y ) : return x', 'while x : break', 'x [ * y ] = 1', 'f ( * x == y )',
             'def f [ x ] ( ) : 0', '( ( f ) [ 0 ] ) : x', '( f ) [ 0 ] : x', 'return 1', 'break', 'def f ( x , x ) : 0',
             'f ( x = 1 , x = 1 )', '* x = 1', '* x , * y = 1', 'x : y', 'x not']
    for c in cases:
        st = fsm.state_of(S(c))
        assert (st is not None and fsm.step(st, 'EOS')) == compiles_full(c), c


def test_late_point():
    assert late_point(S('x = 1 ; return x EOS')) == 4          # return outside a function: certain at 'return'
    assert late_point(S('def f ( x , x ) : 0 EOS')) == 5       # repeated parameter: certain at the second x
    assert late_point(S('x = 1 ; break EOS')) == 4
    assert late_point(S('* x EOS')) == 2                       # lone starred expression: certain only at the end
    assert late_point(S('x = 1 EOS')) is None


def test_checker_confirms_bans_and_locates():
    ck = Checker()
    p = S('x =')
    a = ck.allowed(p)
    for t, ok in zip(fsm.TOKENS, a):
        if not ok:
            assert ck.confirm_ban(p, t), t
    assert ck.stats['ban_wrong'] == 0
    assert ck.locate(S('x = = 1 EOS')) == 2                    # the second '=' may not come
    assert ck.locate_ctx(S('x = 1 ; return x EOS')) == 4       # context error placed at 'return'
    assert ck.locate_ctx(S('* x EOS')) == 2                    # only at EOS


def test_patch_on_disagreement():
    ck = Checker()
    p = S('x =')
    st = fsm.state_of(p)
    wrong = list(fsm.row(st))
    wrong[fsm.TOKENS.index('1')] = False                       # pretend the machine banned '1'
    ck.patch[st] = tuple(wrong)
    assert not ck.allowed(p)[fsm.TOKENS.index('1')]
    assert not ck.confirm_ban(p, '1')                          # the compiler refuses the ban ...
    assert ck.allowed(p)[fsm.TOKENS.index('1')]                # ... and the row is corrected
    assert ck.stats['ban_wrong'] == 1 and ck.disagreements[0]['kind'] == 'ban'


if __name__ == '__main__':
    fs = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for f in fs:
        f()
        print('ok', f.__name__)
    print(f'{len(fs)}/{len(fs)} passed')
