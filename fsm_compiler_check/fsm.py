# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""A state machine that answers, for a one-line Python program over 26 tokens, the same
questions the real compiler (``codeop``) answers:

    allowed(t | w) = compile_command(w t + ' \\') is not a SyntaxError
                     (w t can still be continued into a program, judged by the parser)
    EOS(w)         = w compiles as a finished program

The state is a tuple of frames, one per open bracket or construct (a path from the root of the
partial parse tree to the current position). ``step(state, tok)`` returns the next state, or
``None`` when ``tok`` may not come; the allowed set of a state is one row of a table.

Properties of the real compiler that the machine reproduces (checked against CPython 3.14):
  * ``x not`` is allowed: ``not in`` could follow, but ``in`` is not among the 26 tokens, so the
    state is a dead end inside this vocabulary.
  * Errors that the parser cannot see before the program is finished (``return`` outside a
    function, ``break`` outside a loop, repeated parameter / type-parameter / keyword names,
    a lone starred expression, two starred targets, an annotation-only statement whose subscript
    holds a starred item) are carried as a ``late`` mark: the token is allowed, EOS is refused.
  * ``def f[T](...)`` type parameters (3.12+), ``x[*y]`` and ``f(*x == y)`` (starred at the
    expression level in calls and subscripts), ``(f)[0]: x`` refused but ``((f)[0]): x`` allowed.
"""
from typing import NamedTuple

TOKENS = ('<s>', 'EOS', '(', ')', '[', ']', 'x', 'y', 'f', 'z', '0', '1', '+', '*', '==', '=', ',', ':', ';',
          'if', 'else', 'while', 'break', 'def', 'return', 'not')
NAMES = {'x', 'y', 'f', 'z'}
NUMS = {'0', '1'}
TGT = ('name', 'sub', 'psingle', 'tup', 'tupbad')        # item shapes that can be assignment targets


class Line(NamedTuple):            # bottom frame: the line
    ph: str = 'stmt'               # stmt: start of a statement / end: after break / dname, dtp, dlp, dcolon: inside def
    first: bool = True             # at the start of the line (compound statements allowed)
    needbody: bool = False         # after ':' with no statement yet
    loop: bool = False
    func: bool = False
    late: bool = False             # an error that only shows when the program is finished


class Params(NamedTuple):          # def parameters
    ph: str = 'start'              # start / name / star (after '*') / sname (after '*name')
    n: int = 0
    comma: bool = False
    star: bool = False             # '*' seen: keyword-only from here
    bare: bool = False             # bare '*' still needs a named parameter
    dflt: bool = False             # a default was seen before '*'
    needdef: bool = False          # the current parameter needs a default
    ann: bool = False              # the current parameter is annotated
    names: tuple = ()


class TParams(NamedTuple):         # def f[...] type parameters (3.12+)
    ph: str = 'start'              # start / name / star / sname / bound / done
    n: int = 0
    comma: bool = False
    dflt: bool = False             # a default was seen (a later one without default fails late)
    has: bool = False              # the current type parameter has a default
    names: tuple = ()


class Seq(NamedTuple):             # a sequence of expressions (statement, return, annotation, brackets, call, subscript, defaults ...)
    ctx: str
    ph: str = 'o'                  # o: expecting an operand / a: after an operand
    istart: bool = True            # at the start of an item
    notok: bool = True             # 'not' may come
    star: bool = False             # the current item is starred
    lvl: str = 'e'                 # e: expression level / b: starred at bitwise-or level (no comparison, not, if)
    taint: bool = False            # an operator applied (not a target any more)
    attr: str = ''                 # shape of the current item
    cond: int = 0                  # 0: no conditional / 1: after 'if' before 'else' / 2: after 'else'
    nitems: int = 0                # completed items (capped at 1)
    comma: bool = False
    alltgt: bool = True
    tbad: bool = False
    nstar: int = 0                 # starred items (capped at 2)
    nseg: int = 0                  # statement: an '=' was seen
    kw: bool = False               # call: a keyword argument was seen
    ik: str = 'p'                  # call: p positional / n name waiting for '=' / k keyword value
    kwn: tuple = ()
    ncol: int = 0                  # subscript: ':' in the current slice
    pstar: bool = False            # parameter annotation of '*args' (allows '*') / annotation statement that fails late without a value
    sstar: bool = False            # the last subscript of the current item holds a starred item
    pp: bool = False               # the item started with a parenthesised single target and got a postfix (cannot be annotated)
    nm: str = ''                   # name of the current item (for repeated keywords)


DEAD = ('DEAD',)
STAR_CTX = {'stmt', 'ret', 'annrhs', 'paren', 'list', 'call', 'sub', 'tsdef'}
START = (Line(),)


def _fresh(ctx, pstar=False):
    return Seq(ctx, pstar=pstar)


def _item_ok(f):
    """Can the current item be an assignment target, and would it fail late as one?"""
    ok = (not f.taint) and f.attr in TGT
    return ok, ok and f.attr == 'tupbad'


def _finish(f):
    ok, bad = _item_ok(f)
    return f._replace(nitems=1, alltgt=f.alltgt and ok, tbad=f.tbad or bad, nstar=min(f.nstar + f.star, 2),
                      ph='o', istart=True, notok=True, star=False, lvl='e', taint=False, attr='', cond=0, ik='p',
                      ncol=0, sstar=False, pp=False, nm='')


def _star_lvl(ctx):
    return 'e' if ctx in ('call', 'sub') else 'b'


def _set_late(stack):
    i = max(i for i, fr in enumerate(stack) if isinstance(fr, Line))
    return stack[:i] + (stack[i]._replace(late=True),) + stack[i + 1:]


def _mark_late(stack, top):
    return _set_late(stack) + (top,)


def _operand(f, tok, stack):
    """Read ``tok`` where an operand is expected."""
    if f.ctx == 'call' and f.istart and f.kw:                 # after a keyword argument: a name (then '=') or '*'
        if tok in NAMES:                                      # the name can only be followed by '=': a repeat is decided here
            st = _set_late(stack[:-1]) if tok in f.kwn else stack[:-1]
            return st + (f._replace(ph='a', istart=False, attr='name', ik='n', nm=tok),)
        if tok == '*':
            return stack[:-1] + (f._replace(istart=False, star=True, notok=True, lvl='e'),)
        return None
    if f.ctx == 'call' and f.ik == 'k' and tok == '*':
        return None
    if tok in NAMES:
        return stack[:-1] + (f._replace(ph='a', istart=False, attr='name', nm=tok),)
    if tok in NUMS:
        return stack[:-1] + (f._replace(ph='a', istart=False, attr='other'),)
    if tok == '(':
        return stack[:-1] + (f._replace(istart=False), _fresh('paren'))
    if tok == '[':
        return stack[:-1] + (f._replace(istart=False), _fresh('list'))
    if tok == 'not' and f.notok and f.lvl == 'e':
        return stack[:-1] + (f._replace(istart=False, taint=True),)
    if tok == '+':
        return stack[:-1] + (f._replace(istart=False, taint=True, notok=False),)
    if tok == '*' and f.istart and f.ncol == 0 and (f.ctx in STAR_CTX or (f.ctx == 'pann' and f.pstar)):
        lv = _star_lvl(f.ctx) if f.ctx != 'pann' else 'b'
        return stack[:-1] + (f._replace(istart=False, star=True, notok=(lv == 'e'), lvl=lv),)
    return None


def _close_attr(f):
    """Shape of a closed ( ... ); None if it may not close."""
    if f.ph == 'a':
        if f.nitems == 0 and not f.comma:                     # one item, no comma: plain parentheses
            if f.star:
                return None
            if f.taint:
                return 'other'
            if f.attr in ('name', 'sub', 'psingle'):
                return 'psingle'
            return f.attr if f.attr in ('tup', 'tupbad') else 'other'
        g = _finish(f)
    else:
        g = f
    return ('tupbad' if (g.tbad or g.nstar > 1) else 'tup') if g.alltgt else 'other'


def _seg_late(f):
    """At '=', ';' or EOS: a lone starred item fails late."""
    return f.ph == 'a' and f.nitems == 0 and not f.comma and f.star


def _pop_to(stack, attr, sstar=False):
    p = stack[-2]
    return stack[:-2] + (p._replace(ph='a', attr=attr, sstar=sstar),)


def _end_stmt(stack, late):
    ln = stack[-2]
    return stack[:-2] + (ln._replace(ph='stmt', first=False, needbody=False, late=ln.late or late),)


def step(stack, tok):
    """Read ``tok`` in state ``stack``. Returns the next state, or None if ``tok`` may not come.
    For ``tok == 'EOS'`` returns True/False (whether the program compiles here)."""
    if stack is None or stack == DEAD or stack[-1] == DEAD:
        return False if tok == 'EOS' else None
    top = stack[-1]
    if isinstance(top, Line):
        return _line(stack, top, tok)
    if isinstance(top, Params):
        return _params(stack, top, tok)
    if isinstance(top, TParams):
        return _tparams(stack, top, tok)
    return _seq(stack, top, tok)


def _line(stack, ln, tok):
    if ln.ph == 'stmt':
        if tok == 'EOS':
            return not ln.needbody and not ln.late
        if ln.first and tok in ('if', 'while'):
            return stack[:-1] + (ln._replace(first=False, needbody=True, loop=(tok == 'while'), ph='hdr'), _fresh('head'))
        if ln.first and tok == 'def':
            return stack[:-1] + (ln._replace(first=False, ph='dname'),)
        if tok == 'break':
            return stack[:-1] + (ln._replace(ph='end', first=False, needbody=False, late=ln.late or not ln.loop),)
        if tok == 'return':
            return stack[:-1] + (ln._replace(first=False, late=ln.late or not ln.func), _fresh('ret'))
        s = _fresh('stmt')
        return _operand(s, tok, stack[:-1] + (ln._replace(first=False), s))
    if ln.ph == 'end':
        if tok == 'EOS':
            return not ln.late
        return stack[:-1] + (ln._replace(ph='stmt'),) if tok == ';' else None
    if tok == 'EOS':
        return False
    if ln.ph == 'dname':
        return stack[:-1] + (ln._replace(ph='dtp'),) if tok in NAMES else None
    if ln.ph == 'dtp':
        if tok == '[':
            return stack + (TParams(),)
        return stack + (Params(),) if tok == '(' else None
    if ln.ph == 'dlp':
        return stack + (Params(),) if tok == '(' else None
    if ln.ph == 'dcolon':
        return stack[:-1] + (ln._replace(ph='stmt', needbody=True, func=True, loop=False),) if tok == ':' else None
    return None


def _params(stack, p, tok):
    if tok == 'EOS':
        return False
    ln = stack[-2]

    def close():
        return stack[:-2] + (stack[-2]._replace(ph='dcolon'),)
    if p.ph == 'start':
        if tok in NAMES:
            if tok in p.names:
                stack = stack[:-2] + (ln._replace(late=True), p)
            return stack[:-1] + (p._replace(ph='name', needdef=p.dflt and not p.star, ann=False,
                                            names=tuple(sorted(set(p.names) | {tok}))),)
        if tok == '*' and not p.star:
            return stack[:-1] + (p._replace(ph='star'),)
        if tok == ')' and (p.n == 0 or p.comma) and not p.bare:
            return close()
        return None
    if p.ph == 'name':
        if tok == ':' and not p.ann:
            return stack[:-1] + (p, _fresh('pann'))
        if tok == '=':
            return stack[:-1] + (p, _fresh('pdef'))
        if tok == ',' and not p.needdef:
            return stack[:-1] + (p._replace(ph='start', n=1, comma=True, bare=False),)
        if tok == ')' and not p.needdef:
            return close()
        return None
    if p.ph == 'star':
        if tok in NAMES:
            if tok in p.names:
                stack = stack[:-2] + (ln._replace(late=True), p)
            return stack[:-1] + (p._replace(ph='sname', ann=False, names=tuple(sorted(set(p.names) | {tok}))),)
        if tok == ',':
            return stack[:-1] + (p._replace(ph='start', star=True, bare=True, comma=True),)
        return None
    if p.ph == 'sname':
        if tok == ':' and not p.ann:
            return stack[:-1] + (p, _fresh('pann', pstar=True))
        if tok == ',':
            return stack[:-1] + (p._replace(ph='start', star=True, n=1, comma=True),)
        if tok == ')':
            return close()
        return None
    return None


def _tparams(stack, p, tok):
    if tok == 'EOS':
        return False

    def endparam(p):                                          # a type parameter without default after one with default fails late
        if p.dflt and not p.has:
            return _set_late(stack[:-1]), p._replace(n=1)
        return stack[:-1], p._replace(n=1, dflt=p.dflt or p.has)
    if p.ph == 'start':
        if tok in NAMES:
            st = _set_late(stack[:-1]) if tok in p.names else stack[:-1]
            return st + (p._replace(ph='name', has=False, names=tuple(sorted(set(p.names) | {tok}))),)
        if tok == '*':
            return stack[:-1] + (p._replace(ph='star', has=False),)
        if tok == ']' and p.comma:
            return stack[:-2] + (stack[-2]._replace(ph='dlp'),)
        return None
    if p.ph == 'star':
        if tok in NAMES:
            st = _set_late(stack[:-1]) if tok in p.names else stack[:-1]
            return st + (p._replace(ph='sname', names=tuple(sorted(set(p.names) | {tok}))),)
        return None
    if p.ph in ('name', 'sname', 'bound', 'done'):
        if tok == ':' and p.ph == 'name':
            return stack + (_fresh('tbound'),)
        if tok == '=' and p.ph in ('name', 'sname', 'bound'):
            return stack[:-1] + (p._replace(has=True), _fresh('tsdef' if p.ph == 'sname' else 'tdef'))
        if tok in (',', ']'):
            st, q = endparam(p)
            if tok == ',':
                return st + (q._replace(ph='start', comma=True),)
            return st[:-1] + (st[-1]._replace(ph='dlp'),)
        return None
    return None


def _seq(stack, f, tok):
    ctx = f.ctx
    # ---- expecting an operand ----
    if f.ph == 'o':
        if f.istart and not f.star and not f.taint:           # places that may close or end without an operand
            empty = f.nitems == 0 and not f.comma
            closer = {'paren': ')', 'list': ']', 'call': ')'}.get(ctx)
            if closer and tok == closer and (empty or f.comma):
                if ctx == 'call':
                    return _pop_to(stack, 'call')
                return _pop_to(stack, 'tup' if empty else _close_attr(f))
            if ctx == 'sub' and f.ncol == 0 and tok == ']' and f.comma:
                return _pop_to(stack, 'sub', f.nstar > 0)
            if ctx == 'ret' and empty and tok in (';', 'EOS'):
                return (not stack[-2].late) if tok == 'EOS' else _end_stmt(stack, False)
            if ctx in ('stmt', 'ret', 'annrhs') and f.comma and tok in (';', 'EOS'):
                return (not stack[-2].late) if tok == 'EOS' else _end_stmt(stack, False)
            if ctx == 'stmt' and f.comma and tok == '=' and f.alltgt:
                late = f.tbad or f.nstar > 1
                return _mark_late(stack[:-1], Seq('stmt', nseg=1)) if late else stack[:-1] + (Seq('stmt', nseg=1),)
            if ctx == 'sub' and tok == ':' and f.ncol < 2:
                return stack[:-1] + (f._replace(ncol=f.ncol + 1),)
        if ctx == 'sub' and f.istart and f.ncol > 0:          # empty part of a slice (after ':')
            if tok == ':' and f.ncol < 2:
                return stack[:-1] + (f._replace(ncol=f.ncol + 1),)
            if tok == ',':
                return stack[:-1] + (_finish(f)._replace(comma=True),)
            if tok == ']':
                return _pop_to(stack, 'sub', f.nstar > 0)
            if tok == '*':
                return None
        if tok == 'EOS':
            return False
        return _operand(f, tok, stack)
    # ---- after an operand ----
    if tok in ('(', '['):
        if ctx == 'call' and f.ik == 'n':
            return None
        g = f._replace(pp=f.pp or f.attr == 'psingle')
        return stack[:-1] + (g, _fresh('call' if tok == '(' else 'sub'))
    if ctx == 'call' and f.ik == 'n' and tok != '=':
        return False if tok == 'EOS' else None
    if tok in ('+', '*'):
        return stack[:-1] + (f._replace(ph='o', taint=True, notok=False),)
    if tok == '==' and f.lvl == 'e':
        return stack[:-1] + (f._replace(ph='o', taint=True, notok=False),)
    if tok == 'not' and f.lvl == 'e':
        return stack + (DEAD,)                                 # 'not in' would follow: a dead end in this vocabulary
    if tok == 'if' and f.lvl == 'e' and f.cond != 1:
        return stack[:-1] + (f._replace(ph='o', taint=True, notok=True, cond=1),)
    if tok == 'else' and f.cond == 1:
        return stack[:-1] + (f._replace(ph='o', taint=True, notok=True, cond=2),)
    if f.cond == 1:
        return False if tok == 'EOS' else None
    # ---- the item may end here ----
    if tok == ',' and ctx in ('stmt', 'ret', 'annrhs', 'paren', 'list', 'call', 'sub'):
        if ctx == 'call':
            return stack[:-1] + (_finish(f)._replace(comma=True, kw=f.kw or f.ik == 'k'),)
        return stack[:-1] + (_finish(f)._replace(comma=True),)
    if ctx == 'paren' and tok == ')':
        a = _close_attr(f)
        return None if a is None else _pop_to(stack, a, a == 'psingle' and f.sstar and f.nitems == 0 and not f.comma)
    if ctx == 'list' and tok == ']':
        return _pop_to(stack, _close_attr(f._replace(comma=True)))
    if ctx == 'call':
        if tok == ')':
            return _pop_to(stack, 'call')
        if tok == '=' and f.ik in ('p', 'n') and not f.star and not f.taint and f.attr == 'name':
            st = _set_late(stack[:-1]) if f.nm in f.kwn else stack[:-1]
            return st + (f._replace(ph='o', istart=False, notok=True, ik='k', kw=True, attr='',
                                    kwn=tuple(sorted(set(f.kwn) | {f.nm}))),)
        return False if tok == 'EOS' else None
    if ctx == 'sub':
        if tok == ']':
            return _pop_to(stack, 'sub', f.nstar > 0 or f.star)
        if tok == ':' and f.ncol < 2 and not f.star:
            return stack[:-1] + (f._replace(ph='o', istart=True, notok=True, taint=False, attr='', cond=0, ncol=f.ncol + 1),)
        return None
    if ctx == 'head':
        if tok == ':':
            return stack[:-2] + (stack[-2]._replace(ph='stmt'),)
        return False if tok == 'EOS' else None
    if ctx in ('tbound', 'tdef', 'tsdef'):
        p = stack[-2]
        if ctx == 'tbound' and tok in ('=', ',', ']'):
            p = p._replace(ph='bound')
            return _tparams(stack[:-2] + (p,), p, tok)
        if ctx != 'tbound' and tok in (',', ']'):
            p = p._replace(ph='done')
            return _tparams(stack[:-2] + (p,), p, tok)
        return False if tok == 'EOS' else None
    if ctx in ('pdef', 'pann'):
        if tok in (',', ')') or (tok == '=' and ctx == 'pann'):
            p = stack[-2]
            if ctx == 'pann':
                p = p._replace(ann=True)
                if tok == '=':
                    return None if p.ph == 'sname' else stack[:-2] + (p, _fresh('pdef'))
            else:
                p = p._replace(needdef=False, dflt=p.dflt or not p.star)
            return _params(stack[:-2] + (p,), p, tok)
        return False if tok == 'EOS' else None
    if ctx == 'stmt':
        if tok == '=':
            ok, _ = _item_ok(f)
            if not (ok and f.alltgt):
                return None
            g = _finish(f)
            late = g.tbad or g.nstar > 1 or _seg_late(f)
            return _mark_late(stack[:-1], Seq('stmt', nseg=1)) if late else stack[:-1] + (Seq('stmt', nseg=1),)
        if tok == ':':
            if (f.nseg == 0 and f.nitems == 0 and not f.comma and not f.star and not f.taint
                    and f.attr in ('name', 'sub', 'psingle') and not (f.pp and f.attr != 'psingle')):
                return stack[:-1] + (_fresh('ann', pstar=f.sstar),)
            return None
    if ctx == 'ann' and tok == '=':
        return stack[:-1] + (_fresh('annrhs'),)
    if ctx in ('stmt', 'ret', 'ann', 'annrhs') and tok in (';', 'EOS'):
        late = _seg_late(f) if ctx != 'ann' else f.pstar
        if tok == 'EOS':
            return not (stack[-2].late or late)
        return _end_stmt(stack, late)
    return False if tok == 'EOS' else None


# ---------- table ----------
_rows = {}


def state_of(prefix):
    """State after reading ``prefix`` (a sequence of tokens); None if some token may not come."""
    s = START
    for t in prefix:
        s = step(s, t)
        if s is None:
            return None
    return s


def row(state):
    """Allowed set of a state: a tuple of bools in the order of TOKENS ('<s>' is never allowed)."""
    if state not in _rows:
        if state is None:
            r = (False,) * len(TOKENS)
        else:
            r = tuple(False if t == '<s>' else (bool(step(state, 'EOS')) if t == 'EOS' else step(state, t) is not None)
                      for t in TOKENS)
        _rows[state] = r
    return _rows[state]


def allowed(prefix):
    return row(state_of(prefix))


def _late(stack):
    return isinstance(stack, tuple) and stack != DEAD and any(isinstance(fr, Line) and fr.late for fr in stack)


def late_point(seq):
    """Context checker: the index in ``seq`` (which may end with 'EOS') of the token at which an
    error that only shows at the end became certain. The index of EOS if it became certain only
    there; None if there is no such error or the sequence breaks the syntax first."""
    s = START
    for k, t in enumerate(seq):
        if t == 'EOS':
            return None if step(s, 'EOS') else k
        n = step(s, t)
        if n is None:
            return None
        if _late(n) and not _late(s):
            return k
        s = n
    return None
