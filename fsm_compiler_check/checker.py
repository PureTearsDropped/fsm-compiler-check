# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""State machine in the middle, compiler at the end.

The two kinds of mistake a checker can make cost different amounts when the answers are used to
train a model:

  * a wrong ban (a token that may come is refused) teaches the model to close a path that exists;
  * a wrong pass (a token that may not come is allowed) only leaves the question open.

So the state machine (fast, a table look-up) is used as it is for "may come", but every ban is
confirmed by the compiler before it is used as a refutation (``confirm_ban``). Whole programs
are always judged by the compiler. When a finished program fails, ``locate`` finds the first
refuted token (binary search with the compiler; syntax errors) or the token at which a
context error became certain (state machine + the compiler's error offset). Whenever the
compiler and the machine disagree, the machine's row for that state is patched with the
compiler's answer and the disagreement is recorded.
"""
import codeop
import warnings

from . import fsm

IX = {t: i for i, t in enumerate(fsm.TOKENS)}


def compiles_prefix(src):
    """Can ``src`` still be continued into a program? (the compiler's answer)"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            codeop.compile_command(src + ' \\', symbol='exec')
            return True
        except (SyntaxError, ValueError, OverflowError):
            return False


def compiles_full(src):
    """Does ``src`` compile as a finished program?"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return codeop.compile_command(src, symbol='exec') is not None
        except (SyntaxError, ValueError, OverflowError):
            return False


def compiler_ok(prefix, tok):
    """The compiler's answer to "may ``tok`` come after ``prefix``?" (``tok == 'EOS'``: may it end here?)."""
    p = ' '.join(prefix)
    if tok == 'EOS':
        return compiles_full(p)
    if tok == '<s>':
        return False                       # never comes ('x <s>' would read as 'x < s >')
    return compiles_prefix((p + ' ' + tok).strip())


def compiler_row(prefix):
    return tuple(compiler_ok(prefix, t) for t in fsm.TOKENS)


class Checker:
    """Allowed sets from the state machine, bans and finished programs confirmed by the compiler.

    stats: asked (prefixes looked up), eos_disagree, ban_asked, ban_wrong, located, ctx, late
    disagreements: list of dicts (kind, prefix, token, compiler)
    """

    def __init__(self, cache_max=200_000):
        self.patch = {}                    # state -> corrected row
        self.cache_max = cache_max
        self._rows, self._bans = {}, {}
        self.stats = dict(asked=0, eos_disagree=0, ban_asked=0, ban_wrong=0, located=0, ctx=0, late=0)
        self.disagreements = []

    # ----- allowed sets -----
    def _row(self, state):
        return self.patch.get(state) or fsm.row(state)

    def _set(self, prefix, tok, ok):
        st = fsm.state_of(prefix)
        if st is not None:
            r = list(self._row(st))
            r[IX[tok]] = ok
            self.patch[st] = tuple(r)
        k = tuple(prefix)
        if k in self._rows:
            r = list(self._rows[k])
            r[IX[tok]] = ok
            self._rows[k] = tuple(r)

    def allowed(self, prefix):
        """Allowed set after ``prefix`` (tuple of bools in the order of fsm.TOKENS).
        Tokens: the state machine. EOS: the compiler (a finished program is always the compiler's call)."""
        k = tuple(prefix)
        if k not in self._rows:
            if len(self._rows) > self.cache_max:
                self._rows.clear()
            st = fsm.state_of(prefix)
            r = list(self._row(st))
            e = compiles_full(' '.join(prefix))
            self.stats['asked'] += 1
            if e != r[IX['EOS']]:
                self.stats['eos_disagree'] += 1
                self.disagreements.append(dict(kind='eos', prefix=' '.join(prefix), token='EOS', compiler=e))
                if st is not None:
                    q = list(self._row(st))
                    q[IX['EOS']] = e
                    self.patch[st] = tuple(q)
            r[IX['EOS']] = e
            self._rows[k] = tuple(r)
        return self._rows[k]

    # ----- refutations -----
    def confirm_ban(self, prefix, tok):
        """True if the compiler agrees that ``tok`` may not come after ``prefix``.
        Use only confirmed bans as refutations (a wrong ban would close a path that exists)."""
        if tok == '<s>':
            return True
        k = (tuple(prefix), tok)
        if k not in self._bans:
            if len(self._bans) > self.cache_max:
                self._bans.clear()
            self.stats['ban_asked'] += 1
            ok = compiler_ok(prefix, tok)
            if ok:
                self.stats['ban_wrong'] += 1
                self.disagreements.append(dict(kind='ban', prefix=' '.join(prefix), token=tok, compiler=True))
                self._set(prefix, tok, True)
            self._bans[k] = not ok
        return self._bans[k]

    def locate(self, seq):
        """``seq`` ends with 'EOS' and does not compile. Return the index k of the first token that may
        not come (``seq[k]`` after ``seq[:k]``), by binary search with the compiler. If every token can
        still be continued and only the finished program fails, k is the index of EOS.
        Needs monotonicity (a prefix that cannot be continued stays so when tokens are added)."""
        body = list(seq[:-1])
        lo, hi = 0, len(body)              # body[:lo] can be continued
        if compiles_prefix(' '.join(body)):
            k = len(body)
        else:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if compiles_prefix(' '.join(body[:mid])):
                    lo = mid
                else:
                    hi = mid
            k = hi - 1
        self.stats['located'] += 1
        tok = seq[k]
        if self.allowed(seq[:k])[IX[tok]] and tok != 'EOS':
            self.disagreements.append(dict(kind='allow', prefix=' '.join(seq[:k]), token=tok, compiler=False))
            self._set(seq[:k], tok, False)
        return k

    def locate_ctx(self, seq):
        """Like ``locate``, but a context error (the program fails only when finished: return outside a
        function, a repeated name ...) is placed at the token where the state machine saw it become
        certain, if the compiler's error offset lies at or before that token; otherwise at EOS."""
        body = list(seq[:-1])
        if not compiles_prefix(' '.join(body)):
            return self.locate(seq)
        self.stats['located'] += 1
        j = None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                codeop.compile_command(' '.join(body), symbol='exec')
            except SyntaxError as e:
                j = _err_token(body, e)
        k = fsm.late_point(seq)
        if k is not None and j is not None and j <= k:
            self.stats['ctx' if k < len(body) else 'late'] += 1
            return k
        self.stats['late'] += 1
        return len(body)


def _err_token(body, e):
    """The compiler's error offset (characters) as a token index (tokens are joined by one space)."""
    if e.offset is None:
        return None
    pos, p = [], 0
    for t in body:
        pos.append(p)
        p += len(t) + 1
    return max((i for i, q in enumerate(pos) if q <= e.offset - 1), default=None)
