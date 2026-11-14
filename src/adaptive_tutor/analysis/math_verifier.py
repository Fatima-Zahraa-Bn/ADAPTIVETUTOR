"""Deterministic mathematical verification for linear equations in one unknown.

Design goals
------------
* **Safety** - student text is untrusted. We never call ``eval``, ``exec``,
  ``sympy.sympify`` or ``parse_expr`` on it. A small recursive-descent parser
  accepts only numbers, the variable ``x``, ``+ - * /``, parentheses, implicit
  multiplication (``3x``, ``4(x+2)``) and ``^`` (only so that non-linear input can
  be *recognised and rejected*). Length, depth and number size are bounded.
* **Structure** - the parser keeps an explicit AST so that bracket structure is not
  lost (SymPy auto-distributes ``4*(x+2)``), which is needed to diagnose
  distribution errors.
* **Verification** - equivalence and solutions are computed with SymPy on the
  converted AST (exact rational arithmetic). A linear equation ``A x = B`` has a
  unique solution iff ``A != 0``; two linear equations are equivalent iff their
  solution sets coincide.
* **Canonical solver** - a deterministic step generator produces the reference
  solution path (used for hints, progress measurement and the bug library).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal, Union

import sympy

X = sympy.Symbol("x")

MAX_INPUT_LENGTH = 160
MAX_DEPTH = 25
MAX_NUMBER_DIGITS = 9


class ParseError(ValueError):
    """Input is not a syntactically valid expression/equation."""


class UnsupportedExpressionError(ValueError):
    """Input is valid syntax but outside the supported (linear, one-unknown) scope."""


# --------------------------------------------------------------------------- AST
@dataclass(frozen=True)
class Num:
    value: Fraction


@dataclass(frozen=True)
class Var:
    name: str = "x"


@dataclass(frozen=True)
class Neg:
    operand: "Node"


@dataclass(frozen=True)
class BinOp:
    op: Literal["+", "-", "*", "/", "^"]
    left: "Node"
    right: "Node"


Node = Union[Num, Var, Neg, BinOp]


# ------------------------------------------------------------------- tokenizer
_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?)|(x)|(\*\*|[+\-*/^()=]))")

_UNICODE_MAP = {
    "−": "-", "–": "-", "—": "-", "×": "*", "·": "*",
    "⋅": "*", "÷": "/", "∕": "/", "X": "x", "²": "^2",
}


def normalize_math_text(text: str) -> str:
    for src, dst in _UNICODE_MAP.items():
        text = text.replace(src, dst)
    return text


def _tokenize(text: str) -> list[str]:
    text = normalize_math_text(text).strip()
    if len(text) > MAX_INPUT_LENGTH:
        raise ParseError("input too long")
    pos = 0
    tokens: list[str] = []
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise ParseError(f"unexpected character {text[pos]!r}")
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok == "**":
            tok = "^"
        if m.group(1) and len(m.group(1).replace(".", "")) > MAX_NUMBER_DIGITS:
            raise ParseError("number too large")
        tokens.append(tok)
        pos = m.end()
    return tokens


class _Parser:
    """Grammar (implicit multiplication between adjacent factors)::

        expr   := term (("+" | "-") term)*
        term   := unary (("*" | "/") unary | <implicit> power)*
        unary  := ("+" | "-") unary | power
        power  := atom ("^" unary)?
        atom   := NUMBER | "x" | "(" expr ")"
    """

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0
        self.depth = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> str:
        tok = self.peek()
        if tok is None:
            raise ParseError("unexpected end of input")
        self.i += 1
        return tok

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ParseError("expression nested too deeply")

    def parse_expr(self) -> Node:
        self._enter()
        node = self.parse_term()
        while self.peek() in ("+", "-"):
            op = self.take()
            node = BinOp(op, node, self.parse_term())  # type: ignore[arg-type]
        self.depth -= 1
        return node

    def parse_term(self) -> Node:
        node = self.parse_unary()
        while True:
            tok = self.peek()
            if tok in ("*", "/"):
                self.take()
                node = BinOp(tok, node, self.parse_unary())  # type: ignore[arg-type]
            elif tok is not None and (tok == "x" or tok == "(" or tok[0].isdigit()):
                node = BinOp("*", node, self.parse_power())
            else:
                return node

    def parse_unary(self) -> Node:
        tok = self.peek()
        if tok in ("+", "-"):
            self.take()
            self._enter()
            inner = self.parse_unary()
            self.depth -= 1
            return Neg(inner) if tok == "-" else inner
        return self.parse_power()

    def parse_power(self) -> Node:
        base = self.parse_atom()
        if self.peek() == "^":
            self.take()
            return BinOp("^", base, self.parse_unary())
        return base

    def parse_atom(self) -> Node:
        tok = self.take()
        if tok == "x":
            return Var()
        if tok == "(":
            node = self.parse_expr()
            if self.take() != ")":
                raise ParseError("missing ')'")
            return node
        if tok[0].isdigit():
            return Num(Fraction(tok))
        raise ParseError(f"unexpected token {tok!r}")


def parse_expression(text: str) -> Node:
    tokens = _tokenize(text)
    if not tokens:
        raise ParseError("empty expression")
    if "=" in tokens:
        raise ParseError("unexpected '=' in expression")
    parser = _Parser(tokens)
    node = parser.parse_expr()
    if parser.peek() is not None:
        raise ParseError(f"unexpected token {parser.peek()!r}")
    return node


# ------------------------------------------------------------- linear terms
@dataclass(frozen=True)
class Term:
    """A single additive term ``coef * x`` (var=True) or constant ``coef``."""

    coef: Fraction
    var: bool

    def scaled(self, k: Fraction) -> "Term":
        return Term(self.coef * k, self.var)


def to_terms(node: Node) -> list[Term]:
    """Expand an AST into a list of additive terms (distributing products).

    Like terms are *not* merged, so ``2x + 3x + 4`` keeps three terms.
    Raises UnsupportedExpressionError for non-linear input.
    """
    if isinstance(node, Num):
        return [Term(node.value, False)]
    if isinstance(node, Var):
        return [Term(Fraction(1), True)]
    if isinstance(node, Neg):
        return [t.scaled(Fraction(-1)) for t in to_terms(node.operand)]
    if node.op == "+":
        return to_terms(node.left) + to_terms(node.right)
    if node.op == "-":
        return to_terms(node.left) + [t.scaled(Fraction(-1)) for t in to_terms(node.right)]
    if node.op == "*":
        left, right = to_terms(node.left), to_terms(node.right)
        left_const, right_const = _constant_value(left), _constant_value(right)
        if left_const is not None:
            return [t.scaled(left_const) for t in right]
        if right_const is not None:
            return [t.scaled(right_const) for t in left]
        raise UnsupportedExpressionError("product of two expressions containing x (non-linear)")
    if node.op == "/":
        denom = _constant_value(to_terms(node.right))
        if denom is None:
            raise UnsupportedExpressionError("division by an expression containing x")
        if denom == 0:
            raise UnsupportedExpressionError("division by zero")
        return [t.scaled(1 / denom) for t in to_terms(node.left)]
    if node.op == "^":
        base = to_terms(node.left)
        exponent = _constant_value(to_terms(node.right))
        base_const = _constant_value(base)
        if base_const is not None and exponent is not None and exponent.denominator == 1 and 0 <= exponent <= 6:
            return [Term(base_const ** int(exponent), False)]
        if exponent == 1:
            return base
        raise UnsupportedExpressionError("powers of x are outside the linear scope")
    raise ParseError("unknown node")  # pragma: no cover


def _constant_value(terms: list[Term]) -> Fraction | None:
    if any(t.var and t.coef != 0 for t in terms):
        return None
    return sum((t.coef for t in terms), Fraction(0))


def node_to_sympy(node: Node) -> sympy.Expr:
    """Convert the safe AST to a SymPy expression (no string evaluation)."""
    if isinstance(node, Num):
        return sympy.Rational(node.value.numerator, node.value.denominator)
    if isinstance(node, Var):
        return X
    if isinstance(node, Neg):
        return -node_to_sympy(node.operand)
    left, right = node_to_sympy(node.left), node_to_sympy(node.right)
    if node.op == "+":
        return left + right
    if node.op == "-":
        return left - right
    if node.op == "*":
        return left * right
    if node.op == "/":
        return left / right
    return left ** right


def has_bracket_product(node: Node) -> bool:
    """True if the AST contains ``k * (... x ...)`` with a sum inside brackets."""
    if isinstance(node, BinOp):
        if node.op == "*":
            for a, b in ((node.left, node.right), (node.right, node.left)):
                if isinstance(b, BinOp) and b.op in "+-" and any(t.var for t in to_terms(b)) and _constant_value(to_terms(a)) is not None:
                    return True
        return has_bracket_product(node.left) or has_bracket_product(node.right)
    if isinstance(node, Neg):
        return has_bracket_product(node.operand)
    return False


# ------------------------------------------------------------------ formatting
def _fmt_number(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def _fmt_term_abs(t: Term) -> str:
    c = abs(t.coef)
    if not t.var:
        return _fmt_number(c)
    if c == 1:
        return "x"
    if c.numerator == 1:
        return f"x/{c.denominator}"
    if c.denominator == 1:
        return f"{c.numerator}x"
    return f"{c.numerator}x/{c.denominator}"


def format_side(terms: list[Term]) -> str:
    terms = [t for t in terms if t.coef != 0] or [Term(Fraction(0), False)]
    out = ""
    for i, t in enumerate(terms):
        body = _fmt_term_abs(t)
        if i == 0:
            out = ("-" if t.coef < 0 else "") + body
        else:
            out += (" - " if t.coef < 0 else " + ") + body
    return out


def merge_like(terms: list[Term]) -> list[Term]:
    a = sum((t.coef for t in terms if t.var), Fraction(0))
    b = sum((t.coef for t in terms if not t.var), Fraction(0))
    out: list[Term] = []
    if a != 0:
        out.append(Term(a, True))
    if b != 0 or not out:
        out.append(Term(b, False))
    return out


# -------------------------------------------------------------------- Equation
@dataclass(frozen=True)
class SolutionSet:
    kind: Literal["unique", "none", "all"]
    value: Fraction | None = None

    def same_as(self, other: "SolutionSet") -> bool:
        return self.kind == other.kind and self.value == other.value


@dataclass
class Equation:
    """An equation ``lhs = rhs`` with both an AST and an expanded term view."""

    lhs: Node
    rhs: Node
    text: str = ""
    _lt: list[Term] = field(default_factory=list, repr=False)
    _rt: list[Term] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._lt = to_terms(self.lhs)
        self._rt = to_terms(self.rhs)
        if not self.text:
            self.text = f"{format_side(self._lt)} = {format_side(self._rt)}"

    # term views ---------------------------------------------------------
    @property
    def lhs_terms(self) -> list[Term]:
        return [t for t in self._lt if t.coef != 0] or [Term(Fraction(0), False)]

    @property
    def rhs_terms(self) -> list[Term]:
        return [t for t in self._rt if t.coef != 0] or [Term(Fraction(0), False)]

    @classmethod
    def from_terms(cls, lhs: list[Term], rhs: list[Term]) -> "Equation":
        return cls(_terms_to_node(lhs), _terms_to_node(rhs), f"{format_side(lhs)} = {format_side(rhs)}")

    def linear_form(self) -> tuple[Fraction, Fraction]:
        """Return (A, B) such that the equation is equivalent to A*x = B."""
        a = sum((t.coef for t in self._lt if t.var), Fraction(0)) - sum((t.coef for t in self._rt if t.var), Fraction(0))
        b = sum((t.coef for t in self._rt if not t.var), Fraction(0)) - sum((t.coef for t in self._lt if not t.var), Fraction(0))
        return a, b

    def solution_set(self) -> SolutionSet:
        """Solve with SymPy and cross-check with the exact linear form."""
        a, b = self.linear_form()
        expr = sympy.expand(node_to_sympy(self.lhs) - node_to_sympy(self.rhs))
        sols = sympy.solve(sympy.Eq(expr, 0), X)
        if a == 0:
            return SolutionSet("all") if b == 0 else SolutionSet("none")
        value = b / a
        if len(sols) != 1 or sympy.Rational(value.numerator, value.denominator) != sols[0]:  # pragma: no cover
            raise AssertionError("SymPy and linear-form solutions disagree")
        return SolutionSet("unique", value)

    def is_equivalent_to(self, other: "Equation") -> bool:
        return self.solution_set().same_as(other.solution_set())

    def is_solved_form(self) -> bool:
        lt, rt = self.lhs_terms, self.rhs_terms
        return (len(lt) == 1 and lt[0].var and lt[0].coef == 1 and len(rt) == 1 and not rt[0].var) or (
            len(rt) == 1 and rt[0].var and rt[0].coef == 1 and len(lt) == 1 and not lt[0].var
        )

    def oriented(self) -> "Equation":
        """Put the variable on the left (``12 = x + 5`` -> ``x + 5 = 12``)."""
        if not any(t.var for t in self.lhs_terms) and any(t.var for t in self.rhs_terms):
            return Equation(self.rhs, self.lhs, f"{format_side(self._rt)} = {format_side(self._lt)}")
        return self

    def has_brackets(self) -> bool:
        return has_bracket_product(self.lhs) or has_bracket_product(self.rhs)

    def __str__(self) -> str:
        return self.text


def _terms_to_node(terms: list[Term]) -> Node:
    terms = [t for t in terms if t.coef != 0] or [Term(Fraction(0), False)]
    node: Node | None = None
    for t in terms:
        base: Node = BinOp("*", Num(abs(t.coef)), Var()) if t.var else Num(abs(t.coef))
        if node is None:
            node = Neg(base) if t.coef < 0 else base
        else:
            node = BinOp("-" if t.coef < 0 else "+", node, base)
    assert node is not None
    return node


def parse_equation(text: str) -> Equation:
    """Parse ``lhs = rhs`` safely. Raises ParseError / UnsupportedExpressionError."""
    cleaned = normalize_math_text(text).strip()
    if len(cleaned) > MAX_INPUT_LENGTH:
        raise ParseError("input too long")
    parts = cleaned.split("=")
    if len(parts) != 2:
        raise ParseError("an equation needs exactly one '='")
    lhs, rhs = parse_expression(parts[0]), parse_expression(parts[1])
    return Equation(lhs, rhs, " ".join(cleaned.split()))


def evaluate_numeric(text: str) -> Fraction:
    """Safely evaluate a constant arithmetic expression such as ``20 - 5``."""
    terms = to_terms(parse_expression(text))
    value = _constant_value(terms)
    if value is None:
        raise UnsupportedExpressionError("expression contains x")
    return value


def check_solution(equation: Equation, value: Fraction) -> bool:
    """Substitute ``value`` into ``equation`` (technique: check by substitution)."""
    lhs = node_to_sympy(equation.lhs).subs(X, sympy.Rational(value.numerator, value.denominator))
    rhs = node_to_sympy(equation.rhs).subs(X, sympy.Rational(value.numerator, value.denominator))
    return sympy.simplify(lhs - rhs) == 0


# ------------------------------------------------------------ canonical solver
@dataclass(frozen=True)
class SolutionStep:
    technique_id: str
    operation: Literal["distribute", "divide_factor", "combine", "collect", "subtract", "add", "divide", "multiply", "negate"]
    operand: Fraction | None
    description: str
    result: Equation
    cost: int = 1  # pure arithmetic tidying of a constant side costs 0


def _split(terms: list[Term]) -> tuple[list[Term], list[Term]]:
    return [t for t in terms if t.var], [t for t in terms if not t.var]


def next_steps(eq: Equation) -> list[SolutionStep]:
    """Valid next transformations, canonical (textbook) step first."""
    eq = eq.oriented()
    steps: list[SolutionStep] = []
    lt, rt = eq.lhs_terms, eq.rhs_terms
    lx, lc = _split(lt)
    rx, rc = _split(rt)

    if eq.has_brackets():
        lhs_node = eq.lhs
        if isinstance(lhs_node, BinOp) and lhs_node.op == "*" and not rx:
            factor = _constant_value(to_terms(lhs_node.left))
            inner = lhs_node.right
            if factor is None:
                factor, inner = _constant_value(to_terms(lhs_node.right)), lhs_node.left
            if factor not in (None, 0, 1):
                rhs_val = sum((t.coef for t in rc), Fraction(0))
                res = Equation.from_terms(to_terms(inner), [Term(rhs_val / factor, False)])
                steps.append(SolutionStep("tech_divide_factor_first", "divide_factor", factor, f"divide both sides by {_fmt_number(factor)}", res))
        res = Equation.from_terms(lt, rt)
        steps.insert(0, SolutionStep("tech_expand_then_solve", "distribute", None, "expand the brackets (distribute)", res))
        return steps

    if len(lx) > 1 or len(lc) > 1:
        res = Equation.from_terms(merge_like(lt), rt)
        steps.append(SolutionStep("tech_combine_like_terms", "combine", None, "combine like terms on the left side", res))
        return steps
    if rx:
        k = rx[0].coef
        new_l = merge_like(lx + lc + [Term(-k, True)])
        new_r = [t for t in rt if not t.var] or [Term(Fraction(0), False)]
        verb = "subtract" if k > 0 else "add"
        steps.append(SolutionStep("tech_collect_variable_terms", "collect", k, f"{verb} {_fmt_term_abs(Term(k, True))} on both sides", Equation.from_terms(new_l, merge_like(new_r))))
        return steps
    if len(rc) > 1:
        steps.append(SolutionStep("tech_combine_like_terms", "combine", None, "compute the right side", Equation.from_terms(lt, merge_like(rt)), cost=0))
        return steps
    if lc and lx:
        c = lc[0].coef
        rhs_val = rc[0].coef if rc else Fraction(0)
        technique = "tech_subtract_constant" if c > 0 else "tech_add_constant"
        op: Literal["subtract", "add"] = "subtract" if c > 0 else "add"
        steps.append(SolutionStep(technique, op, abs(c), f"{op} {_fmt_number(abs(c))} on both sides", Equation.from_terms(lx, [Term(rhs_val - c, False)])))
        a = lx[0].coef
        if a not in (0, 1):
            steps.append(SolutionStep("tech_divide_by_coefficient", "divide", a, f"divide every term by {_fmt_number(a)}", Equation.from_terms([Term(Fraction(1), True), Term(c / a, False)], [Term(rhs_val / a, False)])))
        return steps
    if lx and not lc:
        a = lx[0].coef
        rhs_val = rc[0].coef if rc else Fraction(0)
        if a == 1:
            return []
        if a == -1:
            steps.append(SolutionStep("tech_negate_both_sides", "negate", Fraction(-1), "multiply both sides by -1", Equation.from_terms([Term(Fraction(1), True)], [Term(-rhs_val, False)])))
        elif a.numerator == 1 and a.denominator > 1:
            steps.append(SolutionStep("tech_multiply_by_denominator", "multiply", Fraction(a.denominator), f"multiply both sides by {a.denominator}", Equation.from_terms([Term(Fraction(1), True)], [Term(rhs_val / a, False)])))
        else:
            steps.append(SolutionStep("tech_divide_by_coefficient", "divide", a, f"divide both sides by {_fmt_number(a)}", Equation.from_terms([Term(Fraction(1), True)], [Term(rhs_val / a, False)])))
    return steps


def canonical_path(eq: Equation, max_steps: int = 12) -> list[SolutionStep]:
    path: list[SolutionStep] = []
    current = eq
    for _ in range(max_steps):
        options = next_steps(current)
        if not options:
            break
        path.append(options[0])
        current = options[0].result
    return path


def remaining_cost(eq: Equation) -> int:
    """Number of (non-trivial) canonical steps still needed to solve ``eq``."""
    return sum(step.cost for step in canonical_path(eq))


def describe_term(t: Term) -> str:
    """Signed display of a term, e.g. '+5', '-7', '+2x'."""
    return ("-" if t.coef < 0 else "+") + _fmt_term_abs(t)


def format_number(v: Fraction) -> str:
    return _fmt_number(v)
