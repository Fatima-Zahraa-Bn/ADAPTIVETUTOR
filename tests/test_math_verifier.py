from fractions import Fraction

import pytest

from adaptive_tutor.analysis.math_verifier import (ParseError, UnsupportedExpressionError, canonical_path, check_solution,
                                                   evaluate_numeric, parse_equation, remaining_cost)
from adaptive_tutor.analysis.misconception_detector import detect_misconception


def eq(s):
    return parse_equation(s)


@pytest.mark.parametrize("src,sol", [("x + 5 = 12", 7), ("3x + 5 = 20", 5), ("4(x + 2) = 20", 3), ("x/4 = 3", 12),
                                     ("-x = 6", -6), ("5x + 3 = 2x + 12", 3), ("2x + 3x + 4 = 19", 3), ("12 = x + 5", 7),
                                     ("0.5x = 2", 4), ("3*x + 5 = 20", 5)])
def test_solutions(src, sol):
    s = eq(src).solution_set()
    assert s.kind == "unique" and s.value == Fraction(sol)


def test_valid_step_is_equivalent():
    assert eq("3x = 15").is_equivalent_to(eq("3x + 5 = 20"))
    assert eq("x + 5/3 = 20/3").is_equivalent_to(eq("3x + 5 = 20"))


def test_invalid_partial_division_not_equivalent():
    assert not eq("x + 5 = 20/3").is_equivalent_to(eq("3x + 5 = 20"))


def test_identity_and_contradiction():
    assert eq("x + 1 = x + 1").solution_set().kind == "all"
    assert eq("x + 1 = x + 2").solution_set().kind == "none"


@pytest.mark.parametrize("bad", ["__import__('os').system('ls') = 1", "x = eval(1)", "lambda: 0 = 1", "x = 1; import os",
                                 "x == 1", "3x + = 2", "((((x)))", "x = 1e9999", "x = " + "9" * 30])
def test_parser_rejects_unsafe_or_invalid(bad):
    with pytest.raises((ParseError, UnsupportedExpressionError)):
        parse_equation(bad)


@pytest.mark.parametrize("nonlinear", ["x^2 = 4", "x*x = 4", "1/x = 2", "x**2 = 9"])
def test_nonlinear_unsupported(nonlinear):
    with pytest.raises(UnsupportedExpressionError):
        parse_equation(nonlinear)


def test_input_length_and_depth_limits():
    with pytest.raises(ParseError):
        parse_equation("x + " + "1 + " * 100 + "1 = 2")
    with pytest.raises(ParseError):
        parse_equation("(" * 40 + "x" + ")" * 40 + " = 1")


def test_unicode_operators():
    assert eq("3x − 1 = 2 × 4").solution_set().value == 3


def test_canonical_paths():
    assert [s.result.text for s in canonical_path(eq("3x + 5 = 20"))] == ["3x = 15", "x = 5"]
    assert [s.operation for s in canonical_path(eq("4(x + 2) = 20"))] == ["distribute", "subtract", "divide"]
    assert remaining_cost(eq("x = 5")) == 0
    assert remaining_cost(eq("3x = 20 - 5")) == 1  # arithmetic tidying is free


def test_check_solution_and_numeric():
    assert check_solution(eq("4(x + 2) = 20"), Fraction(3))
    assert not check_solution(eq("4(x + 2) = 20"), Fraction(4))
    assert evaluate_numeric("20 - 5") == 15


@pytest.mark.parametrize("prev,student,mid", [
    ("3x + 5 = 20", "x + 5 = 20/3", "partial_division"),
    ("3x + 5 = 20", "x = 20/3 - 5", "incorrect_operation_order"),
    ("3x + 5 = 20", "3x = 25", "sign_error_moving_terms"),
    ("3x + 5 = 20", "x = 25/3", "sign_error_moving_terms"),
    ("3x + 5 = 20", "8x = 20", "combine_unlike_terms"),
    ("x + 5 = 12", "x = 17", "sign_error_moving_terms"),
    ("x + 5 = 12", "x = 12", "one_side_only"),
    ("3x = 15", "x = 12", "wrong_inverse_operation"),
    ("3x = 15", "x = 1/5", "reciprocal_error"),
    ("3x = 15", "x = 4", "arithmetic_error"),
    ("x/4 = 3", "x = 3/4", "wrong_inverse_operation"),
    ("4(x + 2) = 20", "4x + 2 = 20", "distribution_error"),
    ("-x = 6", "x = 6", "negative_sign_error"),
    ("5x + 3 = 2x + 12", "7x + 3 = 12", "sign_error_moving_terms"),
])
def test_bug_library(prev, student, mid):
    m = detect_misconception(eq(prev), eq(student))
    assert m is not None and m.misconception_id == mid


def test_unexplained_error_returns_none_or_low_confidence():
    m = detect_misconception(eq("3x + 5 = 20"), eq("7x + 2 = 1"))
    assert m is None or m.confidence <= 0.6
