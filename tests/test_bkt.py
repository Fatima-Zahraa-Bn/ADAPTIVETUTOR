import pytest

from adaptive_tutor.learner.bkt import (BKTParams, BKTTracker, bkt_update, learning_transition, posterior_correct,
                                        posterior_wrong, predict_correct)

P = BKTParams(p_init=0.3, p_transit=0.1, p_slip=0.1, p_guess=0.2)


def test_posterior_correct_matches_formula():
    # P(L|correct) = 0.3*0.9 / (0.3*0.9 + 0.7*0.2) = 0.27 / 0.41
    assert posterior_correct(0.3, P) == pytest.approx(0.27 / 0.41)


def test_posterior_wrong_matches_formula():
    # P(L|wrong) = 0.3*0.1 / (0.3*0.1 + 0.7*0.8) = 0.03 / 0.59
    assert posterior_wrong(0.3, P) == pytest.approx(0.03 / 0.59)


def test_learning_transition():
    assert learning_transition(0.5, P) == pytest.approx(0.5 + 0.5 * 0.1)


def test_full_update_values():
    assert bkt_update(0.3, True, P) == pytest.approx(0.27 / 0.41 + (1 - 0.27 / 0.41) * 0.1)
    assert bkt_update(0.3, False, P) == pytest.approx(0.03 / 0.59 + (1 - 0.03 / 0.59) * 0.1)


def test_monotonic_direction():
    for p in [0.05, 0.3, 0.5, 0.9]:
        assert bkt_update(p, True, P) > p
        assert posterior_wrong(p, P) < p


@pytest.mark.parametrize("p", [0.0, 0.0001, 0.5, 0.9999, 1.0])
def test_bounds(p):
    for correct in (True, False):
        v = bkt_update(p, correct, P)
        assert 0.0 <= v <= 1.0


def test_repeated_correct_converges_high():
    p = 0.1
    for _ in range(30):
        p = bkt_update(p, True, P)
    assert p > 0.99


def test_predict_correct():
    assert predict_correct(1.0, P) == pytest.approx(0.9)
    assert predict_correct(0.0, P) == pytest.approx(0.2)


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        BKTParams(p_slip=0.6)
    with pytest.raises(ValueError):
        BKTParams(p_guess=0.5)


def test_tracker_uses_concept_params():
    t = BKTTracker()
    assert t.initial("transformation_order") == 0.25
    assert t.initial("unknown_concept") == BKTParams().p_init
