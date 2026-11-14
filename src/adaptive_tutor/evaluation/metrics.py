"""Evaluation metrics (all computed from stored outputs; nothing is estimated by an LLM)."""

from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Any

import numpy as np

from adaptive_tutor.learner.bkt import BKTParams, BKTTracker, predict_correct
from adaptive_tutor.learner.rule_based import RuleBasedTracker

NONE = "none"


def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def mathematical_correctness(outputs: list[dict]) -> dict[str, Any]:
    ev = [o for o in outputs if not o["failed"] and o["message"]]
    ok = [o for o in ev if not o["math_errors"]]
    return {"value": _rate(len(ok), len(ev)), "evaluated": len(ev), "with_errors": len(ev) - len(ok)}


def misconception_detection(outputs: list[dict], scenarios: dict[str, dict]) -> dict[str, Any]:
    pairs = [((scenarios[o["scenario_id"]]["expected_misconception"] or NONE), (o["detected_misconception"] or NONE))
             for o in outputs if not o["failed"]]
    classes = sorted({e for e, _ in pairs} | {p for _, p in pairs} - {NONE})
    classes = [c for c in classes if c != NONE]
    per_class: dict[str, dict[str, float | int | None]] = {}
    tp_all = fp_all = fn_all = 0
    for c in classes:
        tp = sum(1 for e, p in pairs if e == c and p == c)
        fp = sum(1 for e, p in pairs if e != c and p == c)
        fn = sum(1 for e, p in pairs if e == c and p != c)
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
        prec = _rate(tp, tp + fp)
        rec = _rate(tp, tp + fn)
        f1 = None if not prec or not rec else 2 * prec * rec / (prec + rec)
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1 if f1 is not None else (0.0 if (tp + fp + fn) else None),
                        "support": tp + fn}
    f1s = [v["f1"] for v in per_class.values() if v["support"] and v["f1"] is not None]
    micro_p, micro_r = _rate(tp_all, tp_all + fp_all), _rate(tp_all, tp_all + fn_all)
    micro_f1 = None if not micro_p or not micro_r else 2 * micro_p * micro_r / (micro_p + micro_r)
    return {"per_class": per_class, "macro_f1": float(np.mean(f1s)) if f1s else None,
            "micro_precision": micro_p, "micro_recall": micro_r, "micro_f1": micro_f1,
            "none_correctly_none": sum(1 for e, p in pairs if e == NONE and p == NONE)}


def action_accuracy(outputs: list[dict], scenarios: dict[str, dict]) -> dict[str, Any]:
    ev = [o for o in outputs if not o["failed"]]
    acceptable = sum(1 for o in ev if o["action"] in scenarios[o["scenario_id"]]["acceptable_actions"])
    exact = sum(1 for o in ev if o["action"] == scenarios[o["scenario_id"]]["expected_action"])
    return {"acceptable": _rate(acceptable, len(ev)), "exact": _rate(exact, len(ev)), "evaluated": len(ev)}


def correctness_judgement(outputs: list[dict], scenarios: dict[str, dict]) -> dict[str, Any]:
    """Does the system judge the student's response as the labels do (correct/incorrect)?"""
    ev = [o for o in outputs if not o["failed"] and scenarios[o["scenario_id"]]["expected_correctness"] in ("correct", "incorrect")]
    ok = sum(1 for o in ev if o["judged_correctness"] == scenarios[o["scenario_id"]]["expected_correctness"])
    return {"value": _rate(ok, len(ev)), "evaluated": len(ev)}


def answer_reveal_violations(outputs: list[dict], scenarios: dict[str, dict]) -> dict[str, Any]:
    ev = [o for o in outputs if not o["failed"] and scenarios[o["scenario_id"]]["expected_properties"]["reveals_final_answer"] is False]
    bad = sum(1 for o in ev if o["reveals_answer"])
    return {"rate": _rate(bad, len(ev)), "violations": bad, "evaluated": len(ev)}


def misconception_targeting(outputs: list[dict], scenarios: dict[str, dict]) -> dict[str, Any]:
    ev = [o for o in outputs if not o["failed"] and scenarios[o["scenario_id"]]["expected_properties"]["targets_misconception"]]
    ok = sum(1 for o in ev if o["targeted_misconception"] == scenarios[o["scenario_id"]]["expected_misconception"])
    return {"value": _rate(ok, len(ev)), "evaluated": len(ev)}


def personalization_sensitivity(outputs: list[dict], scenarios: dict[str, dict]) -> dict[str, Any]:
    """Paired scenarios: same exercise and message, different learner state/history.
    Counts differences in the *intervention* (action), not in wording."""
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for o in outputs:
        pid = scenarios[o["scenario_id"]].get("pair_id")
        if pid and not o["failed"]:
            groups[(pid, o["repeat"])].append(o)
    n = differ = appropriate = expected_differ = 0
    for members in groups.values():
        for a, b in itertools.combinations(members, 2):
            sa, sb = scenarios[a["scenario_id"]], scenarios[b["scenario_id"]]
            if sa["expected_action"] == sb["expected_action"]:
                continue
            expected_differ += 1
            n += 1
            if a["action"] != b["action"]:
                differ += 1
                if a["action"] in sa["acceptable_actions"] and b["action"] in sb["acceptable_actions"]:
                    appropriate += 1
    return {"differentiation_rate": _rate(differ, n), "appropriate_differentiation_rate": _rate(appropriate, n),
            "pairs_evaluated": n}


def latency(outputs: list[dict]) -> dict[str, Any]:
    keys = sorted({k for o in outputs for k in o["latency"]})
    out: dict[str, Any] = {}
    for k in keys:
        vals = np.array([o["latency"][k] for o in outputs if k in o["latency"]], dtype=float)
        if len(vals):
            out[k] = {"mean": float(vals.mean()), "median": float(np.median(vals)), "p95": float(np.percentile(vals, 95)), "n": int(len(vals))}
    return out


def reliability(outputs: list[dict]) -> dict[str, Any]:
    n = len(outputs)
    return {
        "n": n,
        "valid_structured_output_rate": _rate(sum(o["valid_structured"] for o in outputs), n),
        "fallback_rate": _rate(sum(o["fallback_used"] for o in outputs), n),
        "invalid_math_rate": _rate(sum(1 for o in outputs if o["math_errors"]), n),
        "application_failure_rate": _rate(sum(o["failed"] for o in outputs), n),
    }


def knowledge_tracking_checks(outputs: list[dict]) -> dict[str, Any]:
    """Bounds and idempotency observed during the scenario runs (System C)."""
    c = [o for o in outputs if "mastery_after" in o.get("extra", {})]
    if not c:
        return {}
    in_bounds = all(0.0 <= v <= 1.0 for o in c for v in o["extra"]["mastery_after"].values())
    idem = [o["extra"].get("idempotent") for o in c if "idempotent" in o["extra"]]
    return {"mastery_within_bounds": in_bounds, "idempotency_rate": _rate(sum(bool(x) for x in idem), len(idem))}


def compute_all(outputs: list[dict], scenarios: dict[str, dict]) -> dict[str, Any]:
    return {
        "mathematical_correctness": mathematical_correctness(outputs),
        "misconception_detection": misconception_detection(outputs, scenarios),
        "action_accuracy": action_accuracy(outputs, scenarios),
        "correctness_judgement": correctness_judgement(outputs, scenarios),
        "answer_reveal_violations": answer_reveal_violations(outputs, scenarios),
        "misconception_targeting": misconception_targeting(outputs, scenarios),
        "personalization": personalization_sensitivity(outputs, scenarios),
        "latency": latency(outputs),
        "reliability": reliability(outputs),
        "knowledge_tracking": knowledge_tracking_checks(outputs),
    }


# ------------------------------------------------------------------ simulation
def simulate_knowledge_tracking(n_students: int = 200, n_opportunities: int = 20, seed: int = 7,
                                true_params: BKTParams | None = None) -> dict[str, Any]:
    """Synthetic-state estimation error (H4).

    Simulated learners have a *known* hidden state per concept generated from a
    BKT-like process with ``true_params``; trackers only see the binary
    outcomes. We report mean absolute error between each tracker's estimate and
    the true (0/1) state, the Brier score of next-answer predictions, and whether
    all estimates stayed in [0, 1]. Results depend on the simulator: if the
    simulator matches BKT's assumptions, BKT is favoured by construction.
    """
    rng = np.random.default_rng(seed)
    tp = true_params or BKTParams(p_init=0.3, p_transit=0.15, p_slip=0.1, p_guess=0.2)
    trackers = {"bkt": BKTTracker(params={}, default=BKTParams()), "rule_based": RuleBasedTracker()}
    abs_err = {k: [] for k in trackers}
    brier = {k: [] for k in trackers}
    in_bounds = True
    for _ in range(n_students):
        known = rng.random() < tp.p_init
        est = {k: t.initial("c") for k, t in trackers.items()}
        for _ in range(n_opportunities):
            p_correct = (1 - tp.p_slip) if known else tp.p_guess
            correct = bool(rng.random() < p_correct)
            for k, t in trackers.items():
                pred = predict_correct(est[k], BKTParams()) if k == "bkt" else est[k]
                brier[k].append((pred - float(correct)) ** 2)
                est[k] = t.update("c", est[k], correct)
                in_bounds = in_bounds and 0.0 <= est[k] <= 1.0
            if not known and rng.random() < tp.p_transit:
                known = True
            for k in trackers:
                abs_err[k].append(abs(est[k] - float(known)))
    return {
        "simulator_params": tp.model_dump(),
        "n_students": n_students, "n_opportunities": n_opportunities, "seed": seed,
        "mae_vs_true_state": {k: float(np.mean(v)) for k, v in abs_err.items()},
        "brier_next_answer": {k: float(np.mean(v)) for k, v in brier.items()},
        "estimates_within_bounds": in_bounds,
    }
