"""Approach B: Bayesian Knowledge Tracing (Corbett & Anderson, 1995).

Each concept (knowledge component) is a two-state hidden Markov model
(known / not known) with four parameters:

* P(L0) prior probability the concept is already known
* P(T)  probability of learning (transition unknown -> known) per opportunity
* P(S)  slip: answering wrongly although the concept is known
* P(G)  guess: answering correctly although it is not known

Posterior after an observation::

    P(L|correct) = P(L)(1-S) / [P(L)(1-S) + (1-P(L))G]
    P(L|wrong)   = P(L)S     / [P(L)S     + (1-P(L))(1-G)]
    P(L_next)    = P(L|obs) + (1 - P(L|obs)) T

Prototype parameters below are fixed literature-typical values chosen *a priori*;
they were **not** fitted to data (no learner data exists for this prototype),
so the resulting numbers are model estimates, not calibrated probabilities.
Identifiability requires S < 0.5 and G < 0.5 (enforced: S + G < 1, both < 0.5).
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class BKTParams(BaseModel):
    p_init: float = Field(0.3, ge=0.0, le=1.0)
    p_transit: float = Field(0.1, ge=0.0, le=1.0)
    p_slip: float = Field(0.1, ge=0.0, lt=0.5)
    p_guess: float = Field(0.2, ge=0.0, lt=0.5)

    @model_validator(mode="after")
    def _identifiable(self) -> "BKTParams":
        if self.p_slip + self.p_guess >= 1.0:
            raise ValueError("BKT requires slip + guess < 1")
        return self


def posterior_correct(p_l: float, p: BKTParams) -> float:
    num = p_l * (1 - p.p_slip)
    den = num + (1 - p_l) * p.p_guess
    return num / den if den > 0 else p_l


def posterior_wrong(p_l: float, p: BKTParams) -> float:
    num = p_l * p.p_slip
    den = num + (1 - p_l) * (1 - p.p_guess)
    return num / den if den > 0 else p_l


def learning_transition(p_l_obs: float, p: BKTParams) -> float:
    return p_l_obs + (1 - p_l_obs) * p.p_transit


def bkt_update(p_l: float, correct: bool, p: BKTParams) -> float:
    obs = posterior_correct(p_l, p) if correct else posterior_wrong(p_l, p)
    return min(1.0, max(0.0, learning_transition(obs, p)))


def predict_correct(p_l: float, p: BKTParams) -> float:
    """P(next answer correct) = P(L)(1-S) + (1-P(L))G."""
    return p_l * (1 - p.p_slip) + (1 - p_l) * p.p_guess


# Fixed prototype parameters: harder concepts get a lower prior and learn rate.
DEFAULT_PARAMS: dict[str, BKTParams] = {
    "integer_arithmetic": BKTParams(p_init=0.6, p_transit=0.15, p_slip=0.1, p_guess=0.2),
    "equality_preservation": BKTParams(p_init=0.4, p_transit=0.12, p_slip=0.1, p_guess=0.2),
    "inverse_operations": BKTParams(p_init=0.4, p_transit=0.12, p_slip=0.1, p_guess=0.2),
    "transformation_order": BKTParams(p_init=0.25, p_transit=0.1, p_slip=0.1, p_guess=0.2),
    "distributive_property": BKTParams(p_init=0.25, p_transit=0.1, p_slip=0.1, p_guess=0.15),
}


class BKTTracker:
    name = "bkt"

    def __init__(self, params: dict[str, BKTParams] | None = None, default: BKTParams | None = None) -> None:
        self.params = dict(DEFAULT_PARAMS if params is None else params)
        self.default = default or BKTParams()

    def params_for(self, concept_id: str) -> BKTParams:
        return self.params.get(concept_id, self.default)

    def initial(self, concept_id: str) -> float:
        return self.params_for(concept_id).p_init

    def update(self, concept_id: str, prior: float, correct: bool) -> float:
        return bkt_update(prior, correct, self.params_for(concept_id))
