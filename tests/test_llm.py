import json
import os
from fractions import Fraction

import pytest

from adaptive_tutor.analysis.math_verifier import parse_equation
from adaptive_tutor.analysis.response_analyzer import Correctness
from adaptive_tutor.llm.generator import TutorGenerator, fallback_message
from adaptive_tutor.llm.ollama_client import OllamaProvider
from adaptive_tutor.llm.provider import LLMRequest, LLMUnavailableError, MockProvider
from adaptive_tutor.llm.validator import ResponseValidator, check_math_claims, reveals_solution
from adaptive_tutor.pedagogy.actions import ActionDecision, PedagogicalAction as A


def decision(action=A.GUIDED_HINT, reveal=False):
    return ActionDecision(action=action, reason="r", target_concept="inverse_operations", support_level="medium",
                          reveal_answer_allowed=reveal)


ANCHORS = [parse_equation("3x + 5 = 20")]


def out(msg, action="GUIDED_HINT", reveals=False):
    return json.dumps({"message": msg, "action": action, "target_concept": None, "reveals_final_answer": reveals})


def test_valid_structured_output():
    o = ResponseValidator().validate_tutor_output(out("What operation would remove +5 from both sides?"), decision(),
                                                  Correctness.INCORRECT, ANCHORS, Fraction(5))
    assert o.valid and o.message.startswith("What")


def test_malformed_json_rejected():
    o = ResponseValidator().validate_tutor_output('{"message": "x', decision(), Correctness.INCORRECT, ANCHORS, Fraction(5))
    assert not o.valid and o.violations == ["malformed_json"]


def test_json_inside_prose_is_accepted():
    raw = "Sure! " + out("Which operation removes +5?") + " Hope it helps."
    assert ResponseValidator().validate_tutor_output(raw, decision(), Correctness.INCORRECT, ANCHORS, Fraction(5)).valid


@pytest.mark.parametrize("msg,action,violation", [
    ("The answer is x = 5.", "GUIDED_HINT", "reveals_answer"),
    ("Great job, that's correct!", "GUIDED_HINT", "contradiction: praises an incorrect response"),
    ("Subtract 5: 3x = 25.", "GUIDED_HINT", "invalid_math"),
    ("Note that 20 - 5 = 16.", "GUIDED_HINT", "invalid_math"),
    ("Think about it.", "WORKED_EXAMPLE", "action_mismatch: WORKED_EXAMPLE != GUIDED_HINT"),
])
def test_policy_breaking_outputs_rejected(msg, action, violation):
    o = ResponseValidator().validate_tutor_output(out(msg, action), decision(), Correctness.INCORRECT, ANCHORS, Fraction(5))
    assert not o.valid and violation in o.violations


def test_math_claim_checker():
    assert check_math_claims("From 3x + 5 = 20 we get 3x = 15.", ANCHORS) == []
    assert check_math_claims("From 3x + 5 = 20 we get x + 5 = 20/3.", ANCHORS)
    assert check_math_claims("For example x + 3 = 5 has solution 2.", ANCHORS) == []  # free-standing example
    assert reveals_solution("so x = 5", Fraction(5)) and not reveals_solution("so 3x = 15", Fraction(5))


def test_mock_provider_modes():
    req = LLMRequest(system="s", user="u", mock_reference={"message": "hi", "action": "GUIDED_HINT"})
    assert json.loads(MockProvider().generate(req).text)["message"] == "hi"
    with pytest.raises(Exception):
        MockProvider(mode="timeout").generate(req)
    with pytest.raises(LLMUnavailableError):
        MockProvider(mode="unavailable").generate(req)


def test_ollama_unreachable_raises_unavailable():
    p = OllamaProvider(model="none", base_url="http://127.0.0.1:9", timeout_s=1)
    assert not p.is_available()
    with pytest.raises(LLMUnavailableError):
        p.generate(LLMRequest(system="s", user="u"))


@pytest.mark.parametrize("mode", ["malformed", "timeout", "unavailable"])
def test_generator_falls_back(agent, mode):
    agent.generator = TutorGenerator(MockProvider(mode=mode))
    agent.create_student("s", mastery={"inverse_operations": 0.25})
    r = agent.process_interaction("s", "task_08", "I divide by 3 first")
    assert r["generation"]["source"] == "fallback"
    assert r["tutor_message"] == "You will divide by 3 later. First, what operation would remove +5 from both sides?"


def test_generator_rejects_answer_leak_and_uses_fallback(agent):
    leak = MockProvider(transform=lambda ref: {**ref, "message": "Just write x = 5."})
    agent.generator = TutorGenerator(leak)
    agent.create_student("s")
    r = agent.process_interaction("s", "task_08", "help")
    assert r["generation"]["source"] == "fallback" and "reveals_answer" in r["generation"]["violations"]
    assert "x = 5" not in r["tutor_message"]


def test_fallback_templates_pass_validator(agent):
    """Every deterministic template must itself satisfy the validator."""
    agent.create_student("s", mastery={"inverse_operations": 0.1, "integer_arithmetic": 0.1})
    for msg in ["I divide by 3 first", "help", "x + 5 = 20/3", "8x = 20", "x + 5 = 20/3", "show me an example", "why?",
                "banana", "3x + 10 = 25", "3x = 15", "x = 5"]:
        r = agent.process_interaction("s", "task_08", msg)
        assert r["generation"]["violations"] == [], (msg, r["generation"])


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("ADAPTIVE_TUTOR_LIVE_TESTS") != "1", reason="live Ollama test (set ADAPTIVE_TUTOR_LIVE_TESTS=1)")
def test_live_ollama_generation():
    from config.settings import get_settings

    s = get_settings().llm
    p = OllamaProvider(model=s.model, base_url=s.base_url, timeout_s=s.timeout_seconds)
    assert p.is_available(), "start Ollama and pull the configured model"
    r = p.generate(LLMRequest(system='Reply with JSON {"ok": true}', user="ping"))
    assert json.loads(r.text)
