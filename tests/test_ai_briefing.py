from types import SimpleNamespace
import json
import pytest

from ai_briefing import DEFAULT_MODEL, generate_ai_briefing


def _sample_summary_and_res():
    summary = {
        "currency_symbol": "$",
        "base_amount": 10000.0,
        "prob_up": 0.58,
        "direction_label": "Slight upward lean",
        "edge_strength": "Mild",
        "annualized_vol": 0.24,
        "rough_month_drop_pct": -0.075,
        "rough_month_loss_amt": 750.0,
        "risk_level": "Moderate",
        "regime": "Low-Vol Uptrend",
        "regime_note": "Price sits above its 50-day and 200-day averages with calmer daily swings than usual.",
        "top_drivers": [
            {
                "feature": "ret_5",
                "label": "1-Week Return",
                "analogy": "Roughly one trading week of price change, showing short-term momentum.",
                "value": 0.02,
                "shap_value": 0.14,
                "effect": "pushes UP",
            }
        ],
        "honesty_note": "On untouched past test days this model was correct 53.0% of the time versus a 50.0% coin flip; this is educational research only, not investment advice.",
    }
    res = {
        "direction": {"Accuracy": 0.53},
        "calibration": {"cal_test_brier": 0.245},
    }
    return summary, res


class _FakeModels:
    def __init__(self, response_text=None, error=None):
        self._response_text = response_text
        self._error = error

    def generate_content(self, **kwargs):
        if self._error is not None:
            raise self._error
        return SimpleNamespace(text=self._response_text)


class _FakeClient:
    def __init__(self, response_text=None, error=None):
        self.models = _FakeModels(response_text=response_text, error=error)


def test_missing_key_falls_back(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    summary, res = _sample_summary_and_res()
    out = generate_ai_briefing("AAPL", "2025-12-31", summary, res, api_key=None, client=None)
    assert out["source"] == "deterministic_fallback"
    assert out["model"] is None
    assert out["guardrail_ok"] is True
    assert out["briefing"]["headline"]


def test_valid_gemini_json_passes():
    summary, res = _sample_summary_and_res()
    valid_payload = json.dumps(
        {
            "headline": "AAPL shows a mild 58% upward lean for the next session.",
            "plain_english_summary": (
                "The model estimates a 58.0% probability of a higher close with a mild edge. "
                "Annualized volatility is moderate at 24% inside a low-vol uptrend. "
                "Test accuracy is 53.0%, only slightly above a coin flip."
            ),
            "bull_points": ["1-Week Return is positive and pushes the forecast UP."],
            "risk_warnings": ["Moderate 24% annualized volatility can still cause rough months."],
            "what_to_check_next": ["Upcoming earnings dates and sector news."],
            "edge_label": "Mild",
        }
    )
    out = generate_ai_briefing(
        "AAPL", "2025-12-31", summary, res, client=_FakeClient(response_text=valid_payload)
    )
    assert out["source"] == "gemini"
    assert out["model"] == DEFAULT_MODEL
    assert out["guardrail_ok"] is True
    assert out["briefing"]["edge_label"] == "Mild"


def test_guardrail_blocks_advice():
    summary, res = _sample_summary_and_res()
    unsafe_payload = json.dumps(
        {
            "headline": "AAPL is a strong buy right now!",
            "plain_english_summary": "This is a guaranteed profit setup with no downside.",
            "bull_points": ["Strong upward momentum."],
            "risk_warnings": ["Minimal caution needed."],
            "what_to_check_next": ["Check earnings."],
            "edge_label": "Mild",
        }
    )
    out = generate_ai_briefing(
        "AAPL", "2025-12-31", summary, res, client=_FakeClient(response_text=unsafe_payload)
    )
    assert out["source"] == "deterministic_fallback"
    assert "Guardrail blocked" in out["reason"]
    assert out["guardrail_ok"] is True


def test_api_error_falls_back():
    summary, res = _sample_summary_and_res()
    out = generate_ai_briefing(
        "AAPL",
        "2025-12-31",
        summary,
        res,
        client=_FakeClient(error=RuntimeError("429")),
    )
    assert out["source"] == "deterministic_fallback"
    assert "RuntimeError" in out["reason"]
    assert out["guardrail_ok"] is True


def test_malformed_json_falls_back():
    summary, res = _sample_summary_and_res()
    out = generate_ai_briefing(
        "AAPL",
        "2025-12-31",
        summary,
        res,
        client=_FakeClient(response_text="{not valid json"),
    )
    assert out["source"] == "deterministic_fallback"
    assert out["guardrail_ok"] is True
