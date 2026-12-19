from types import SimpleNamespace
import json
import pytest

import news_sentiment as ns
from news_sentiment import (
    DEFAULT_MODEL,
    analyze_news_sentiment,
    detect_signal_conflict,
    fetch_ticker_news,
    parse_yfinance_news,
)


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


def test_parse_yfinance_news_nested_schema():
    raw = [
        {
            "id": "1",
            "content": {
                "contentType": "VIDEO",
                "title": "Should be skipped",
            },
        },
        {
            "id": "2",
            "content": {
                "contentType": "STORY",
                "title": "",
                "summary": "Missing title should be skipped",
            },
        },
        {
            "id": "3",
            "content": {
                "contentType": "STORY",
                "title": "Company beats quarterly estimates",
                "summary": "S" * 300,
                "pubDate": "2026-02-10T14:30:00Z",
                "canonicalUrl": {"url": "https://example.com/story-3"},
                "provider": {"displayName": "Reuters"},
            },
        },
    ]
    parsed = parse_yfinance_news(raw, limit=8)
    assert len(parsed) == 1
    item = parsed[0]
    assert item["title"] == "Company beats quarterly estimates"
    assert len(item["summary"]) == 240
    assert item["url"] == "https://example.com/story-3"
    assert item["pub_date"] == "2026-02-10"
    assert item["publisher"] == "Reuters"


def test_fetch_news_handles_error(monkeypatch):
    class _FailingTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def news(self):
            raise RuntimeError("429")

    monkeypatch.setattr(ns.yf, "Ticker", _FailingTicker)
    items, err = fetch_ticker_news("AAPL")
    assert items == []
    assert err is not None and "RuntimeError" in err and "429" in err


def test_missing_key_uses_keyword_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    headlines = [
        {"title": "Firm reports strong profit growth and record beat", "summary": "", "url": "", "pub_date": "2026-02-10", "publisher": "Reuters"},
        {"title": "Regulators open probe after earnings miss and guidance cut", "summary": "", "url": "", "pub_date": "2026-02-09", "publisher": "AP"},
    ]
    out = analyze_news_sentiment(headlines, "AAPL", api_key=None, client=None)
    assert out["source"] == "keyword_fallback"
    assert out["items"][0]["sentiment"] == "positive"
    assert out["items"][1]["sentiment"] == "negative"
    assert out["aggregate"]["positive"] == 1
    assert out["aggregate"]["negative"] == 1
    assert out["aggregate"]["avg_score"] == pytest.approx(0.0)


def test_valid_gemini_sentiment_json():
    headlines = [
        {"title": "Quarterly earnings beat expectations", "summary": "", "url": "https://example.com/1", "pub_date": "2026-02-10", "publisher": "Reuters"},
        {"title": "Analyst upgrades outlook on product launch", "summary": "", "url": "https://example.com/2", "pub_date": "2026-02-09", "publisher": "CNBC"},
        {"title": "Routine board meeting scheduled", "summary": "", "url": "https://example.com/3", "pub_date": "2026-02-08", "publisher": "WSJ"},
    ]
    mock_json = json.dumps(
        {
            "items": [
                {"index": 0, "sentiment": "positive", "event_type": "earnings", "one_line_impact": "Earnings exceeded consensus."},
                {"index": 1, "sentiment": "positive", "event_type": "analyst", "one_line_impact": "Analyst raised rating following product news."},
                {"index": 2, "sentiment": "neutral", "event_type": "other", "one_line_impact": "Routine governance update."},
            ],
            "overall_summary": "Recent headlines lean positive on earnings and product updates.",
        }
    )
    out = analyze_news_sentiment(
        headlines, "AAPL", client=_FakeClient(response_text=mock_json)
    )
    assert out["source"] == "gemini"
    assert out["model"] == DEFAULT_MODEL
    assert out["aggregate"]["positive"] == 2
    assert out["aggregate"]["neutral"] == 1
    assert out["aggregate"]["negative"] == 0
    assert out["aggregate"]["avg_score"] == pytest.approx(2 / 3)
    assert out["aggregate"]["label"] == "Positive"


def test_conflict_detector_cases():
    up_neg = detect_signal_conflict(0.60, -0.50, 4)
    assert up_neg["status"] == "Conflict" and up_neg["severity"] == "warning"

    down_pos = detect_signal_conflict(0.40, 0.50, 4)
    assert down_pos["status"] == "Conflict" and down_pos["severity"] == "warning"

    aligned = detect_signal_conflict(0.60, 0.50, 4)
    assert aligned["status"] == "Aligned" and aligned["severity"] == "success"

    neutral = detect_signal_conflict(0.50, 0.0, 4)
    assert neutral["status"] == "Neutral / Mixed" and neutral["severity"] == "info"

    no_news = detect_signal_conflict(0.60, 0.0, 0)
    assert no_news["status"] == "No News" and no_news["severity"] == "info"


def test_api_error_and_malformed_json_fallback():
    headlines = [
        {"title": "Company posts strong profit surge", "summary": "", "url": "", "pub_date": "2026-02-10", "publisher": "Reuters"}
    ]
    out_err = analyze_news_sentiment(
        headlines, "AAPL", client=_FakeClient(error=RuntimeError("429"))
    )
    assert out_err["source"] == "keyword_fallback"
    assert "RuntimeError" in out_err["reason"]
    assert out_err["items"][0]["sentiment"] == "positive"

    out_bad = analyze_news_sentiment(
        headlines, "AAPL", client=_FakeClient(response_text="{bad json")
    )
    assert out_bad["source"] == "keyword_fallback"
    assert out_bad["items"][0]["sentiment"] == "positive"
