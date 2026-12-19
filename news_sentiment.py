"""Recent ticker headline fetching, Gemini/keyword sentiment classification, and signal conflict checks."""
from __future__ import annotations

import json
import os
import re

import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "You are a financial educator classifying supplied stock news headlines for educational context only. "
    "Classify ONLY the supplied headlines, never invent outside facts or price targets, never give buy/sell advice, "
    "and keep each one_line_impact short and neutral."
)

POS_WORDS = {
    "beat", "beats", "surge", "surges", "surged", "growth", "upgrade", "upgrades", "upgraded",
    "profit", "profits", "record", "rally", "rallies", "rallied", "strong", "gain", "gains",
    "launch", "launches", "launched", "win", "wins", "won", "raise", "raises", "raised",
}
NEG_WORDS = {
    "miss", "misses", "missed", "drop", "drops", "dropped", "fall", "falls", "fell",
    "downgrade", "downgrades", "downgraded", "loss", "losses", "lawsuit", "lawsuits",
    "cut", "cuts", "weak", "probe", "probes", "slump", "slumps", "risk", "risks",
    "warn", "warns", "warned", "decline", "declines", "declined",
}
VALID_SENTIMENTS = {"positive", "neutral", "negative"}
VALID_EVENTS = {"earnings", "regulatory", "macro", "product", "analyst", "other"}


class HeadlineSentiment(BaseModel):
    index: int = Field(description="Zero-based index of the headline")
    sentiment: str = Field(description='Sentiment label: "positive", "neutral", or "negative"')
    event_type: str = Field(
        description='Category: "earnings", "regulatory", "macro", "product", "analyst", or "other"'
    )
    one_line_impact: str = Field(description="Short neutral 1-line summary of the headline context")


class NewsSentimentReport(BaseModel):
    items: list[HeadlineSentiment] = Field(description="Classification for each supplied headline")
    overall_summary: str = Field(description="Concise 1 to 2 sentence neutral summary of recent news")


def parse_yfinance_news(raw_items: list, limit: int = 8) -> list[dict]:
    """Extract clean story dicts from yfinance's nested news schema."""
    cleaned: list[dict] = []
    for raw in raw_items or []:
        if not isinstance(raw, dict):
            continue
        content = raw.get("content") if isinstance(raw.get("content"), dict) else raw
        if content.get("contentType", "STORY") != "STORY":
            continue
        title = str(content.get("title") or "").strip()
        if not title:
            continue
        summary = str(content.get("summary") or "").strip()[:240]
        canonical = content.get("canonicalUrl")
        raw_url = canonical.get("url") if isinstance(canonical, dict) else content.get("link")
        url = str(raw_url).strip() if raw_url else ""
        pub_raw = str(content.get("pubDate") or "").strip()
        pub_date = pub_raw.split("T")[0] if pub_raw else ""
        provider = content.get("provider")
        if isinstance(provider, dict):
            publisher = str(provider.get("displayName") or "").strip() or "Yahoo Finance"
        elif isinstance(provider, str) and provider.strip():
            publisher = provider.strip()
        else:
            publisher = "Yahoo Finance"
        cleaned.append(
            {
                "title": title,
                "summary": summary,
                "url": url,
                "pub_date": pub_date,
                "publisher": publisher,
            }
        )
        if len(cleaned) >= limit:
            break
    return cleaned


def fetch_ticker_news(ticker: str, limit: int = 8) -> tuple[list[dict], str | None]:
    """Fetch recent ticker news from Yahoo Finance with graceful error handling."""
    if not str(ticker).strip():
        return [], "No ticker symbol provided for news lookup."
    try:
        raw = yf.Ticker(ticker).news or []
        return parse_yfinance_news(raw, limit=limit), None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def aggregate_sentiment(items: list[dict]) -> dict:
    """Compute average sentiment score in [-1.0, 1.0], label, and counts."""
    counts = {"positive": 0, "neutral": 0, "negative": 0}
    score_sum = 0
    for item in items:
        s = str(item.get("sentiment", "neutral")).lower().strip()
        if s not in counts:
            s = "neutral"
        counts[s] += 1
        if s == "positive":
            score_sum += 1
        elif s == "negative":
            score_sum -= 1
    n = len(items)
    avg_score = float(score_sum / n) if n > 0 else 0.0
    if avg_score >= 0.25:
        label = "Positive"
    elif avg_score <= -0.25:
        label = "Negative"
    else:
        label = "Mixed / Neutral"
    return {
        "avg_score": avg_score,
        "label": label,
        "positive": counts["positive"],
        "neutral": counts["neutral"],
        "negative": counts["negative"],
    }


def score_headlines_fallback(headlines: list[dict], reason: str) -> dict:
    """Deterministic keyword-based sentiment scoring fallback."""
    scored_items: list[dict] = []
    for h in headlines:
        text = f"{h.get('title', '')} {h.get('summary', '')}".lower()
        tokens = re.findall(r"[a-z]+", text)
        pos_hits = sum(1 for tok in tokens if tok in POS_WORDS)
        neg_hits = sum(1 for tok in tokens if tok in NEG_WORDS)
        if pos_hits > neg_hits:
            sentiment = "positive"
        elif neg_hits > pos_hits:
            sentiment = "negative"
        else:
            sentiment = "neutral"
        impact = str(h.get("summary") or "").strip() or f"Keyword scan labeled this headline {sentiment}."
        scored_items.append(
            {
                **h,
                "sentiment": sentiment,
                "event_type": "other",
                "one_line_impact": impact[:160],
            }
        )
    agg = aggregate_sentiment(scored_items)
    return {
        "source": "keyword_fallback",
        "model": None,
        "reason": reason,
        "overall_summary": (
            f"Keyword fallback across {len(scored_items)} headlines: {agg['positive']} positive, "
            f"{agg['neutral']} neutral, {agg['negative']} negative ({agg['label']})."
        ),
        "items": scored_items,
        "aggregate": agg,
    }


def detect_signal_conflict(prob_up: float, avg_sentiment: float, n_headlines: int) -> dict:
    """Compare price-model direction bias against recent headline sentiment."""
    if n_headlines == 0:
        return {
            "status": "No News",
            "severity": "info",
            "message": "No recent headlines available to cross-check the price model.",
        }
    if prob_up > 0.55 and avg_sentiment <= -0.25:
        return {
            "status": "Conflict",
            "severity": "warning",
            "message": "Price model leans UP, but recent news tilts negative — treat the technical signal cautiously.",
        }
    if prob_up < 0.45 and avg_sentiment >= 0.25:
        return {
            "status": "Conflict",
            "severity": "warning",
            "message": "Price model leans DOWN, but recent news tilts positive — headlines may be shifting momentum.",
        }
    if (prob_up > 0.55 and avg_sentiment >= 0.25) or (prob_up < 0.45 and avg_sentiment <= -0.25):
        direction = "UP" if prob_up > 0.55 else "DOWN"
        news_dir = "positive" if avg_sentiment >= 0.25 else "negative"
        return {
            "status": "Aligned",
            "severity": "success",
            "message": f"Price model ({direction}) and recent news ({news_dir}) point in the same direction.",
        }
    return {
        "status": "Neutral / Mixed",
        "severity": "info",
        "message": "Neither the price model nor recent headlines show a strong opposing signal.",
    }


def analyze_news_sentiment(
    headlines: list[dict],
    ticker: str,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    client=None,
) -> dict:
    """Classify headlines via Gemini structured output with keyword fallback."""
    if not headlines:
        return {
            "source": "no_news",
            "model": None,
            "reason": "No headlines supplied",
            "overall_summary": "No recent headlines were available to analyze.",
            "items": [],
            "aggregate": aggregate_sentiment([]),
        }

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if client is None and not resolved_key:
        return score_headlines_fallback(headlines, "No GEMINI_API_KEY set")

    local_client = False
    if client is None:
        client = genai.Client(api_key=resolved_key)
        local_client = True

    try:
        compact_items = [
            {
                "index": idx,
                "title": h.get("title", ""),
                "summary": h.get("summary", ""),
                "pub_date": h.get("pub_date", ""),
            }
            for idx, h in enumerate(headlines)
        ]
        response = client.models.generate_content(
            model=model,
            contents=json.dumps({"ticker": ticker, "headlines": compact_items}),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=NewsSentimentReport,
                max_output_tokens=2048,
            ),
        )
        raw_text = getattr(response, "text", None)
        if not raw_text or not str(raw_text).strip():
            raise ValueError("Empty response from Gemini")

        report = NewsSentimentReport.model_validate_json(raw_text)
        by_index = {item.index: item for item in report.items}
        merged_items: list[dict] = []
        for idx, h in enumerate(headlines):
            cls_item = by_index.get(idx)
            if cls_item is not None:
                raw_sent = cls_item.sentiment.lower().strip()
                sentiment = raw_sent if raw_sent in VALID_SENTIMENTS else "neutral"
                raw_evt = cls_item.event_type.lower().strip()
                event_type = raw_evt if raw_evt in VALID_EVENTS else "other"
                impact = cls_item.one_line_impact.strip()
            else:
                sentiment = "neutral"
                event_type = "other"
                impact = ""
            merged_items.append(
                {
                    **h,
                    "sentiment": sentiment,
                    "event_type": event_type,
                    "one_line_impact": impact,
                }
            )
        agg = aggregate_sentiment(merged_items)
        return {
            "source": "gemini",
            "model": model,
            "reason": None,
            "overall_summary": report.overall_summary.strip(),
            "items": merged_items,
            "aggregate": agg,
        }
    except Exception as exc:
        return score_headlines_fallback(headlines, f"{type(exc).__name__}: {exc}")
    finally:
        if local_client and client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
