"""Optional Gemini-powered plain-English market briefing with strict guardrails and offline fallback."""
from __future__ import annotations

import json
import os
import re

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "You are a financial educator explaining quantitative stock model metrics to beginners in plain English. "
    "Use ONLY the numbers and facts supplied in the JSON payload. Never invent price targets, earnings figures, "
    "or external news. Never give buy, sell, or hold commands, and never promise returns. Stay strictly educational."
)

BANNED_PATTERNS = [
    r"\bguaranteed\b",
    r"\bsure\s+thing\b",
    r"\bstrong\s+buy\b",
    r"\bstrong\s+sell\b",
    r"\bbuy\s+now\b",
    r"\bsell\s+now\b",
    r"\bdefinitely\s+(buy|sell|go\s+up|go\s+down)\b",
    r"\brisk[- ]free\b",
    r"\bcan'?t\s+lose\b",
    r"\bget\s+rich\b",
    r"\ball\s+in\b",
]


class MarketBriefing(BaseModel):
    headline: str = Field(description="1 short sentence summarizing direction and edge strength")
    plain_english_summary: str = Field(description="2 to 3 beginner-friendly sentences using ONLY provided numbers")
    bull_points: list[str] = Field(description="Up to 3 short drivers leaning UP")
    risk_warnings: list[str] = Field(description="Up to 3 short cautions including volatility and model accuracy")
    what_to_check_next: list[str] = Field(description="Up to 3 non-advisory items like earnings, sector news, or holding period")
    edge_label: str = Field(description='Signal strength label: "Weak", "Mild", or "Notable"')


def passes_guardrails(briefing: MarketBriefing) -> tuple[bool, list[str]]:
    """Scan all text fields of a MarketBriefing for banned advice or hype language."""
    texts = [
        briefing.headline,
        briefing.plain_english_summary,
        *briefing.bull_points,
        *briefing.risk_warnings,
        *briefing.what_to_check_next,
        briefing.edge_label,
    ]
    combined = "\n".join(str(t) for t in texts)
    hits: list[str] = []
    for pattern in BANNED_PATTERNS:
        for match in re.finditer(pattern, combined, flags=re.IGNORECASE):
            hits.append(match.group(0))
    seen: set[str] = set()
    unique_hits = [h for h in hits if not (h.lower() in seen or seen.add(h.lower()))]
    if unique_hits:
        return False, unique_hits
    return True, []


def build_fallback_briefing(summary: dict, ticker: str, reason: str) -> dict:
    """Convert deterministic beginner summary metrics into a structured MarketBriefing fallback."""
    ticker_label = str(ticker).strip() or "This stock"
    prob_up = float(summary.get("prob_up", 0.5))
    direction_label = str(summary.get("direction_label", "No clear edge (coin-flip zone)"))
    edge_strength = str(summary.get("edge_strength", "Weak"))
    edge_label = edge_strength if edge_strength in {"Weak", "Mild", "Notable"} else "Weak"
    sym = str(summary.get("currency_symbol", "$"))
    base_amt = float(summary.get("base_amount", 10000.0))
    ann_vol = float(summary.get("annualized_vol", 0.0))
    risk_level = str(summary.get("risk_level", "Moderate"))
    rough_pct = float(summary.get("rough_month_drop_pct", 0.0))
    rough_amt = float(summary.get("rough_month_loss_amt", 0.0))
    regime = str(summary.get("regime", "Sideways / Mixed"))
    regime_note = str(summary.get("regime_note", ""))
    honesty_note = str(summary.get("honesty_note", "This is educational research only, not investment advice."))
    drivers = list(summary.get("top_drivers") or [])

    headline = f"{ticker_label}: {direction_label} ({prob_up:.0%} estimated UP chance, {edge_label} edge)."
    plain_english_summary = (
        f"For the next trading session, the model estimates a {prob_up:.1%} chance that {ticker_label} closes higher, "
        f"indicating a {edge_label.lower()} signal ({direction_label.lower()}). "
        f"Annualized price swings sit near {ann_vol:.0%} ({risk_level.lower()} risk) inside a {regime} regime. "
        f"{honesty_note}"
    )

    bull_points = [
        f"{d['label']}: {d['analogy']}"
        for d in drivers
        if d.get("effect") == "pushes UP"
    ][:3]
    if not bull_points:
        bull_points = [
            f"Market regime context: {regime} — {regime_note}".strip(" —")
        ]

    risk_warnings = [
        (
            f"Risk level is {risk_level} ({ann_vol:.0%}/yr swings); a rough month has meant "
            f"~{sym}{rough_amt:,.0f} ({rough_pct:.1%}) on {sym}{base_amt:,.0f}."
        ),
        honesty_note,
    ]
    for d in drivers:
        if d.get("effect") == "pushes DOWN":
            risk_warnings.append(f"{d['label']} ({d['effect']}): {d['analogy']}")
    risk_warnings = risk_warnings[:3]

    what_to_check_next = [
        "Upcoming earnings dates, guidance changes, or major company announcements.",
        "Sector trends and broader market news that historical price patterns cannot see.",
        "Your own holding horizon and comfort with short-term price swings.",
    ][:3]

    briefing = MarketBriefing(
        headline=headline,
        plain_english_summary=plain_english_summary,
        bull_points=bull_points,
        risk_warnings=risk_warnings,
        what_to_check_next=what_to_check_next,
        edge_label=edge_label,
    )
    return {
        "source": "deterministic_fallback",
        "model": None,
        "reason": reason,
        "briefing": briefing.model_dump(),
        "guardrail_ok": True,
    }


def build_payload(ticker: str, as_of_date: str, summary: dict, res: dict) -> dict:
    """Pack only deterministic model and risk metrics into a JSON-serializable dict."""
    cal = res.get("calibration") or {}
    return {
        "ticker": str(ticker).strip() or "UNKNOWN",
        "as_of_date": str(as_of_date),
        "prob_up": float(summary.get("prob_up", 0.5)),
        "direction_label": str(summary.get("direction_label", "")),
        "edge_strength": str(summary.get("edge_strength", "Weak")),
        "risk_level": str(summary.get("risk_level", "")),
        "annualized_vol": float(summary.get("annualized_vol", 0.0)),
        "rough_month_drop_pct": float(summary.get("rough_month_drop_pct", 0.0)),
        "rough_month_loss_amt": float(summary.get("rough_month_loss_amt", 0.0)),
        "currency_symbol": str(summary.get("currency_symbol", "$")),
        "regime": str(summary.get("regime", "")),
        "regime_note": str(summary.get("regime_note", "")),
        "test_accuracy": float(res.get("direction", {}).get("Accuracy", 0.0)),
        "calibration_brier": cal.get("cal_test_brier"),
        "top_drivers": list(summary.get("top_drivers") or []),
    }


def generate_ai_briefing(
    ticker: str,
    as_of_date: str,
    summary: dict,
    res: dict,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    client=None,
) -> dict:
    """Generate a structured plain-English briefing via Gemini with deterministic fallback."""
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if client is None and not resolved_key:
        return build_fallback_briefing(summary, ticker, "No GEMINI_API_KEY set")

    local_client = False
    if client is None:
        client = genai.Client(api_key=resolved_key)
        local_client = True

    try:
        payload = build_payload(ticker, as_of_date, summary, res)
        response = client.models.generate_content(
            model=model,
            contents=json.dumps(payload),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=MarketBriefing,
                max_output_tokens=1024,
            ),
        )
        raw_text = getattr(response, "text", None)
        if not raw_text or not str(raw_text).strip():
            raise ValueError("Empty response from Gemini")

        briefing = MarketBriefing.model_validate_json(raw_text)
        briefing = briefing.model_copy(
            update={
                "bull_points": list(briefing.bull_points)[:3],
                "risk_warnings": list(briefing.risk_warnings)[:3],
                "what_to_check_next": list(briefing.what_to_check_next)[:3],
            }
        )
        ok, hits = passes_guardrails(briefing)
        if not ok:
            return build_fallback_briefing(
                summary, ticker, f"Guardrail blocked: {', '.join(hits)}"
            )

        return {
            "source": "gemini",
            "model": model,
            "reason": None,
            "briefing": briefing.model_dump(),
            "guardrail_ok": True,
        }
    except Exception as exc:
        return build_fallback_briefing(summary, ticker, f"{type(exc).__name__}: {exc}")
    finally:
        if local_client and client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
