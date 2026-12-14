"""Optional Ollama critic for interpreting a completed experiment."""

from __future__ import annotations

import json
from typing import Any


def parse_critic_response(content: str) -> dict[str, Any] | None:
    """Parse and validate the critic's small JSON response."""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(content[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None
    summary = payload.get("summary")
    risks = payload.get("risks")
    recommendations = payload.get("recommendations")
    if not isinstance(summary, str) or not isinstance(risks, list) or not isinstance(recommendations, list):
        return None
    if not all(isinstance(item, str) for item in risks + recommendations):
        return None
    return {"summary": summary, "risks": risks, "recommendations": recommendations}


def run_llm_critic(
    model_name: str,
    metrics: dict[str, float],
    diagnostics: dict[str, Any],
    profile: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    """Ask Ollama for interpretation; return a structured fallback on failure."""
    prompt = (
        "You are a cautious data science review specialist. Review this completed "
        "binary-classification experiment. Return JSON only with exactly these keys: "
        "summary (string), risks (array of strings), recommendations (array of strings). "
        "Do not invent metrics. Do not change the programmatic verdict.\n"
        f"Metrics: {json.dumps(metrics, default=str)}\n"
        f"Diagnostics: {json.dumps(diagnostics, default=str)}\n"
        f"Dataset profile: {json.dumps(profile, default=str)}\n"
        f"Model selection: {json.dumps(selection, default=str)}"
    )
    try:
        from langchain_ollama import ChatOllama

        response = ChatOllama(model=model_name, temperature=0).invoke(prompt)
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = parse_critic_response(content)
        if parsed is None:
            return {"status": "unavailable", "message": "Ollama returned invalid critic JSON"}
        return {"status": "available", "model": model_name, **parsed}
    except Exception as exc:  # Optional specialist must not break deterministic evaluation.
        return {"status": "unavailable", "message": f"Ollama critic unavailable: {type(exc).__name__}"}
