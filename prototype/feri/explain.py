"""Caregiver-facing explanation layer.

Turns a predicted state + confidence into a short, calm, caregiver-friendly suggestion. Per
the paper's §10 clinical-safety constraints this is framed strictly as *decision support*:
it surfaces uncertainty, never gives a medical diagnosis, and always defers to the caregiver.

Real path:   an Anthropic LLM via LangChain (``langchain_anthropic.ChatAnthropic``), or the
             ``anthropic`` SDK directly, when ``ANTHROPIC_API_KEY`` is set.
Fallback:    a deterministic template — so the pipeline and tests run offline with no key.

Model is configurable via ``FERI_LLM_MODEL`` (default: a current Claude model). Any network or
auth error falls back to the template, so an explanation is always returned.
"""
from __future__ import annotations

import os

# Suggested first actions per state (caregiver guidance, not medical advice).
_ACTIONS = {
    "hunger": "offer a feed",
    "pain": "check for sources of pain (nappy, clothing, temperature) and comfort your baby",
    "discomfort": "check the nappy, clothing, and room temperature",
    "sleepiness": "reduce stimulation and help your baby settle to sleep",
}

_SYSTEM = (
    "You are a calm, supportive assistant for parents of infants. You are a decision-support "
    "aid, NOT a medical device and NOT a diagnosis. Given a predicted infant need-state and a "
    "confidence level, write 2-3 short sentences that (1) state the likely need in plain, warm "
    "language, (2) suggest a reasonable first thing to try, and (3) explicitly acknowledge "
    "uncertainty and advise contacting a healthcare professional if the baby seems unwell or "
    "distress continues. Never claim certainty. Do not exceed 60 words."
)


def _template(state: str, confidence: float, probs: dict[str, float] | None) -> str:
    action = _ACTIONS.get(state, "comfort your baby")
    conf_word = "fairly confident" if confidence >= 0.66 else (
        "moderately confident" if confidence >= 0.45 else "not very confident")
    alt = ""
    if probs:
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) > 1 and ranked[1][1] >= 0.2:
            alt = f" It could also be {ranked[1][0]}."
    return (
        f"Your baby most likely needs: {state} (I'm {conf_word}, ~{confidence:.0%}).{alt} "
        f"You could try to {action}. This is only a suggestion, not a diagnosis — "
        f"if your baby seems unwell or keeps crying, please contact a healthcare professional."
    )


def _prompt(state: str, confidence: float, probs: dict[str, float] | None) -> str:
    dist = ""
    if probs:
        dist = " Full distribution: " + ", ".join(f"{k}={v:.0%}" for k, v in probs.items()) + "."
    return f"Predicted need-state: {state}. Confidence: {confidence:.0%}.{dist}"


def _llm_langchain(state, confidence, probs, model) -> str | None:
    try:
        from langchain_anthropic import ChatAnthropic
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = ChatAnthropic(model=model, temperature=0.3, max_tokens=160, timeout=20)
        resp = llm.invoke([SystemMessage(content=_SYSTEM),
                           HumanMessage(content=_prompt(state, confidence, probs))])
        text = (resp.content if isinstance(resp.content, str)
                else "".join(getattr(b, "text", "") for b in resp.content)).strip()
        return text or None
    except Exception:
        return None


def _llm_anthropic(state, confidence, probs, model) -> str | None:
    try:
        import anthropic
        client = anthropic.Anthropic(timeout=20)
        msg = client.messages.create(
            model=model, max_tokens=160, system=_SYSTEM,
            messages=[{"role": "user", "content": _prompt(state, confidence, probs)}])
        return "".join(getattr(b, "text", "") for b in msg.content).strip() or None
    except Exception:
        return None


def caregiver_explanation(state: str, confidence: float,
                          probs: dict[str, float] | None = None,
                          use_llm: bool = True) -> str:
    """Return a caregiver-friendly explanation string (LLM if available, else template)."""
    model = os.environ.get("FERI_LLM_MODEL", "claude-sonnet-5")
    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        for backend in (_llm_langchain, _llm_anthropic):
            text = backend(state, confidence, probs, model)
            if text:
                return text
    return _template(state, confidence, probs)
