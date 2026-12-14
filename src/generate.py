"""Reply drafting. LLM is optional; extractive precedent is the zero-token default."""
from __future__ import annotations

import os
import re

SYSTEM = (
    "You are a Spotify support agent drafting a public tweet reply. "
    "Ground every suggested action in the retrieved historical replies. "
    "Match the brand: brief, friendly, specific. Do not invent policy. "
    "Do not ask for passwords. Do not include agent initials. "
    "Redact any leftover @handles as @user."
)


def _strip_agent_tag(text: str) -> str:
    return re.sub(r"\s+/[A-Z]{1,3}\s*$", "", text).strip()


def extractive_reply(retrieved: list[dict]) -> str:
    if not retrieved:
        return (
            "Thanks for the details — could you share the device, OS, and Spotify "
            "app version so we can point you at the right next step?"
        )
    # Prefer a non-DM precedent when one exists in the top-k.
    ranked = sorted(retrieved, key=lambda r: (r.get("is_dm", False), -r.get("score", 0)))
    return _strip_agent_tag(ranked[0]["agent_reply"])


def _prompt(intent: str, customer_text: str, retrieved: list[dict]) -> str:
    examples = "\n".join(
        f"- Similar: {r['customer_text'][:240]}\n  Reply: {r['agent_reply'][:240]}"
        for r in retrieved[:3]
    )
    return (
        f"Intent: {intent}\n\nPrecedents:\n{examples}\n\n"
        f"Customer: {customer_text}\n\nDraft a tweet-length reply."
    )


def llm_reply(intent: str, customer_text: str, retrieved: list[dict]) -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    prompt = _prompt(intent, customer_text, retrieved)
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            import config

            client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
            resp = client.messages.create(
                model=config.QUALITY_MODEL,
                max_tokens=config.MAX_REPLY_TOKENS,
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in resp.content if b.type == "text").strip()
        except Exception as exc:
            print(f"[generate] anthropic failed ({exc}); extractive fallback")
            return None
    try:
        from openai import OpenAI
        import config

        client = OpenAI()
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=config.MAX_REPLY_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        print(f"[generate] openai failed ({exc}); extractive fallback")
        return None


def draft_reply(intent: str, customer_text: str, retrieved: list[dict], mock: bool = True) -> tuple[str, str]:
    extractive = extractive_reply(retrieved)
    if mock:
        return extractive, "extractive_rag"
    llm = llm_reply(intent, customer_text, retrieved)
    if llm:
        return llm, "llm_grounded"
    return extractive, "extractive_rag"
