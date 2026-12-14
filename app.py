"""Minimal Streamlit console for the SpotifyCares triage copilot."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

import config
from src.agent import SupportAgent

st.set_page_config(page_title="SpotifyCares triage copilot", page_icon="🎵", layout="wide")


@st.cache_resource
def load_agent():
    if not Path(config.CLF_PATH).exists():
        return None
    return SupportAgent(mock_llm=True)


st.title("SpotifyCares Support Triage Copilot")
st.caption(
    "Hybrid classify (MiniLM + logistic regression) + retrieval-grounded draft + "
    "auditable escalation. LLM drafting is optional; default draft is extractive RAG."
)

agent = load_agent()
if agent is None:
    st.error("Models not built yet. Run `python scripts/prepare_data.py` then restart.")
    st.stop()

examples = [
    "someone got into my account and wiped my playlists, I already reset the password",
    "Spotify keeps buffering every 10 seconds on wifi and then the app freezes",
    "I paid for Premium yesterday but I still get ads and can't skip",
    "please add a block-artist button — I keep getting recommended the same people",
    "Roku stick says my Spotify account is already in use when it isn't",
]

col_in, col_out = st.columns([1, 1.2])
with col_in:
    pick = st.selectbox("Try an example", ["(type your own)"] + examples)
    text = st.text_area(
        "Incoming customer tweet",
        value="" if pick.startswith("(") else pick,
        height=160,
    )
    go = st.button("Triage", type="primary")

if go and text.strip():
    result = agent.handle(text.strip())
    with col_out:
        c1, c2, c3 = st.columns(3)
        c1.metric("Intent", result.intent)
        c2.metric("Confidence", f"{result.confidence:.2f}")
        c3.metric("Policy", result.policy)
        if result.escalate:
            st.warning(result.reason)
        else:
            st.success(result.reason)
        st.subheader("Draft reply")
        st.write(result.draft_reply)
        st.caption(f"method: {result.draft_method} · {result.latency_ms:.0f} ms")
        st.subheader("Retrieved precedents")
        for i, r in enumerate(result.retrieved, 1):
            st.markdown(
                f"**{i}. {r['intent']}** · sim={r['score']:.2f}"
                f"{' · DM-redirect' if r['is_dm'] else ''}\n\n"
                f"Customer: {r['customer_text'][:240]}\n\n"
                f"Agent: {r['agent_reply'][:240]}"
            )
else:
    with col_out:
        st.info("Paste a customer message (or pick an example) and click Triage.")
