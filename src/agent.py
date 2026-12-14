"""Orchestrator: classify → retrieve → escalate → draft."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import config
from src import escalate as esc
from src.classifier import TrainedClassifier, load as load_clf
from src.generate import draft_reply
from src.retrieval import RetrievalIndex, load_index


@dataclass
class AgentResult:
    message: str
    intent: str
    confidence: float
    retrieved: list = field(default_factory=list)
    draft_reply: str = ""
    draft_method: str = ""
    escalate: bool = False
    reason: str = ""
    policy: str = ""
    latency_ms: float = 0.0


class SupportAgent:
    def __init__(
        self,
        clf: TrainedClassifier | None = None,
        index: RetrievalIndex | None = None,
        mock_llm: bool = True,
    ):
        self.clf = clf or load_clf(config.CLF_PATH)
        self.index = index or load_index(config.INDEX_PATH)
        self.mock_llm = mock_llm

    def handle(self, message: str, top_k: int | None = None) -> AgentResult:
        t0 = time.perf_counter()
        preds, confs, _ = self.clf.predict([message])
        intent, conf = preds[0], float(confs[0])
        retrieved = self.index.query(message, top_k=top_k or config.TOP_K)
        decision = esc.decide(intent, conf, message)
        draft, method = draft_reply(intent, message, retrieved, mock=self.mock_llm)
        return AgentResult(
            message=message,
            intent=intent,
            confidence=conf,
            retrieved=retrieved,
            draft_reply=draft,
            draft_method=method,
            escalate=decision.escalate,
            reason=decision.reason,
            policy=decision.policy,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


def main():
    parser = argparse.ArgumentParser(description="SpotifyCares support triage copilot")
    parser.add_argument("message", nargs="?", help="customer message")
    parser.add_argument("--llm", action="store_true", help="use LLM drafting if a key is set")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()
    if not Path(config.CLF_PATH).exists():
        raise SystemExit("Models missing. Run: python scripts/prepare_data.py")
    agent = SupportAgent(mock_llm=not args.llm)
    text = args.message or input("customer> ")
    result = agent.handle(text)
    payload = asdict(result)
    if args.pretty:
        print(f"intent     {result.intent}  ({result.confidence:.2f})")
        print(f"policy     {result.policy}")
        print(f"reason     {result.reason}")
        print(f"draft[{result.draft_method}]\n{result.draft_reply}")
        print(f"latency    {result.latency_ms:.0f} ms")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
