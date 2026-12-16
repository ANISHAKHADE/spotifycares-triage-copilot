"""Write PROJECT_SNAPSHOT.md: the whole project (tree + every source/doc file) in ONE readable file.
Use it for interview prep, for a code-review agent, or to resume in a fresh chat. No data, no secrets, no binaries."""
from __future__ import annotations

import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", "data", "deploy", "logs", ".cache", "judge_batches", "label_batches"}
EXT = {".py": "python", ".md": "markdown", ".txt": "text", ".json": "json", ".toml": "toml", ".yml": "yaml", ".yaml": "yaml"}
NAMES = {"Dockerfile": "dockerfile", "Procfile": "text"}
MAX = 60_000


def keep(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    return (p.is_file() and not (SKIP_DIRS & set(rel.parts)) and p.name not in {".env", "PROJECT_SNAPSHOT.md"}
            and (p.suffix in EXT or p.name in NAMES) and not (rel.parts[:2] == ("eval", "results") and p.suffix == ".json"))


def main():
    files = sorted((p for p in ROOT.rglob("*") if keep(p)), key=lambda p: (len(p.relative_to(ROOT).parts) > 1, str(p.relative_to(ROOT)).lower()))
    out = [f"# PROJECT SNAPSHOT\n_generated {time.strftime('%Y-%m-%d %H:%M')} | {len(files)} files | data/, deploy/, .env, binaries and results JSON excluded_\n", "## Tree\n```"]
    out += [str(p.relative_to(ROOT)).replace("\\", "/") for p in files] + ["```\n", "## Files\n| file | lines | bytes |", "|---|---|---|"]
    body = []
    for p in files:
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        raw = p.read_bytes()
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
        out.append(f"| {rel} | {text.count(chr(10)) + 1} | {len(raw)} |")
        if len(raw) > MAX:
            text = text[:MAX] + f"\n... [truncated, file is {len(raw)} bytes]"
        fence = "`" * max(3, max((len(m) for m in re.findall(r"`+", text)), default=0) + 1)
        body += [f"\n---\n### `{rel}`\n{fence}{EXT.get(p.suffix, NAMES.get(p.name, ''))}", text.rstrip(), fence]
    (ROOT / "PROJECT_SNAPSHOT.md").write_text("\n".join(out + body) + "\n", encoding="utf-8")
    size = (ROOT / "PROJECT_SNAPSHOT.md").stat().st_size
    print(f"wrote PROJECT_SNAPSHOT.md: {len(files)} files, {size / 1000:.0f} KB (~{size // 4000}k tokens)")


if __name__ == "__main__":
    main()
