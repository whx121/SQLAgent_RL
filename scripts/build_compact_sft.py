"""VS Code entry point: replay only compact Teacher traces into compact SFT."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from build_sft_records import main


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--schema-mode", "compact-index",
        "--traces", str(ROOT / "artifacts/traces/compact_index/deepseek_teacher_train.jsonl"),
        "--output", str(ROOT / "artifacts/sft/northwind_v4_compact_index_train_t02.jsonl"),
    ]
    main()
