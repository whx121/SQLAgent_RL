"""VS Code entry point: collect compact-index DeepSeek train traces only.

Fill queryforge_v2/local_settings.py first, then run this file directly.
It intentionally has no command-line configuration so it cannot overwrite the
full-schema Teacher trace by accident.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_teacher_rollouts import main


if __name__ == "__main__":
    sys.argv = [
        sys.argv[0], "--split", "train", "--temperature", "0.2", "--schema-mode", "compact-index",
        "--output", str(ROOT / "artifacts/traces/compact_index/deepseek_teacher_train.jsonl"),
        "--report", str(ROOT / "artifacts/reports/compact_index_teacher_train_summary.json"),
    ]
    main()
