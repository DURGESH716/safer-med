"""
Prepare per-study outputs and results for public release.

MIMIC-CXR (PhysioNet Credentialed Health Data License) forbids redistributing report text.
Model outputs can quote it (free-text REASON fields), and benchmark files contain it. This
module copies a results tree while:

* dropping benchmark files and anything under ``datasets/`` or ``models/``,
* removing free-text fields (``raw_output`` and similar) from every MIMIC-CXR row
  (ids starting with ``mimiccxr_``), or from every row with ``drop_all_text=True``,
* removing absolute image paths (``img_path``), which can reveal local usernames,
* skipping logs (which contain local paths).

Labels, predictions and probabilities — everything needed to recompute the paper's
metrics with ``safer-med analysis`` in labels-only mode — are kept.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

TEXT_FIELDS = ("raw_output", "report", "original_report", "generated", "reason")
SKIP_DIRS = {"datasets", "models", "__pycache__", ".git"}
SKIP_FILE_PATTERNS = ("benchmark_multi_v1.jsonl", "benchmark_v1.jsonl", "benchmark_fixed_injector.jsonl",
                      "exp6_paraphrase_fix_benchmark.jsonl", "exp2_medgemma_disagreement_samples.csv")
SKIP_SUFFIXES = (".log", ".seeded_backup", ".v1backup", ".orig")
TEXT_SUFFIXES = (".md", ".json", ".txt", ".csv", ".yaml", ".yml")
_ABS_PATH = re.compile(r"(?:/(?:home|mnt|Users|root|scratch|data|media|srv)/[^\s`\"'<>|,)\]]+)")


def _clean_row(row: dict, drop_all_text: bool) -> dict:
    rid = str(row.get("id", ""))
    r = dict(row)
    r.pop("img_path", None)
    if drop_all_text or rid.startswith("mimiccxr"):
        for k in TEXT_FIELDS:
            r.pop(k, None)
    return r


def export_public(src: Path, dst: Path, drop_all_text: bool = False) -> dict:
    """Copy ``src`` (a SAFER project or results folder) to ``dst`` in a publishable form."""
    src, dst = Path(src).resolve(), Path(dst).resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)
    if dst == src or src in dst.parents:
        raise ValueError("destination must be outside the source folder")
    stats = {"jsonl_files": 0, "rows": 0, "rows_text_removed": 0, "skipped_files": [], "copied_files": 0}
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.is_dir():
            continue
        name = path.name
        if name in SKIP_FILE_PATTERNS or name.endswith(SKIP_SUFFIXES) or name.startswith("torchinductor"):
            stats["skipped_files"].append(str(rel))
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".jsonl":
            stats["jsonl_files"] += 1
            with open(path) as fi, open(out, "w") as fo:
                for line in fi:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    clean = _clean_row(row, drop_all_text)
                    stats["rows"] += 1
                    stats["rows_text_removed"] += int(any(k in row and k not in clean for k in TEXT_FIELDS))
                    fo.write(json.dumps(clean) + "\n")
        elif path.suffix in TEXT_SUFFIXES:
            text = path.read_text(errors="replace")
            cleaned, n = _ABS_PATH.subn("<path>", text)
            stats["paths_scrubbed"] = stats.get("paths_scrubbed", 0) + n
            out.write_text(cleaned)
        else:
            shutil.copy2(path, out)
        stats["copied_files"] += 1
    return stats
