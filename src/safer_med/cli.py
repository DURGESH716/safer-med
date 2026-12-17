"""Command-line interface: ``safer-med <command> [options]``."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from importlib import resources
from pathlib import Path

from . import __version__

USAGE = """\
safer-med {version} — modality-dependence audits for multimodal hallucination benchmarks

commands:
  init DIR             create a SAFER project folder (original pipeline code + config)
  run-all [options]    run every experiment of the paper, resumable (see: run-all --help)
  analysis [options]   run individual analysis stages (see: analysis --help)
  probe [options]      text-only / counterfactual-pair probe on your own CSV or JSONL file
  export-public SRC DST   copy results for public release, removing MIMIC-CXR report text
  version              print the version

Run `safer-med <command> --help` for options.
"""


def _template_root():
    return resources.files("safer_med") / "project"


def _copy_tree(src, dst: Path):
    for item in src.iterdir():
        if item.name == "__pycache__":
            continue
        target = dst / item.name
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            _copy_tree(item, target)
        else:
            if target.exists():
                continue
            with item.open("rb") as fi, open(target, "wb") as fo:
                shutil.copyfileobj(fi, fo)
            if target.suffix == ".sh":
                target.chmod(0o755)


def cmd_init(argv):
    ap = argparse.ArgumentParser(prog="safer-med init",
                                 description="Create a SAFER project folder with the original pipeline code.")
    ap.add_argument("dir", type=Path, help="project folder to create (existing files are kept)")
    a = ap.parse_args(argv)
    root = a.dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    _copy_tree(_template_root(), root)
    for d in ("datasets/raw", "datasets/processed", "models", "results-2/outputs", "results-2/metrics",
              "results/figures"):
        (root / d).mkdir(parents=True, exist_ok=True)
    print(f"Created SAFER project at {root}\n")
    print("Next steps:")
    print(f"  cd {root}")
    print("  bash setup_safer_assets.sh              # datasets -> datasets/, models -> models/")
    print("  cd code/v1/01_data_prep && python build_benchmark_multi.py && cd ../../..")
    print("  safer-med run-all --gpu_id 0          # every experiment (GPU)")
    print("  safer-med run-all --cpu_only          # CPU analyses only")
    return 0


def _read_table(path: Path):
    if path.suffix == ".jsonl":
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()]
    import csv
    csv.field_size_limit(10 ** 8)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_probe(argv):
    from .probe import counterfactual_probe, text_probe
    ap = argparse.ArgumentParser(
        prog="safer-med probe",
        description="Text-only probe on your own benchmark. Either give --text_col and --label_col "
                    "(one text per row, 0/1 label), or --clean_col and --edited_col (counterfactual "
                    "pairs: original and edited version of the same report in one row).")
    ap.add_argument("file", type=Path, help=".csv or .jsonl")
    ap.add_argument("--text_col"); ap.add_argument("--label_col")
    ap.add_argument("--clean_col"); ap.add_argument("--edited_col")
    ap.add_argument("--group_col", help="optional grouping column (e.g. patient id)")
    ap.add_argument("--exclude_vocab", help="file with one word per line to exclude as whole tokens")
    ap.add_argument("--exclude_edit_tokens", action="store_true",
                    help="(pairs only) also exclude tokens changed by the edits in training pairs")
    ap.add_argument("--n_seeds", type=int, default=30)
    ap.add_argument("--max_rows", type=int, default=0, help="random subsample (0 = all)")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args(argv)
    rows = _read_table(a.file)
    if a.max_rows and len(rows) > a.max_rows:
        import random
        rows = random.Random(0).sample(rows, a.max_rows)
    vocab = None
    if a.exclude_vocab:
        vocab = [w.strip() for w in open(a.exclude_vocab) if w.strip()]
    groups = None
    if a.clean_col and a.edited_col:
        rows = [r for r in rows if r.get(a.clean_col) and r.get(a.edited_col)
                and str(r[a.clean_col]).strip() != str(r[a.edited_col]).strip()]
        if a.group_col:
            groups = [r.get(a.group_col) for r in rows]
        res = counterfactual_probe([r[a.clean_col] for r in rows], [r[a.edited_col] for r in rows],
                                   groups=groups, n_seeds=a.n_seeds, exclude_vocab=vocab,
                                   exclude_edit_tokens=a.exclude_edit_tokens)
        kind = f"counterfactual pairs ({res['n_pairs']})"
    elif a.text_col and a.label_col:
        rows = [r for r in rows if r.get(a.text_col) not in (None, "") and str(r.get(a.label_col, "")) != ""]
        y = [int(float(r[a.label_col]) > 0) if not isinstance(r[a.label_col], bool) else int(r[a.label_col])
             for r in rows]
        if a.group_col:
            groups = [r.get(a.group_col) for r in rows]
        res = text_probe([r[a.text_col] for r in rows], y, groups=groups, n_seeds=a.n_seeds, exclude_vocab=vocab)
        kind = f"labelled texts ({res['n']}, {res['n_positive']} positive)"
    else:
        ap.error("give --text_col and --label_col, or --clean_col and --edited_col")
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        r = res["auroc"]
        print(f"{a.file.name}: {kind}, {a.n_seeds} runs")
        print(f"text-only AUROC {r['mean']:.4f} ± {r['sd']:.4f}  (2.5–97.5%: {r['ci95_empirical']})")
        print("chance = 0.5; a value well above 0.5 means the label is recoverable from text alone.")
    return 0


def cmd_export(argv):
    from .export import export_public
    ap = argparse.ArgumentParser(prog="safer-med export-public",
                                 description="Copy a SAFER project/results folder for public release. "
                                             "Removes benchmark text, free-text model outputs for "
                                             "MIMIC-CXR rows, image paths, logs and local paths.")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--drop_all_text", action="store_true",
                    help="remove free-text fields from every row, not only MIMIC-CXR rows")
    a = ap.parse_args(argv)
    stats = export_public(a.src, a.dst, drop_all_text=a.drop_all_text)
    print(json.dumps({k: v for k, v in stats.items() if k != "skipped_files"}, indent=2))
    if stats["skipped_files"]:
        print(f"skipped {len(stats['skipped_files'])} files, e.g. {stats['skipped_files'][:5]}")
    print(f"\nWrote {a.dst}. Check it before publishing, e.g.:\n"
          f"  grep -rIl -i -E \"raw_output|/home/|/mnt/\" {a.dst} | head")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE.format(version=__version__))
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd in ("version", "--version", "-V"):
        print(__version__)
        return 0
    if cmd == "init":
        return cmd_init(rest)
    if cmd == "probe":
        return cmd_probe(rest)
    if cmd == "export-public":
        return cmd_export(rest)
    if cmd in ("run-all", "analysis"):
        from . import core
        sys.argv = [f"safer-med {cmd}"] + rest
        (core.run_all_main if cmd == "run-all" else core.analysis_main)(rest)
        return 0
    print(f"unknown command: {cmd}\n")
    print(USAGE.format(version=__version__))
    return 2
