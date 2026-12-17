"""Tests for safer-med. Run with: pytest -q"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import safer_med
from safer_med import (counterfactual_probe, export_public, paired_auroc_difference, parse_verdict,
                       retained_signal, text_probe)
from safer_med.cli import main as cli_main

BASE = ["The lungs are clear.", "No pleural effusion or pneumothorax.", "Heart size is normal.",
        "Mild bibasilar atelectasis.", "No focal consolidation.", "Stable cardiomediastinal silhouette.",
        "Degenerative changes of the spine.", "No acute osseous abnormality."]


def _reports(n, seed=0):
    rng = random.Random(seed)
    return [" ".join(rng.sample(BASE, 4)) for _ in range(n)]


def test_version():
    assert safer_med.__version__ == "1.0.1"


def test_text_probe_detects_leak_and_vocab_exclusion_removes_it():
    rng = random.Random(1)
    texts, y = [], []
    for t in _reports(400):
        if rng.random() < 0.5:
            texts.append(t.replace("clear", "opacified") + " Ababnormal finding.")
            y.append(1)
        else:
            texts.append(t)
            y.append(0)
    leak = text_probe(texts, y, n_seeds=3)
    assert leak["auroc"]["mean"] > 0.9
    gone = text_probe(texts, y, n_seeds=3, exclude_vocab=["opacified", "ababnormal", "finding",
                                                           "clear"])
    assert gone["auroc"]["mean"] < 0.75


def test_text_probe_near_chance_without_leak():
    texts = _reports(400, seed=2)
    y = np.random.default_rng(0).integers(0, 2, len(texts))
    assert abs(text_probe(texts, y, n_seeds=3)["auroc"]["mean"] - 0.5) < 0.1


def test_counterfactual_probe_and_groups():
    orig = _reports(300, seed=3)
    edit = [o.replace("No ", "") for o in orig]
    keep = [i for i in range(len(orig)) if orig[i] != edit[i]]
    orig, edit = [orig[i] for i in keep], [edit[i] for i in keep]
    groups = [i // 2 for i in range(len(orig))]
    res = counterfactual_probe(orig, edit, groups=groups, n_seeds=3)
    assert res["n_pairs"] == len(orig) and res["auroc"]["mean"] > 0.8
    res2 = counterfactual_probe(orig, edit, n_seeds=3, exclude_edit_tokens=True)
    assert res2["auroc"]["mean"] <= res["auroc"]["mean"] and res2["excluded_tokens_mean"] > 0


def test_input_validation():
    with pytest.raises(ValueError):
        text_probe(["a", "b"], [0])
    with pytest.raises(ValueError):
        text_probe(["a", "b", "c"], [1, 1, 1])
    with pytest.raises(ValueError):
        counterfactual_probe(["a"], ["b", "c"])
    with pytest.raises(ValueError):
        retained_signal(0.4, 0.3)


def test_paired_auroc_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    good = y + rng.normal(0, 0.6, 600)
    weak = y + rng.normal(0, 3.0, 600)
    r = paired_auroc_difference(y, good, weak, n_boot=300)
    assert r["auroc_a"] > r["auroc_b"] and r["delta"] > 0 and r["ci95"][0] > 0 and r["delong_p"] < 0.01
    r2 = paired_auroc_difference(y, good, good, n_boot=100, groups=np.arange(600) // 3)
    assert r2["delta"] == 0
    assert abs(retained_signal(0.700, 0.685) - 0.925) < 1e-9


def test_parse_verdict():
    p = parse_verdict("VERDICT: NO | P_ERROR: 0.87 | REASON: cardiomegaly")
    assert p == {"pred_label": "hallucinated", "pred_prob_hallucinated": 0.87, "parse_ok": True}
    assert parse_verdict("VERDICT: YES | P_ERROR: 0.00")["pred_label"] == "faithful"
    assert parse_verdict("no idea")["parse_ok"] is False
    assert "{report}" in safer_med.PROMPT_WITH_IMAGE and "{report}" in safer_med.PROMPT_NO_IMAGE
    assert "No image is available" in safer_med.PROMPT_NO_IMAGE


def test_export_public(tmp_path):
    src = tmp_path / "proj"
    (src / "results-2" / "outputs").mkdir(parents=True)
    (src / "datasets" / "processed").mkdir(parents=True)
    rows = [{"id": "mimiccxr_1_2", "raw_output": "The report mentions effusion", "pred_label": "faithful",
             "img_path": "/home/someone/img.png"},
            {"id": "openi_5", "raw_output": "VERDICT: YES", "pred_label": "faithful"}]
    with open(src / "results-2" / "outputs" / "m_v3.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (src / "datasets" / "processed" / "benchmark_multi_v1.jsonl").write_text('{"report": "x"}\n')
    (src / "results-2" / "report.md").write_text("Benchmark: `/mnt/ssd/users/x/SAFER/a.jsonl`\n")
    (src / "run.log").write_text("log")
    stats = export_public(src, tmp_path / "pub")
    out = [json.loads(l) for l in open(tmp_path / "pub" / "results-2" / "outputs" / "m_v3.jsonl")]
    assert "raw_output" not in out[0] and "img_path" not in out[0]
    assert out[1]["raw_output"] == "VERDICT: YES"
    assert not (tmp_path / "pub" / "datasets").exists() and not (tmp_path / "pub" / "run.log").exists()
    assert "/mnt/" not in (tmp_path / "pub" / "results-2" / "report.md").read_text()
    assert stats["rows_text_removed"] == 1
    with pytest.raises(ValueError):
        export_public(src, src / "inside")


def test_cli_init_and_help(tmp_path, capsys):
    assert cli_main(["--help"]) == 0
    assert cli_main(["version"]) == 0
    assert "1.0.1" in capsys.readouterr().out
    assert cli_main(["init", str(tmp_path / "P")]) == 0
    p = tmp_path / "P"
    for f in ["code/v1/config.yaml", "code/v1/02_inference/run_inference.py",
              "code/v1/01_data_prep/build_benchmark_multi.py", "code/v1/03_metrics/compute_metrics.py",
              "setup_safer_assets.sh"]:
        assert (p / f).is_file(), f
    assert (p / "datasets" / "processed").is_dir()
    for f in p.rglob("*.py"):
        compile(f.read_text(), str(f), "exec")
    assert cli_main(["nonsense"]) == 2


def test_cli_probe(tmp_path, capsys):
    orig = _reports(200, seed=5)
    with open(tmp_path / "pairs.csv", "w") as f:
        f.write("subject_id,original_report,error_report\n")
        for i, o in enumerate(orig):
            f.write(f'{i},"{o}","{o} A central venous line is present."\n')
    assert cli_main(["probe", str(tmp_path / "pairs.csv"), "--clean_col", "original_report",
                     "--edited_col", "error_report", "--group_col", "subject_id", "--n_seeds", "2"]) == 0
    assert "text-only AUROC" in capsys.readouterr().out


def _make_project(root: Path, n=400, seed=0):
    """Synthetic SAFER project: benchmark built with the real injector + fake model outputs."""
    from safer_med import core
    rng = random.Random(seed)
    inject = core.make_inject(core.SWAP_MAP_FALLBACK)
    bench = []
    for i in range(n):
        rep = " ".join(rng.sample(BASE, 4)) + " Left lung base is clear."
        rid = f"openi_{i}" if i % 2 else f"mimiccxr_{1000 + i}_{5000 + i}"
        r = {"id": rid, "source": rid.split("_")[0], "img_path": "x.png", "original_report": rep,
             "report": rep, "hallucinated": False, "hallu_type": None, "original_span": None,
             "injected_span": None}
        if rng.random() < 0.47:
            ht = rng.choice(["object", "attribute", "relational"])
            new, o, f = inject(rep, ht)
            if o:
                r.update(report=new, hallucinated=True, hallu_type=ht, original_span=o, injected_span=f)
        bench.append(r)
    (root / "datasets" / "processed").mkdir(parents=True, exist_ok=True)
    with open(root / "datasets" / "processed" / "benchmark_multi_v1.jsonl", "w") as f:
        for r in bench:
            f.write(json.dumps(r) + "\n")
    out = root / "results-2" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["medgemma", "qwen25_vl", "llava15", "phi3_vision", "chexagent", "blip2", "biomedclip",
            "text_only_baseline", "random", "constant_faithful", "shuffled_image_baseline_medgemma",
            "shuffled_image_baseline_qwen25_vl"]
    nr = np.random.default_rng(seed)
    for k in keys:
        with open(out / f"{k}_v3.jsonl", "w") as f:
            for r in bench:
                y = int(r["hallucinated"])
                p = float(np.clip(0.5 + (0.25 if k == "medgemma" else 0.02) * (2 * y - 1)
                                  + nr.normal(0, 0.25), 0, 1))
                if k == "constant_faithful":
                    p = 0.0
                f.write(json.dumps({"id": r["id"], "model": k, "gt_hallucinated": bool(y),
                                    "hallu_type": r["hallu_type"], "raw_output": "VERDICT",
                                    "pred_label": "hallucinated" if p >= 0.5 else "faithful",
                                    "pred_prob_hallucinated": round(p, 4), "parse_ok": True}) + "\n")
    return bench


def test_analysis_full_and_labels_only(tmp_path):
    root = tmp_path / "proj"
    _make_project(root)
    base = [sys.executable, "-m", "safer_med", "analysis", "--root", str(root), "--n_seeds", "2", "--n_boot", "50",
            "--fresh"]
    r = subprocess.run(base + ["--stages", "audit,reproduce,paired,chain,patient,pairs,fixed,metric,metricval"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.load(open(root / "results" / "rebuttal" / "rebuttal_results.json"))
    for k in ["reproduce_exp5", "paired_2042", "unique_8166", "chain", "patient", "pairs", "fixed_injector",
              "metric", "metricval"]:
        assert k in res, k
    assert res["unique_8166"]["medgemma"]["auroc"] > 0.7
    full_auroc = res["unique_8166"]["medgemma"]["auroc_ci95"]
    # labels-only: remove the benchmark text; VLM metrics and CIs must be identical
    (root / "datasets" / "processed" / "benchmark_multi_v1.jsonl").unlink()
    r = subprocess.run(base + ["--out_dir", "results/labels_only", "--stages",
                               "audit,reproduce,paired,chain,metric,metricval"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "LABELS-ONLY" in r.stdout
    lo = json.load(open(root / "results" / "labels_only" / "rebuttal_results.json"))
    assert "reproduce_exp5" not in lo and "chain" not in lo
    assert lo["unique_8166"]["medgemma"]["auroc_ci95"] == full_auroc
    assert lo["metric"] == res["metric"]


def test_run_all_end_to_end_with_stub_pipeline(tmp_path):
    """Orchestrator phases p1-p7 with a stub run_inference.py (no GPU): checks v1.1 build,
    config switching/restoring, resumable seeding, anchor check and the final summary."""
    root = tmp_path / "proj"
    assert cli_main(["init", str(root)]) == 0
    _make_project(root)
    stub = root / "code" / "v1" / "02_inference" / "run_inference.py"
    stub.write_text('''
import json, yaml, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
C = yaml.safe_load(open(ROOT / "code/v1/config.yaml"))
bench = [json.loads(l) for l in open(ROOT / C["paths"]["data_processed"] / "benchmark_multi_v1.jsonl")]
out = ROOT / C["paths"]["outputs"]; out.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--model"); a = ap.parse_args()
keys = [a.model] if a.model != "baselines" else ["text_only_baseline", "random", "constant_faithful",
        "shuffled_image_baseline_medgemma", "shuffled_image_baseline_qwen25_vl"]
for k in keys:
    v1 = {}
    for l in open(ROOT / "results-2" / "outputs" / f"{k}_v3.jsonl"):
        r = json.loads(l); v1[r["id"]] = r
    p = out / f"{k}_v3.jsonl"
    done = {json.loads(l)["id"] for l in open(p)} if p.exists() else set()
    with open(p, "a") as f:
        for s in bench:
            if s["id"] in done: continue
            r = dict(v1[s["id"]]); r["gt_hallucinated"] = bool(s["hallucinated"]); r["hallu_type"] = s["hallu_type"]
            f.write(json.dumps(r) + "\\n")
''')
    cfg_before = (root / "code" / "v1" / "config.yaml").read_text()
    r = subprocess.run([sys.executable, "-m", "safer_med", "run-all", "--root", str(root), "--skip_preflight",
                        "--n_seeds", "2", "--n_boot", "50", "--scratch", str(tmp_path / "scratch")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    st = json.load(open(root / "results" / "run_all" / "status.json"))
    for ph in ["p1_v1_cpu", "p3_v11_prepare", "p4_v11_inference", "p5_v11_check", "p6_v11_cpu"]:
        assert st[ph]["ok"] is True, (ph, st[ph])
    assert (root / "code" / "v1" / "config.yaml").read_text() == cfg_before  # always restored
    assert not (root / "code" / "v1" / "config.yaml.v1backup").exists()
    summary = (root / "results" / "run_all" / "FINAL_SUMMARY.md").read_text()
    assert "v1 vs v1.1" in summary and "completeness and determinism" in summary
    # resumable: a second run skips finished phases
    r2 = subprocess.run([sys.executable, "-m", "safer_med", "run-all", "--root", str(root), "--skip_preflight",
                         "--n_seeds", "2", "--n_boot", "50", "--scratch", str(tmp_path / "scratch")],
                        capture_output=True, text=True)
    assert r2.returncode == 0 and "fake" not in r2.stdout


def test_cpu_only_mode(tmp_path):
    root = tmp_path / "proj"
    _make_project(root)
    r = subprocess.run([sys.executable, "-m", "safer_med", "run-all", "--root", str(root), "--cpu_only",
                        "--n_seeds", "2", "--n_boot", "50", "--scratch", str(tmp_path / "scratch")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    st = json.load(open(root / "results" / "run_all" / "status.json"))
    assert st["p1_v1_cpu"]["ok"] is True and "p4_v11_inference" not in st
