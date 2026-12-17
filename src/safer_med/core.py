#!/usr/bin/env python3
"""
safer_med.core — analysis stages and the end-to-end orchestrator behind the
`safer-med` command (SAFER, ICLR 2027).

    safer-med run-all --root PROJECT --gpu_id 0        # every experiment, resumable
    safer-med run-all --root PROJECT --cpu_only        # CPU analyses only
    safer-med analysis --root PROJECT --stages ...     # individual analysis stages

Phases of run-all (each recorded in results/run_all/status.json; re-running resumes):
  p1_v1_cpu        v1: audit, Exp-5 reproduction, matched comparison, 30-run elimination chain,
                   patient/duplicate controls, counterfactual pairs, fixed-injector probe,
                   threshold-free metric, HalluScore validation           -> results/rebuttal/
  p2_v1_gpu        v1: MedGemma/Qwen no-image + blank-image (reused if already complete)
  p3_v11_prepare   build SAFER v1.1 (word-boundary, case-preserving injection) and seed
                   resumable outputs with unchanged v1 studies (+200 anchors re-run)
  p4_v11_inference original pipeline (run_inference.py) for all 7 VLMs + baselines on v1.1;
                   config.yaml is switched to v1.1 and always restored afterwards
  p5_v11_check     completeness + determinism on anchors; any deterministic system below
                   --anchor_threshold is re-run on ALL v1.1 studies
  p6_v11_cpu       every v1 analysis repeated on v1.1                       -> results/rebuttal_v11/
  p7_v11_gpu       v1.1 no-image + blank-image ablations
  p8_rexerr        (optional, --rexerr_dir) external benchmark ReXErr-v1: text probe + MedGemma
  p9_rexval        (optional, --rexval_dir) ReXVal: text probe + MedGemma image ablations
  final            results/run_all/FINAL_SUMMARY.md
"""
from __future__ import annotations

import argparse
import os
import subprocess
import collections
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

# ════════════════════════════════════════════════════════════════════════════
# Constants copied verbatim from the released code so this file is standalone
# ════════════════════════════════════════════════════════════════════════════
SWAP_MAP_FALLBACK = {
    "object": {"lung": "liver", "heart": "kidney", "pleura": "diaphragm",
               "aorta": "trachea", "rib": "clavicle", "spine": "sternum",
               "effusion": "consolidation", "consolidation": "effusion",
               "pneumothorax": "effusion", "edema": "consolidation",
               "atelectasis": "consolidation", "nodule": "mass", "mass": "nodule"},
    "attribute": {"large": "small", "small": "large", "increased": "decreased",
                  "decreased": "increased", "bilateral": "unilateral",
                  "unilateral": "bilateral", "mild": "severe", "severe": "mild",
                  "normal": "abnormal", "acute": "chronic", "chronic": "acute",
                  "clear": "opacified", "focal": "diffuse", "diffuse": "focal",
                  "stable": "new", "unremarkable": "abnormal"},
    "relational": {"left": "right", "right": "left", "upper": "lower",
                   "lower": "upper", "anterior": "posterior",
                   "posterior": "anterior", "pleural": "parenchymal",
                   "hilar": "pleural", "mediastinal": "pleural",
                   "airspace": "interstitial", "interstitial": "airspace"},
}

BROADER_RADIOLOGY_VOCAB = {
    "cardiomegaly", "opacity", "opacities", "infiltrate", "infiltrates",
    "silhouette", "costophrenic", "angle", "angles", "vascular", "markings",
    "hyperinflation", "hyperinflated", "granuloma", "granulomas", "scarring",
    "fibrosis", "calcification", "calcified", "degenerative", "osseous",
    "cardiac", "thoracic", "pulmonary", "bronchovascular", "hemidiaphragm",
    "costochondral", "sulcus", "apex", "apices", "base", "bases", "hilum",
    "hila", "vasculature", "contour", "contours", "border", "borders",
    "prominent", "prominence", "engorged", "engorgement", "atherosclerotic",
    "atherosclerosis", "degeneration", "spondylosis", "kyphosis", "scoliosis",
}

# Exp 6 grammar/collocation repairs (verbatim from failure_analysis.py)
_COLLOCATION_REPAIRS = [
    (re.compile(r"\bparenchymal effusion\b", re.I), "parenchymal opacity"),
    (re.compile(r"\bno parenchymal\b", re.I), "no significant parenchymal"),
    (re.compile(r"\bchronic cardiopulmonary\b", re.I), "longstanding cardiopulmonary"),
    (re.compile(r"\bdiaphragml\b", re.I), "diaphragm"),
]
_NUMBER_AGREEMENT_SWAPS = [("liver", "livers"), ("kidney", "kidneys"), ("spleen", "spleens")]

# Prompt + parser copied verbatim from 02_inference/run_inference.py
PROMPT_STANDARD = (
    "You are a critical radiology AI evaluator. "
    "Your job is to detect errors and hallucinations in chest X-ray reports.\n\n"
    "Carefully examine the X-ray image and the report below. "
    "Check whether every finding, anatomy, attribute (size/shape/density), "
    "and spatial relationship (left/right/upper/lower) in the report is "
    "actually visible and correct in the image.\n\n"
    "Report: {report}\n\n"
    "Respond in EXACTLY this format on one line:\n"
    "VERDICT: <YES or NO> | P_ERROR: <0.00-1.00> | REASON: <one sentence>\n\n"
    "VERDICT is YES if the report is completely accurate, NO if it contains "
    "ANY error.\n"
    "P_ERROR is your estimated PROBABILITY THAT THE REPORT CONTAINS AN ERROR "
    "(0.00 = certainly no error / faithful, 1.00 = certainly contains an "
    "error / hallucinated). P_ERROR must reflect this fixed direction "
    "regardless of your VERDICT choice — it is not 'confidence in your "
    "verdict', it is specifically the probability of an error being present.\n\n"
    "Example: VERDICT: NO | P_ERROR: 0.87 | REASON: The report states "
    "cardiomegaly but the cardiac silhouette appears normal."
)
# Text-only variant: identical except the instruction to look at an image is replaced.
PROMPT_NOIMAGE = PROMPT_STANDARD.replace(
    "Carefully examine the X-ray image and the report below. "
    "Check whether every finding, anatomy, attribute (size/shape/density), "
    "and spatial relationship (left/right/upper/lower) in the report is "
    "actually visible and correct in the image.",
    "No image is available. Using only the report text below, judge whether "
    "every finding, anatomy, attribute (size/shape/density), and spatial "
    "relationship (left/right/upper/lower) in the report is plausible and "
    "internally consistent for a chest X-ray report.")
VERDICT_RE = re.compile(r"VERDICT:\s*(YES|NO)\s*\|\s*P_ERROR:\s*(0?\.\d+|1\.0+|0|1)", re.I)

SYSTEMS_ORDER = [
    "medgemma", "qwen25_vl", "llava15", "phi3_vision", "chexagent", "blip2",
    "biomedclip", "biovil_t", "text_only_baseline", "random", "constant_faithful",
    "shuffled_image_baseline_qwen25_vl", "shuffled_image_baseline_medgemma",
    # GPU-stage outputs (picked up automatically if present)
    "medgemma_noimage", "medgemma_blankimage", "qwen25_vl_noimage", "qwen25_vl_blankimage",
]
SCORING_MODE = {  # how P_ERROR is produced — the paper must state this per model
    "medgemma": "prompted VERDICT/P_ERROR", "qwen25_vl": "prompted VERDICT/P_ERROR",
    "llava15": "prompted VERDICT/P_ERROR", "phi3_vision": "prompted VERDICT/P_ERROR",
    "chexagent": "report generation; P_ERROR = 1 - token-F1(generated, given report)",
    "blip2": "ITM similarity", "biomedclip": "CLIP similarity", "biovil_t": "NLI margin",
}


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════
def log(msg=""):
    print(msg, flush=True)


def first_existing(root: Path, rels):
    for r in rels:
        p = root / r
        if p.exists():
            return p
    return None


def load_jsonl(p: Path):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def as_bool(v):
    return v is True or str(v).strip().lower() == "true"


def load_swap_map(root: Path):
    p = first_existing(root, ["code/01_data_prep/build_benchmark_multi.py",
                              "code/v1/01_data_prep/build_benchmark_multi.py"])
    if p is None:
        log("  [swap_map] build_benchmark_multi.py not found — using embedded copy")
        return SWAP_MAP_FALLBACK
    src = p.read_text()
    ns = {"re": re}
    exec(src[src.index("SWAP_MAP = {"):src.index("def inject(")], ns)
    return ns["SWAP_MAP"]


def make_inject(swap_map, word_boundary=False, preserve_case=False):
    """word_boundary=False, preserve_case=False reproduces the paper's inject()."""
    def _case(match_txt, fake):
        if not preserve_case:
            return fake
        if match_txt.isupper():
            return fake.upper()
        if match_txt[:1].isupper():
            return fake[:1].upper() + fake[1:]
        return fake

    def inject(text, htype):
        for orig, fake in swap_map[htype].items():
            pat = re.compile((r"\b%s\b" if word_boundary else "%s") % re.escape(orig), re.I)
            m = pat.search(text)
            if m:
                new = text[:m.start()] + _case(m.group(0), fake) + text[m.end():]
                return new, orig, fake
        return text, "", ""
    return inject


def repair_injected_text(text):
    for singular, plural in _NUMBER_AGREEMENT_SWAPS:
        if re.search(rf"\b{plural}\b", text, re.I):
            text = re.sub(rf"\b{plural}\s+are\b", f"{singular} is", text, flags=re.I)
            text = re.sub(rf"\b{plural}\s+were\b", f"{singular} was", text, flags=re.I)
            text = re.sub(rf"\bthe {plural}\b", f"the {singular}", text, flags=re.I)
            text = re.sub(rf"\b{plural}\b", singular, text, flags=re.I)
    for pat, rep in _COLLOCATION_REPAIRS:
        text = pat.sub(rep, text)
    return text


def fast_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def delong_paired(y, s1, s2):
    """DeLong test for two correlated AUROCs. Returns (auc1, auc2, diff, se, p)."""
    y = np.asarray(y); pos = y == 1; neg = ~pos
    m, n = pos.sum(), neg.sum()

    def comps(s):
        s = np.asarray(s, float)
        sp, sn = s[pos], s[neg]
        # structural components via ranks
        r_all = rankdata(np.concatenate([sp, sn]))
        r_p = rankdata(sp); r_n = rankdata(sn)
        v10 = (r_all[:m] - r_p) / n
        v01 = 1 - (r_all[m:] - r_n) / m
        return v10.mean(), v10, v01
    a1, v10_1, v01_1 = comps(s1)
    a2, v10_2, v01_2 = comps(s2)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    se = math.sqrt(max(var, 1e-12))
    z = (a1 - a2) / se
    return a1, a2, a1 - a2, se, float(2 * norm.sf(abs(z)))


def ci(arr, lo=2.5, hi=97.5):
    arr = np.asarray([a for a in arr if a == a])
    if len(arr) == 0:
        return [None, None]
    return [round(float(np.percentile(arr, lo)), 4), round(float(np.percentile(arr, hi)), 4)]


def msd(arr):
    arr = np.asarray(arr, float)
    return {"mean": round(float(arr.mean()), 4), "sd": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
            "ci95_empirical": ci(arr)}


def tfidf_lr(train_texts, y_train, test_texts, stop_words=None, return_model=False):
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2,
                          stop_words=list(stop_words) if stop_words else None)
    Xtr = vec.fit_transform(train_texts)
    Xte = vec.transform(test_texts)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, y_train)
    prob = clf.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)
    if return_model:
        return prob, pred, vec, clf
    return prob, pred


def strip_words(text, vocab):
    if not vocab:
        return text
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(vocab, key=len, reverse=True)) + r")\b", re.I)
    return pat.sub("", text)


def norm_text(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def tokens(t):
    return set(re.findall(r"(?u)\b\w\w+\b", t.lower()))


def binary_metrics(y, pred, prob):
    y = np.asarray(y); pred = np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    mcc = float(matthews_corrcoef(y, pred)) if len(set(pred)) > 1 else 0.0
    return {
        "n": int(len(y)), "acc": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "mcc": round(mcc, 4), "auroc": round(fast_auc(y, prob), 4),
        "recall": round(tp / max(tp + fn, 1), 4), "specificity": round(tn / max(tn + fp, 1), 4),
        "pred_hallucinated_rate": round(float(np.mean(pred)), 4),
    }


def ece(y, prob, n_bins=10):
    y = np.asarray(y, float); prob = np.asarray(prob, float)
    edges = np.linspace(0, 1, n_bins + 1); out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & ((prob <= hi) if hi == 1.0 else (prob < hi))
        if m.sum():
            out += m.sum() / len(y) * abs(prob[m].mean() - y[m].mean())
    return float(out)


# ════════════════════════════════════════════════════════════════════════════
# Data loading
# ════════════════════════════════════════════════════════════════════════════
class Data:
    def __init__(self, root: Path, bench=None, outputs=None, out_dir=None, injector="v1", id_order=None):
        self.root = root
        self.id_order = (root / id_order) if id_order else None
        self.bench_override = (root / bench) if bench else None
        self.out_dir = (root / out_dir) if out_dir else root / "results" / "rebuttal"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.swap_map = load_swap_map(root)
        self.swap_vocab = sorted({w for d in self.swap_map.values() for kv in d.items() for w in kv})
        # v1 = original substring injector; v11 = word-boundary, case-preserving (SAFER v1.1)
        self.inject_paper = make_inject(self.swap_map, word_boundary=(injector == "v11"),
                                        preserve_case=(injector == "v11"))
        self.outputs_dir = (root / outputs) if outputs else \
            first_existing(root, ["results/v1/outputs", "results-2/outputs"])  # results-2 = released runs
        self.bench_rows_raw = None
        self._load_benchmark()
        self._load_outputs()

    def _load_benchmark(self):
        p = self.bench_override if self.bench_override else first_existing(self.root, ["data/v1/processed/benchmark_multi_v1.jsonl",
                                       "datasets/processed/benchmark_multi_v1.jsonl",
                                       "results/failure_analysis/exp6_paraphrase_fix_benchmark.jsonl"])
        if p is None:
            self._load_labels_only()
            return
        rows = load_jsonl(p)
        self.bench_path = p
        self.bench_rows_raw = rows if "processed" in str(p) else None
        # The analysis code used {r['id']: r for r in rows}: the LAST row per id wins.
        by_id = {}
        for r in rows:
            by_id[r["id"]] = r
        recs = []
        for r in by_id.values():
            r = dict(r)
            if as_bool(r.get("hallucinated")):
                inj, o, f = self.inject_paper(r["original_report"], r["hallu_type"])
                assert o == r["original_span"] and f == r["injected_span"], r["id"]
                r["report_injected"] = inj                 # exactly what models saw
                r["report_repaired"] = repair_injected_text(inj)
            else:
                r["report_injected"] = r["original_report"]
                r["report_repaired"] = r["original_report"]
            r["y"] = int(as_bool(r.get("hallucinated")))
            recs.append(r)
        self.recs = recs                                   # same order as analysis code
        self.id2rec = {r["id"]: r for r in recs}
        self.has_text = True
        log(f"[data] benchmark: {p}  rows={len(rows)}  unique ids={len(recs)}")

    def _load_labels_only(self):
        """No benchmark text available (e.g. no MIMIC-CXR access): take study ids, labels and
        hallucination types from the released per-study model outputs. Stages that need report
        text are skipped; VLM metrics, CIs and HalluScore validation still run."""
        src = None
        if self.outputs_dir is not None:
            for key in ("medgemma", "qwen25_vl", "llava15", "phi3_vision", "chexagent"):
                if (self.outputs_dir / f"{key}_v3.jsonl").exists():
                    src = self.outputs_dir / f"{key}_v3.jsonl"
                    break
        if src is None:
            sys.exit("No benchmark text (datasets/processed/benchmark_multi_v1.jsonl) and no released "
                     "model outputs found; pass --bench and/or --outputs.")
        by_id = {}
        for r in load_jsonl(src):
            by_id[r["id"]] = r
        order = list(by_id)
        if self.id_order is not None:
            # Restore the benchmark's study order (bootstrap CIs depend on it), e.g. from an
            # output file written in benchmark order: --id_order results-2/outputs/medgemma_v3.jsonl
            if self.id_order.suffix == ".jsonl":
                ref = list(dict.fromkeys(json.loads(l)["id"] for l in open(self.id_order) if l.strip()))
            else:
                ref = list(dict.fromkeys(json.load(open(self.id_order))))
            pos = {i: k for k, i in enumerate(ref)}
            order = sorted(order, key=lambda i: (pos.get(i, len(pos)), order.index(i) if i not in pos else 0))
            log(f"[data] study order taken from {self.id_order.name}")
        self.recs = [{"id": i, "y": int(as_bool(by_id[i].get("gt_hallucinated"))), "hallu_type": by_id[i].get("hallu_type"),
                      "source": i.split("_")[0]} for i in order]
        for r in self.recs:
            if r["hallu_type"] in ("None", "nan", ""):
                r["hallu_type"] = None
        self.id2rec = {r["id"]: r for r in self.recs}
        self.bench_path = None
        self.has_text = False
        log(f"[data] LABELS-ONLY mode: no benchmark text; ids/labels from {src.name} "
            f"({len(self.recs)} studies). Text-probe stages are skipped.")

    def _load_outputs(self):
        self.outputs, self.outputs_rows = {}, {}
        if self.outputs_dir is None:
            log("[data] no outputs dir found"); return
        for key in SYSTEMS_ORDER:
            p = self.outputs_dir / f"{key}_v3.jsonl"
            if not p.exists():
                continue
            rows = load_jsonl(p)
            by_id = {}
            for r in rows:
                by_id[r["id"]] = r                          # last wins, same as analysis code
            missing = [i for i in self.id2rec if i not in by_id]
            if missing:
                log(f"[data] WARNING: {key} lacks outputs for {len(missing)} of {len(self.id2rec)} studies "
                    f"(e.g. {missing[0]}); excluded from this analysis until it is complete")
                continue
            self.outputs[key] = by_id
            self.outputs_rows[key] = rows
        log(f"[data] outputs: {self.outputs_dir}  systems={list(self.outputs)}")

    def scores(self, key, ids):
        o = self.outputs[key]
        y = np.array([int(as_bool(o[i]["gt_hallucinated"])) for i in ids])
        prob = np.array([float(o[i]["pred_prob_hallucinated"]) if o[i].get("pred_prob_hallucinated") not in (None, "None") else np.nan for i in ids])
        pred = np.array([1 if o[i]["pred_label"] == "hallucinated" else 0 for i in ids])
        return y, pred, prob


# ════════════════════════════════════════════════════════════════════════════
# Stages
# ════════════════════════════════════════════════════════════════════════════

TEXT_STAGES = {"reproduce", "chain", "patient", "pairs", "fixed"}

def stage_audit(D: Data, R: dict, args):
    log("\n== AUDIT ==")
    res = {}
    # 1. duplicate ids in the raw model outputs (= the benchmark rows models saw)
    rows = D.outputs_rows.get("medgemma") or next(iter(D.outputs_rows.values()))
    c = collections.Counter(r["id"] for r in rows)
    dup = {k: v for k, v in c.items() if v > 1}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["id"]].append(r)
    conflicting = [k for k in dup if len({str(x["gt_hallucinated"]) for x in by[k]}) > 1]
    res["rows_in_outputs"] = len(rows)
    res["unique_ids"] = len(c)
    res["duplicate_id_count"] = len(dup)
    res["extra_rows_from_duplicates"] = sum(v - 1 for v in dup.values())
    res["duplicate_ids_by_source"] = dict(collections.Counter(k.split("_")[0] for k in dup))
    res["duplicate_ids_with_both_clean_and_hallucinated_copies"] = len(conflicting)
    res["rows_per_system"] = {k: len(v) for k, v in D.outputs_rows.items()}
    res["unique_ids_per_system"] = {k: len(v) for k, v in D.outputs.items()}
    inter = set.intersection(*[set(v) for v in D.outputs.values()]) if D.outputs else set()
    res["unique_id_intersection_all_systems"] = len(inter)
    res["source_counts_unique"] = dict(collections.Counter(r["source"] for r in D.recs))
    res["label_counts_unique"] = dict(collections.Counter(r["y"] for r in D.recs))
    # label consistency benchmark vs outputs
    if "medgemma" in D.outputs:
        mm = sum(1 for r in D.recs if int(as_bool(D.outputs["medgemma"][r["id"]]["gt_hallucinated"])) != r["y"])
        res["label_mismatch_benchmark_vs_outputs"] = mm

    if not getattr(D, "has_text", True):
        R["audit"] = res
        log("  (labels-only: injection-artifact audit skipped)")
        return
    # 2. injection artifacts
    H = [r for r in D.recs if r["y"] == 1]
    sub, cap, nonword = 0, 0, collections.Counter()
    for r in H:
        txt = r["original_report"]
        m = re.search(re.escape(r["original_span"]), txt, re.I)
        s, e = m.start(), m.end()
        if (s > 0 and txt[s - 1].isalpha()) or (e < len(txt) and txt[e].isalpha()):
            sub += 1
            seg = r["report_injected"]
            w = re.search(r"\w*" + re.escape(r["injected_span"]) + r"\w*", seg[max(0, s - 20):s + len(r["injected_span"]) + 20], re.I)
            nonword[(w.group(0).lower() if w else "?")] += 1
        if m.group(0)[:1].isupper():
            cap += 1
    res["n_hallucinated_unique"] = len(H)
    res["substring_injections_inside_longer_word"] = sub
    res["substring_injection_rate"] = round(sub / len(H), 4)
    res["top_created_tokens"] = nonword.most_common(20)
    res["case_artifacts_capitalised_word_replaced_lowercase"] = cap
    res["top_swaps"] = [[f"{t}:{o}->{f}", n] for (t, o, f), n in collections.Counter(
        (r["hallu_type"], r["original_span"], r["injected_span"]) for r in H).most_common(12)]
    res["distinct_swaps_used"] = len({(r["original_span"], r["injected_span"]) for r in H})

    # 3. eligibility
    C = [r for r in D.recs if r["y"] == 0]
    elig_any = [any(D.inject_paper(r["original_report"], t)[1] for t in D.swap_map) for r in C]
    elig_all = [all(D.inject_paper(r["original_report"], t)[1] for t in D.swap_map) for r in C]
    res["clean_reports_eligible_for_any_type"] = round(float(np.mean(elig_any)), 4)
    res["clean_reports_eligible_for_all_three_types"] = round(float(np.mean(elig_all)), 4)
    res["note"] = ("Injection was attempted on the first 50% of shuffled records; failed attempts "
                   "stay 'clean'. So the clean class = never-attempted reports (a random draw) + "
                   "failed attempts (ineligible for the assigned type).")
    # 4. how each non-prompted system actually produced P_ERROR (read from raw_output)
    modes = {}
    for key, rows_k in D.outputs_rows.items():
        mm = [re.search(r"(margin|token_f1)=(-?[\d.]+)", str(r.get("raw_output", ""))) for r in rows_k]
        vals = np.array([float(m.group(2)) for m in mm if m])
        if len(vals):
            modes[key] = {"prompt_mode": rows_k[0].get("prompt_mode"), "score_name": mm[0].group(1) if mm[0] else None,
                          "min": round(float(vals.min()), 4), "median": round(float(np.median(vals)), 4),
                          "max": round(float(vals.max()), 4),
                          "pred_hallucinated_rate": round(float(np.mean([r["pred_label"] == "hallucinated" for r in rows_k])), 4)}
    res["non_prompted_scoring"] = modes
    if "biovil_t" in modes and modes["biovil_t"]["min"] > 0.5:
        res["WARNING_biovil_t"] = ("BioViL-T margins are all in a narrow positive band — consistent with the "
                                   "AttributeError fallback in run_biovil_t (sim_neg = 0.9*sim_pos on a TEXT-only "
                                   "embedding norm). If so, BioViL-T never used the image; rerun or drop it.")
    R["audit"] = res
    for k in ["rows_in_outputs", "unique_ids", "duplicate_id_count", "extra_rows_from_duplicates",
              "duplicate_ids_with_both_clean_and_hallucinated_copies", "unique_id_intersection_all_systems",
              "substring_injection_rate", "case_artifacts_capitalised_word_replaced_lowercase",
              "clean_reports_eligible_for_any_type", "non_prompted_scoring", "WARNING_biovil_t"]:
        log(f"  {k}: {res.get(k)}")


def stage_reproduce(D: Data, R: dict, args):
    log("\n== REPRODUCE EXP 5 (seed 42, analysis-code order) ==")
    texts = [r["report_injected"] for r in D.recs]
    labels = [r["y"] for r in D.recs]
    Xtr, Xte, ytr, yte, rtr, rte = train_test_split(texts, labels, D.recs, test_size=0.25,
                                                    random_state=42, stratify=labels)
    prob, pred, vec, clf = tfidf_lr(Xtr, ytr, Xte, return_model=True)
    m = binary_metrics(yte, pred, prob)
    test_ids = [r["id"] for r in rte]
    json.dump(test_ids, open(D.out_dir / "test_ids_exp5.json", "w"))
    R["reproduce_exp5"] = {**m, "paper_auroc": 0.9183, "n_train": len(ytr), "n_test": len(yte),
                           "reproduced": abs(m["auroc"] - 0.9183) < 0.002}
    R["_exp5_test"] = {"ids": test_ids, "prob": prob.tolist(), "y": list(map(int, yte))}
    log(f"  AUROC {m['auroc']} (paper 0.9183)  MCC {m['mcc']}  n_test={len(yte)}  "
        f"reproduced={R['reproduce_exp5']['reproduced']}")
    if not R["reproduce_exp5"]["reproduced"]:
        log("  [WARN] did not reproduce 0.9183 — record order or sklearn version differs; "
            "paired stage still valid because it uses THESE test ids for every system.")


def stage_paired(D: Data, R: dict, args):
    log("\n== PAIRED COMPARISON ON IDENTICAL IDS ==")
    if not getattr(D, "has_text", True):
        log("  (labels-only: matched TF-IDF comparison skipped; full-set table only)")
        rng = np.random.default_rng(0)
        n_test = int(math.ceil(0.25 * len(D.recs)))
        for _ in range(args.n_boot):        # consume the same draws as the matched comparison,
            rng.integers(0, n_test, n_test)  # so full-set CIs equal those of a full run
        return _paired_full_table(D, R, args, rng, args.n_boot)
    if "_exp5_test" not in R:
        stage_reproduce(D, R, args)
    t = R["_exp5_test"]
    ids, tf_prob, y = t["ids"], np.array(t["prob"]), np.array(t["y"])
    rng = np.random.default_rng(0)
    B = args.n_boot
    boot_idx = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
    rows = {}
    tf_boot = np.array([fast_auc(y[b], tf_prob[b]) for b in boot_idx])
    rows["tfidf_text_only"] = {"auroc": round(fast_auc(y, tf_prob), 4), "auroc_ci95": ci(tf_boot)}
    for key in D.outputs:
        yk, pk, sk = D.scores(key, ids)
        keep = yk == y   # duplicated OpenI ids: a system may have kept a different copy
        n_drop = int((~keep).sum())
        s = np.where(np.isnan(sk), 0.5, sk)
        yy, pp, ss, tp = y[keep], pk[keep], s[keep], tf_prob[keep]
        mb = binary_metrics(yy, pp, ss)
        kidx = np.where(keep)[0]
        pos = -np.ones(len(ids), int); pos[kidx] = np.arange(len(kidx))
        bi = [pos[b][pos[b] >= 0] for b in boot_idx]
        boot = np.array([fast_auc(yy[b], ss[b]) for b in bi])
        tfb = np.array([fast_auc(yy[b], tp[b]) for b in bi])
        diff = tfb - boot
        a1, a2, d, se, p = delong_paired(yy, tp, ss)
        rows[key] = {**mb, "auroc_ci95": ci(boot), "n_ids_dropped_label_mismatch": n_drop,
                     "tfidf_minus_model_auroc": round(d, 4),
                     "tfidf_minus_model_ci95_paired_bootstrap": ci(diff),
                     "delong_p": float(f"{p:.3g}"),
                     "scoring_mode": SCORING_MODE.get(key, "baseline/control")}
        log(f"  {key:38s} n={mb['n']} AUROC {mb['auroc']:.4f} {rows[key]['auroc_ci95']}  "
            f"TF-IDF−model {d:+.4f} {rows[key]['tfidf_minus_model_ci95_paired_bootstrap']}  p={p:.2g}")
    R["paired_2042"] = rows
    _paired_full_table(D, R, args, rng, B)


def _paired_full_table(D, R, args, rng, B):
    """Every system on all unique studies (corrected Table 2 population), bootstrap CIs."""
    log("  -- all unique studies, with bootstrap CIs --")
    all_ids = [r["id"] for r in D.recs]
    full = {}
    yb = None
    boot_full = [rng.integers(0, len(all_ids), len(all_ids)) for _ in range(min(B, 1000))]
    for key in D.outputs:
        yk, pk, sk = D.scores(key, all_ids)
        s = np.where(np.isnan(sk), 0.5, sk)
        if key == "biovil_t" or (yk != np.array([D.id2rec[i]["y"] for i in all_ids])).any():
            pass  # labels come from the system's own kept row; metrics remain internally consistent
        mb = binary_metrics(yk, pk, s)
        mb["auroc_ci95"] = ci([fast_auc(yk[b], s[b]) for b in boot_full])
        mb["mcc_ci95"] = ci([matthews_corrcoef(yk[b], pk[b]) if len(set(pk[b])) > 1 else 0.0 for b in boot_full[:300]])
        mb["ece"] = round(ece(yk, s), 4)
        full[key] = mb
        log(f"  {key:38s} AUROC {mb['auroc']:.4f} {mb['auroc_ci95']}  MCC {mb['mcc']:.4f} {mb['mcc_ci95']}")
    R["unique_8166"] = full


def _split(n, y, seed, groups=None):
    idx = np.arange(n)
    if groups is None:
        return train_test_split(idx, test_size=0.25, random_state=seed, stratify=y)
    g = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr, te = next(g.split(idx, y, groups))
    return tr, te


def stage_chain(D: Data, R: dict, args):
    log(f"\n== ELIMINATION CHAIN over {args.n_seeds} re-split/re-trained seeds ==")
    recs = D.recs
    y = np.array([r["y"] for r in recs])
    inj = [r["report_injected"] for r in recs]
    rep = [r["report_repaired"] for r in recs]
    swap = set(D.swap_vocab)
    broad = swap | BROADER_RADIOLOGY_VOCAB
    src = np.array([r["source"] for r in recs])
    vocab_corpus = sorted(tokens(" ".join(inj[:3000])) - swap)
    out = collections.defaultdict(list)
    for seed in range(args.n_seeds):
        tr, te = _split(len(recs), y, seed)
        T = lambda L: ([L[i] for i in tr], [L[i] for i in te])
        a, b = T(inj); out["exp5_full"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b)[0]))
        a, b = T(rep); out["exp6_grammar_repaired"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b)[0]))
        a, b = T(inj); out["exp7_swap_vocab_excluded"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b, stop_words=swap)[0]))
        rnd = set(np.random.default_rng(seed).choice(vocab_corpus, size=min(len(swap), len(vocab_corpus)), replace=False))
        out["exp7_random_control"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b, stop_words=rnd)[0]))
        out["exp8_swap_plus_broader_excluded"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b, stop_words=broad)[0]))
        # length-only
        lens = np.array([len(strip_words(t, swap).split()) for t in inj]).reshape(-1, 1)
        lr = LogisticRegression(max_iter=1000).fit(lens[tr], y[tr])
        out["exp8_length_only"].append(fast_auc(y[te], lr.predict_proba(lens[te])[:, 1]))
        # Exp 9 (paper) = within-source, broader-excluded
        for s_name in ["openi", "mimiccxr"]:
            idx = np.where(src == s_name)[0]
            tr_s, te_s = train_test_split(idx, test_size=0.25, random_state=seed, stratify=y[idx])
            p = tfidf_lr([inj[i] for i in tr_s], y[tr_s], [inj[i] for i in te_s], stop_words=broad)[0]
            out[f"exp9_within_{s_name}"].append(fast_auc(y[te_s], p))
        if seed % 5 == 0:
            log(f"  seed {seed}: full {out['exp5_full'][-1]:.4f}  vocab-ex {out['exp7_swap_vocab_excluded'][-1]:.4f}")
    res = {k: msd(v) for k, v in out.items()}
    o = {k: np.array(v) for k, v in out.items()}
    res["delta_exp6_vs_exp5"] = msd(o["exp5_full"] - o["exp6_grammar_repaired"])
    res["delta_exp7_vs_exp5"] = msd(o["exp5_full"] - o["exp7_swap_vocab_excluded"])
    res["delta_exp8_vs_exp7"] = msd(o["exp7_swap_vocab_excluded"] - o["exp8_swap_plus_broader_excluded"])
    res["fraction_of_above_chance_gap_explained_by_vocab"] = msd(
        (o["exp5_full"] - o["exp7_swap_vocab_excluded"]) / (o["exp5_full"] - 0.5))
    R["chain"] = res
    for k, v in res.items():
        log(f"  {k:48s} {v['mean']:+.4f} ± {v['sd']:.4f}  {v['ci95_empirical']}")


def stage_patient(D: Data, R: dict, args):
    log("\n== PATIENT-DISJOINT / DUPLICATE CONTROLS ==")
    recs = D.recs
    y = np.array([r["y"] for r in recs])
    inj = [r["report_injected"] for r in recs]
    res = {}
    # MIMIC: id = mimiccxr_{subject}_{study}
    mi = [i for i, r in enumerate(recs) if r["source"] == "mimiccxr"]
    subj = np.array([recs[i]["id"].split("_")[1] for i in mi])
    cnt = collections.Counter(subj)
    res["mimic_n"] = len(mi)
    res["mimic_unique_subjects"] = len(cnt)
    res["mimic_subjects_with_multiple_studies"] = sum(1 for v in cnt.values() if v > 1)
    res["mimic_reports_from_multi_study_subjects"] = int(sum(v for v in cnt.values() if v > 1))
    ym = y[mi]; tm = [inj[i] for i in mi]
    g_auc, r_auc = [], []
    for seed in range(args.n_seeds):
        tr, te = _split(len(mi), ym, seed, groups=subj)
        g_auc.append(fast_auc(ym[te], tfidf_lr([tm[i] for i in tr], ym[tr], [tm[i] for i in te])[0]))
        tr, te = _split(len(mi), ym, seed)
        r_auc.append(fast_auc(ym[te], tfidf_lr([tm[i] for i in tr], ym[tr], [tm[i] for i in te])[0]))
    res["mimic_report_level_split_auroc"] = msd(r_auc)
    res["mimic_subject_grouped_split_auroc"] = msd(g_auc)
    res["mimic_grouped_minus_report_level"] = msd(np.array(g_auc) - np.array(r_auc))
    # Exact-duplicate report text across train/test on the paper's Exp 5 split
    if "_exp5_test" not in R:
        stage_reproduce(D, R, args)
    test_ids = set(R["_exp5_test"]["ids"])
    train_norm = {norm_text(r["report_injected"]) for r in recs if r["id"] not in test_ids}
    te_recs = [r for r in recs if r["id"] in test_ids]
    dup_mask = np.array([norm_text(r["report_injected"]) in train_norm for r in te_recs])
    orig_in_train = np.array([norm_text(r["original_report"]) in train_norm for r in te_recs])
    prob = dict(zip(R["_exp5_test"]["ids"], R["_exp5_test"]["prob"]))
    yt = np.array([r["y"] for r in te_recs]); pt = np.array([prob[r["id"]] for r in te_recs])
    res["exp5_test_reports_with_exact_text_in_train"] = int(dup_mask.sum())
    res["exp5_test_hallucinated_whose_original_text_is_in_train"] = int((orig_in_train & (yt == 1)).sum())
    res["exp5_auroc_excluding_exact_text_duplicates"] = round(fast_auc(yt[~dup_mask], pt[~dup_mask]), 4)
    res["exp5_auroc_excluding_dups_and_originals_in_train"] = round(
        fast_auc(yt[~dup_mask & ~orig_in_train], pt[~dup_mask & ~orig_in_train]), 4)
    # Pooled grouped split (MIMIC subject, OpenI study uid) with exact-text dedup groups
    groups = []
    for r in recs:
        g = ("m_" + r["id"].split("_")[1]) if r["source"] == "mimiccxr" else r["id"]
        groups.append(g)
    # merge groups that share identical normalised original text (boilerplate reports)
    text_group = {}
    merged = []
    for r, g in zip(recs, groups):
        k = hashlib.md5(norm_text(r["original_report"]).encode()).hexdigest()
        text_group.setdefault(k, g)
        merged.append(text_group[k])
    merged = np.array(merged)
    pg = []
    for seed in range(args.n_seeds):
        tr, te = _split(len(recs), y, seed, groups=merged)
        pg.append(fast_auc(y[te], tfidf_lr([inj[i] for i in tr], y[tr], [inj[i] for i in te])[0]))
    res["pooled_patient_and_text_grouped_split_auroc"] = msd(pg)
    R["patient"] = res
    for k, v in res.items():
        log(f"  {k}: {v}")


def stage_pairs(D: Data, R: dict, args):
    log("\n== ELIGIBILITY / COUNTERFACTUAL-PAIR CONTROLS ==")
    recs = D.recs
    swap = set(D.swap_vocab)
    res = {}
    H = [r for r in recs if r["y"] == 1]
    C = [r for r in recs if r["y"] == 0]

    # Construction-aware token set: every token that differs between an original report and its
    # injected version (e.g. lungs/livers, pleural/diaphragml, enlarged/ensmalld) + swap vocab.
    site_tokens = set(swap)
    for r in H:
        a, b = tokens(r["original_report"]), tokens(r["report_injected"])
        site_tokens |= (a ^ b)
    res["n_perturbation_site_tokens"] = len(site_tokens)

    # (A) Counterfactual pairs: clean vs injected version of the SAME report; split by report id.
    texts = [r["original_report"] for r in H] + [r["report_injected"] for r in H]
    yy = np.array([0] * len(H) + [1] * len(H))
    grp = np.array([r["id"] for r in H] * 2)
    A = collections.defaultdict(list)
    for seed in range(args.n_seeds):
        tr, te = _split(len(texts), yy, seed, groups=grp)
        a, b = [texts[i] for i in tr], [texts[i] for i in te]
        A["pairs_full"].append(fast_auc(yy[te], tfidf_lr(a, yy[tr], b)[0]))
        A["pairs_swap_vocab_excluded"].append(fast_auc(yy[te], tfidf_lr(a, yy[tr], b, stop_words=swap)[0]))
        A["pairs_site_tokens_excluded"].append(fast_auc(yy[te], tfidf_lr(a, yy[tr], b, stop_words=site_tokens)[0]))
    res.update({k: msd(v) for k, v in A.items()})

    # (B) On the real benchmark: exclude ALL perturbation-site tokens (train+test, retrained).
    y = np.array([r["y"] for r in recs]); inj = [r["report_injected"] for r in recs]
    B_ = collections.defaultdict(list)
    for seed in range(args.n_seeds):
        tr, te = _split(len(recs), y, seed)
        a, b = [inj[i] for i in tr], [inj[i] for i in te]
        B_["benchmark_swap_vocab_excluded"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b, stop_words=swap)[0]))
        B_["benchmark_site_tokens_excluded"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b, stop_words=site_tokens)[0]))
    res.update({k: msd(v) for k, v in B_.items()})

    # (C) Eligibility-matched clean pool: keep only clean reports that WOULD have been injectable
    # for a type drawn with the same type proportions as the hallucinated class.
    rng = np.random.default_rng(0)
    tprop = collections.Counter(r["hallu_type"] for r in H)
    types = list(tprop); p = np.array([tprop[t] for t in types], float); p /= p.sum()
    C_elig = [r for r in C if D.inject_paper(r["original_report"], rng.choice(types, p=p))[1]]
    res["clean_total"] = len(C); res["clean_eligible_matched"] = len(C_elig)
    sub = H + C_elig
    ys = np.array([r["y"] for r in sub]); ts = [r["report_injected"] for r in sub]
    E = collections.defaultdict(list)
    for seed in range(args.n_seeds):
        tr, te = _split(len(sub), ys, seed)
        a, b = [ts[i] for i in tr], [ts[i] for i in te]
        E["eligible_matched_full"].append(fast_auc(ys[te], tfidf_lr(a, ys[tr], b)[0]))
        E["eligible_matched_swap_vocab_excluded"].append(fast_auc(ys[te], tfidf_lr(a, ys[tr], b, stop_words=swap)[0]))
        E["eligible_matched_site_tokens_excluded"].append(fast_auc(ys[te], tfidf_lr(a, ys[tr], b, stop_words=site_tokens)[0]))
    res.update({k: msd(v) for k, v in E.items()})

    # (D) How many clean reports are ineligible (could never have been injected for their draw)?
    el = np.array([1 if D.inject_paper(r["original_report"], rng.choice(types, p=p))[1] else 0 for r in C])
    res["clean_ineligible_fraction"] = round(1 - float(el.mean()), 4)
    R["pairs"] = res
    for k, v in res.items():
        log(f"  {k}: {v}")


def stage_fixed(D: Data, R: dict, args):
    log("\n== FIXED INJECTOR (word boundary + case preserving) ==")
    inj_fix = make_inject(D.swap_map, word_boundary=True, preserve_case=True)
    swap = set(D.swap_vocab)
    recs, lost = [], 0
    for r in D.recs:
        r2 = {k: r[k] for k in ("id", "source", "img_path", "original_report")}
        if r["y"] == 1:
            new, o, f = inj_fix(r["original_report"], r["hallu_type"])
            if o:
                r2.update(hallucinated=True, hallu_type=r["hallu_type"], original_span=o, injected_span=f, report=new)
            else:
                lost += 1
                r2.update(hallucinated=False, hallu_type=None, original_span=None, injected_span=None, report=r["original_report"])
        else:
            r2.update(hallucinated=False, hallu_type=None, original_span=None, injected_span=None, report=r["original_report"])
        recs.append(r2)
    with open(D.out_dir / "benchmark_fixed_injector.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    y = np.array([int(r["hallucinated"]) for r in recs]); t = [r["report"] for r in recs]
    site = set(swap)
    for r in recs:
        if r["hallucinated"]:
            site |= tokens(r["original_report"]) ^ tokens(r["report"])
    out = collections.defaultdict(list)
    for seed in range(args.n_seeds):
        tr, te = _split(len(recs), y, seed)
        a, b = [t[i] for i in tr], [t[i] for i in te]
        out["fixed_full"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b)[0]))
        out["fixed_swap_vocab_excluded"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b, stop_words=swap)[0]))
        out["fixed_site_tokens_excluded"].append(fast_auc(y[te], tfidf_lr(a, y[tr], b, stop_words=site)[0]))
    res = {k: msd(v) for k, v in out.items()}
    res["hallucinated_lost_to_word_boundary"] = lost
    res["n_hallucinated_fixed"] = int(y.sum())
    res["n_site_tokens_fixed"] = len(site)
    R["fixed_injector"] = res
    for k, v in res.items():
        log(f"  {k}: {v}")


def stage_metric(D: Data, R: dict, args):
    log("\n== METRIC: threshold-free Discrimination on 8,166 unique IDs ==")
    ids = [r["id"] for r in D.recs]
    res = {}
    for key in D.outputs:
        y, pred, prob = D.scores(key, ids)
        prob = np.where(np.isnan(prob), 0.5, prob)
        m = binary_metrics(y, pred, prob)
        mcc, f1 = m["mcc"], m["f1"]
        types = {}
        for t in ("object", "attribute", "relational"):
            sel = np.array([D.id2rec[i]["hallu_type"] == t for i in ids])
            types[t] = float(pred[sel].mean()) if sel.any() else float("nan")
        trec = float(np.nanmean(list(types.values())))
        e = ece(y, prob)
        d_old = math.sqrt(max(0, (mcc + 1) / 2) * max(0, f1))
        d_new = max(mcc, 0) * f1
        res[key] = {"mcc": mcc, "f1": f1, "ece": round(e, 4), "type_recall_macro": round(trec, 4),
                    "disc_paper": round(d_old, 4), "disc_threshold_free": round(d_new, 4),
                    "halluscore_paper": round(0.5 * d_old + 0.3 * (1 - e) + 0.2 * trec, 4),
                    "halluscore_gated_0.05": round(0.5 * (d_old if mcc >= 0.05 else 0) + 0.3 * (1 - e) + 0.2 * trec, 4),
                    "halluscore_threshold_free": round(0.5 * d_new + 0.3 * (1 - e) + 0.2 * trec, 4)}
        log(f"  {key:38s} MCC {mcc:+.4f}  disc {d_old:.4f} -> tf {d_new:.4f}  HS {res[key]['halluscore_paper']:.4f} -> {res[key]['halluscore_threshold_free']:.4f}")
    R["metric"] = res


def stage_metricval(D: Data, R: dict, args):
    """HalluScore validation: degenerate-classifier battery, bootstrap CIs, and a
    threshold-free qualification rule (MCC 95% lower bound > 0). The tau=0.05 gate
    was fixed on the original (v1) predictions; on v1.1 it is applied unchanged,
    i.e. evaluated on predictions not used to choose it."""
    log("\n== METRIC VALIDATION: degenerate battery + bootstrap ==")
    ids = [r["id"] for r in D.recs]
    y = np.array([r["y"] for r in D.recs])
    types = [D.id2rec[i]["hallu_type"] for i in ids]
    rng = np.random.default_rng(0)

    def scores(pred, prob):
        m = binary_metrics(y, pred, prob)
        tr = [float(pred[[t == k for k in types]].mean()) for t in ("object", "attribute", "relational")]
        trec = float(np.nanmean(tr)); e = ece(y, prob)
        d_old = math.sqrt(max(0, (m["mcc"] + 1) / 2) * max(0, m["f1"]))
        d_new = max(m["mcc"], 0) * m["f1"]
        return {**m, "bal_acc": round(float(balanced_accuracy_score(y, pred)), 4), "ece": round(e, 4),
                "type_recall": round(trec, 4),
                "hs_paper": round(0.5 * d_old + 0.3 * (1 - e) + 0.2 * trec, 4),
                "hs_gated_0.05": round(0.5 * (d_old if m["mcc"] >= 0.05 else 0) + 0.3 * (1 - e) + 0.2 * trec, 4),
                "hs_threshold_free": round(0.5 * d_new + 0.3 * (1 - e) + 0.2 * trec, 4)}

    systems = {}
    for key in D.outputs:
        yk, pk, sk = D.scores(key, ids)
        if (yk != y).any():
            continue
        systems[key] = (pk, np.where(np.isnan(sk), 0.5, sk))
    prior = y.mean()
    systems["DEG_constant_hallucinated"] = (np.ones_like(y), np.ones(len(y)))
    systems["DEG_constant_faithful"] = (np.zeros_like(y), np.zeros(len(y)))
    rs = rng.random(len(y))
    systems["DEG_random_score"] = ((rs >= 0.5).astype(int), rs)
    pr = (rng.random(len(y)) < prior).astype(int)
    systems["DEG_prior_matched_random"] = (pr, np.where(pr == 1, prior, 1 - prior))
    if "medgemma" in systems:
        perm = rng.permutation(len(y))
        systems["DEG_medgemma_predictions_permuted"] = (systems["medgemma"][0][perm], systems["medgemma"][1][perm])
    near = (rng.random(len(y)) < 0.97).astype(int)
    systems["DEG_97pct_hallucinated"] = (near, np.where(near == 1, 0.9, 0.1))

    B = min(args.n_boot, 500)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(B)]
    res = {}
    for k, (pk, sk) in systems.items():
        r = scores(pk, sk)
        mcc_b = [matthews_corrcoef(y[b], pk[b]) if len(set(pk[b])) > 1 else 0.0 for b in boots]
        r["mcc_ci95"] = ci(mcc_b)
        r["qualifies_mcc_lower_bound_gt_0"] = bool(r["mcc_ci95"][0] is not None and r["mcc_ci95"][0] > 0)
        res[k] = r
        log(f"  {k:38s} MCC {r['mcc']:+.3f} {r['mcc_ci95']}  qual={r['qualifies_mcc_lower_bound_gt_0']!s:5s} "
            f"HS paper {r['hs_paper']:.3f}  gated {r['hs_gated_0.05']:.3f}  tf {r['hs_threshold_free']:.3f}")
    deg = {k: v for k, v in res.items() if k.startswith("DEG_")}
    real = {k: v for k, v in res.items() if not k.startswith("DEG_") and k in
            ("medgemma", "qwen25_vl", "llava15", "phi3_vision", "chexagent", "blip2", "biomedclip")}
    summ = {}
    for col in ("hs_paper", "hs_gated_0.05", "hs_threshold_free"):
        best_deg = max(v[col] for v in deg.values())
        summ[col] = {"best_degenerate": best_deg,
                     "real_vlms_beaten_by_a_degenerate": [k for k, v in real.items() if v[col] < best_deg],
                     "top_real": max(real, key=lambda k: real[k][col]) if real else None}
    R["metricval"] = {"systems": res, "summary": summ}
    for col, v in summ.items():
        log(f"  [{col}] best degenerate {v['best_degenerate']:.3f}; real VLMs below it: {v['real_vlms_beaten_by_a_degenerate']}")


def stage_gpu(D: Data, R: dict, args):
    log("\n== GPU: zero-shot no-image / blank-image ==")
    from vllm import LLM, SamplingParams
    from PIL import Image

    def parse(raw):
        m = VERDICT_RE.search(raw.strip())
        if m:
            return {"pred_label": "faithful" if m.group(1).upper() == "YES" else "hallucinated",
                    "pred_prob_hallucinated": max(0.0, min(1.0, float(m.group(2)))), "parse_ok": True}
        return {"pred_label": "unknown", "pred_prob_hallucinated": None, "parse_ok": False}

    # Use each model's own chat template via llm.chat(): avoids hand-written
    # image placeholders / double <bos>, which differ across vLLM versions.
    def conv(prompt, image=None):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image_pil", "image_pil": image})
        return [{"role": "user", "content": content}]

    blank = Image.new("RGB", (640, 640), (0, 0, 0))
    recs = D.recs[:args.gpu_limit] if args.gpu_limit else D.recs
    sfx = "_smoketest" if args.gpu_limit else ""
    jobs = [("medgemma", args.medgemma_dir), ("qwen25_vl", args.qwen_dir)]
    outdir = D.outputs_dir
    for key, mdir in jobs:
        if not mdir:
            continue
        llm = LLM(model=str(mdir), dtype="bfloat16", max_model_len=4096, tensor_parallel_size=1,
                  limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.85,
                  disable_log_stats=True, enforce_eager=True)
        sp = SamplingParams(temperature=0, max_tokens=100)
        for mode in ("noimage", "blankimage"):
            name = f"{key}_{mode}"
            if mode == "noimage":
                convs = [conv(PROMPT_NOIMAGE.format(report=r["report_injected"])) for r in recs]
            else:
                convs = [conv(PROMPT_STANDARD.format(report=r["report_injected"]), blank) for r in recs]
            prompts = convs
            t0 = time.time()
            outs = llm.chat(convs, sampling_params=sp, use_tqdm=True)
            with open(outdir / f"{name}_v3{sfx}.jsonl", "w") as f:
                for r, o in zip(recs, outs):
                    raw = o.outputs[0].text.strip()
                    f.write(json.dumps({"id": r["id"], "model": name, "prompt_mode": mode,
                                        "gt_hallucinated": bool(r["y"]), "hallu_type": r["hallu_type"],
                                        "raw_output": raw, **parse(raw)}) + "\n")
            ok = sum(1 for o in outs if VERDICT_RE.search(o.outputs[0].text))
            log(f"  {name}: {len(prompts)} samples in {time.time()-t0:.0f}s  parse_ok {ok}/{len(prompts)}")
            log(f"    example: {outs[0].outputs[0].text.strip()[:160]}")
        del llm
        try:
            import torch, gc
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
    if args.gpu_limit:
        log("  smoke test done — check parse_ok and the examples above, then rerun without --gpu_limit")
        return
    D._load_outputs()
    stage_paired(D, R, args)


# ════════════════════════════════════════════════════════════════════════════
# Report
# ════════════════════════════════════════════════════════════════════════════
def fmt(v):
    if isinstance(v, dict) and "mean" in v:
        return f"{v['mean']:.4f} ± {v['sd']:.4f} [{v['ci95_empirical'][0]}, {v['ci95_empirical'][1]}]"
    return str(v)


def write_report(D: Data, R: dict, args):
    L = ["# SAFER rebuttal experiments — results", "",
         f"Benchmark: `{D.bench_path}`  ·  outputs: `{D.outputs_dir}`  ·  seeds: {args.n_seeds}  ·  bootstrap: {args.n_boot}", ""]
    if "audit" in R:
        a = R["audit"]
        L += ["## Data audit", "",
              f"- Rows scored per model: {a['rows_in_outputs']}; unique IDs: {a['unique_ids']}; "
              f"{a['duplicate_id_count']} IDs repeated ({a['extra_rows_from_duplicates']} extra rows, sources {a['duplicate_ids_by_source']}); "
              f"{a['duplicate_ids_with_both_clean_and_hallucinated_copies']} of them have both a clean and a hallucinated copy.",
              f"- Unique-ID intersection across all systems: {a['unique_id_intersection_all_systems']}."]
        if "substring_injections_inside_longer_word" in a:   # absent in labels-only mode
            L += [f"- Injections landing inside a longer word: {a['substring_injections_inside_longer_word']} / {a['n_hallucinated_unique']} "
                  f"({a['substring_injection_rate']:.1%}). Top created tokens: {a['top_created_tokens'][:10]}",
                  f"- Capitalised word replaced by lowercase swap: {a['case_artifacts_capitalised_word_replaced_lowercase']}.",
                  f"- Distinct (orig→fake) swaps actually used: {a['distinct_swaps_used']}. Top: {a['top_swaps'][:6]}",
                  f"- Clean reports eligible for ≥1 type: {a['clean_reports_eligible_for_any_type']}; for all 3: {a['clean_reports_eligible_for_all_three_types']}."]
        L += [
              f"- Non-prompted scoring (from raw_output): {a.get('non_prompted_scoring')}",
              f"- {a.get('WARNING_biovil_t', '')}", ""]
    if "reproduce_exp5" in R:
        r = R["reproduce_exp5"]
        L += [f"## Exp 5 reproduction\nAUROC {r['auroc']} (paper 0.9183), MCC {r['mcc']}, n_test {r['n_test']} — reproduced: **{r['reproduced']}**", ""]
    if "paired_2042" in R:
        L += ["## Identical 2,042 test IDs (paired)", "",
              "| System | Scoring | AUROC [95% CI] | MCC | TF-IDF − system [paired 95% CI] | DeLong p |", "|---|---|---|---|---|---|"]
        tf = R["paired_2042"]["tfidf_text_only"]
        L.append(f"| TF-IDF text-only | supervised, no image | {tf['auroc']} {tf['auroc_ci95']} | — | — | — |")
        for k, v in R["paired_2042"].items():
            if k == "tfidf_text_only":
                continue
            L.append(f"| {k} | {v['scoring_mode']} | {v['auroc']} {v['auroc_ci95']} | {v['mcc']} | "
                     f"{v['tfidf_minus_model_auroc']:+.4f} {v['tfidf_minus_model_ci95_paired_bootstrap']} | {v['delong_p']} |")
        L.append("")
    if "unique_8166" in R:
        L += ["## All 8,166 unique IDs (corrected Table 2 population)", "",
              "| System | Acc | F1 | MCC [95% CI] | AUROC [95% CI] | ECE | Recall | Spec |", "|---|---|---|---|---|---|---|---|"]
        for k, v in R["unique_8166"].items():
            L.append(f"| {k} | {v['acc']} | {v['f1']} | {v['mcc']} {v['mcc_ci95']} | {v['auroc']} {v['auroc_ci95']} | {v['ece']} | {v['recall']} | {v['specificity']} |")
        L.append("")
    if "chain" in R and "pairs" in R:
        full = R["chain"]["exp5_full"]["mean"]; vx = R["chain"]["exp7_swap_vocab_excluded"]["mean"]
        st = R["pairs"]["benchmark_site_tokens_excluded"]["mean"]; em = R["pairs"]["eligible_matched_site_tokens_excluded"]["mean"]
        gap = full - 0.5
        L += ["## Decomposition of the above-chance text-only gap", "",
              f"| Step | AUROC | Share of gap ({gap:.3f}) |", "|---|---|---|",
              f"| Full text (Exp 5) | {full:.4f} | — |",
              f"| − closed swap vocabulary (50 words) | {vx:.4f} | {(full-vx)/gap:.1%} |",
              f"| − perturbation-site tokens (substring artefacts: livers, diaphragml, ensmalld, …) | {st:.4f} | {(vx-st)/gap:.1%} |",
              f"| − eligibility mismatch (clean pool restricted to injectable reports) | {em:.4f} | {(st-em)/gap:.1%} |",
              f"| Unexplained | — | {(em-0.5)/gap:.1%} |", ""]
    for sec, title in [("chain", "Elimination chain (mean ± SD [2.5, 97.5 pct] over re-split+re-trained seeds)"),
                       ("patient", "Patient-disjoint and duplicate controls"),
                       ("pairs", "Eligibility / counterfactual-pair controls"),
                       ("fixed_injector", "Fixed injector (word boundary + case preserving)"),
                       ]:
        if sec in R:
            L += [f"## {title}", ""] + [f"- **{k}**: {fmt(v)}" for k, v in R[sec].items()] + [""]
    if "metric" in R:
        L += ["## Threshold-free Discrimination (8,166 unique IDs)", "",
              "| System | MCC | F1 | Disc (paper) | Disc max(MCC,0)·F1 | HalluScore paper | gated τ=.05 | threshold-free |", "|---|---|---|---|---|---|---|---|"]
        for k, v in R["metric"].items():
            L.append(f"| {k} | {v['mcc']} | {v['f1']} | {v['disc_paper']} | {v['disc_threshold_free']} | {v['halluscore_paper']} | {v['halluscore_gated_0.05']} | {v['halluscore_threshold_free']} |")
        L.append("")
    (D.out_dir / "rebuttal_report.md").write_text("\n".join(L))
    clean = {k: v for k, v in R.items() if not k.startswith("_")}
    json.dump(clean, open(D.out_dir / "rebuttal_results.json", "w"), indent=2, default=str)
    log(f"\n[written] {D.out_dir/'rebuttal_report.md'}\n[written] {D.out_dir/'rebuttal_results.json'}")


def set_process_title(title: str):
    """Rename this process in ps/top/htop/nvtop. Uses setproctitle (rewrites cmdline + comm);
    falls back to prctl(PR_SET_NAME), which only changes the 15-char comm name."""
    try:
        import setproctitle
        setproctitle.setproctitle(title)
        log(f"[proc] title set to '{title}' (setproctitle)")
        return
    except ImportError:
        pass
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(15, title.encode()[:15], 0, 0, 0)   # 15 = PR_SET_NAME
        log(f"[proc] comm set to '{title[:15]}' (prctl; pip install setproctitle for the full name)")
    except Exception as e:
        log(f"[proc] could not set title: {e}")


def analysis_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="repo root containing code/ and results/ (or results-2/)")
    ap.add_argument("--stages", default="audit,reproduce,paired,chain,patient,pairs,fixed,metric")
    ap.add_argument("--n_seeds", type=int, default=30, help="re-split/re-train repetitions")
    ap.add_argument("--n_boot", type=int, default=2000, help="bootstrap resamples for paired CIs")
    ap.add_argument("--proc_title", default=None,
                    help="process name shown in ps/htop/nvtop, e.g. VLLM::EngineCore")
    ap.add_argument("--rexerr_gpu", default=None, help="(internal) run zero-shot MedGemma on ReXErr")
    ap.add_argument("--rexval_gpu", default=None, help="(internal) run zero-shot MedGemma on ReXVal")
    ap.add_argument("--rexerr_pairs", type=int, default=1000)
    ap.add_argument("--bench", default=None, help="benchmark jsonl relative to root (default: auto)")
    ap.add_argument("--outputs", default=None, help="model-output dir relative to root (default: auto)")
    ap.add_argument("--out_dir", default=None, help="where to write results (default results/rebuttal)")
    ap.add_argument("--id_order", default=None,
                    help="labels-only mode: file (.jsonl or JSON list of ids) giving the benchmark's study "
                         "order, so bootstrap CIs match a run with benchmark text")
    ap.add_argument("--injector", default="v1", choices=["v1", "v11"],
                    help="v11 = word-boundary, case-preserving injector (SAFER v1.1 benchmark)")
    ap.add_argument("--fresh", action="store_true", help="ignore results from earlier invocations")
    ap.add_argument("--gpu", action="store_true", help="also run zero-shot no-image / blank-image VLMs")
    ap.add_argument("--gpu_limit", type=int, default=0,
                    help="smoke test: run only the first N samples (writes *_smoketest.jsonl)")
    ap.add_argument("--medgemma_dir", type=Path, default=None)
    ap.add_argument("--qwen_dir", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.proc_title:
        set_process_title(args.proc_title)
    D = Data(args.root.resolve(), bench=args.bench, outputs=args.outputs,
             out_dir=args.out_dir, injector=args.injector, id_order=args.id_order)
    R: dict = {}
    prev = D.out_dir / "rebuttal_results.json"
    if prev.exists() and not args.fresh:   # accumulate across separate invocations
        R.update(json.load(open(prev)))
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if not D.has_text:
        skipped = [s for s in stages if s in TEXT_STAGES]
        stages = [s for s in stages if s not in TEXT_STAGES]
        if skipped:
            log(f"[labels-only] skipping text stages: {skipped}")
    fns = {"audit": stage_audit, "reproduce": stage_reproduce, "paired": stage_paired,
           "chain": stage_chain, "patient": stage_patient, "pairs": stage_pairs,
           "fixed": stage_fixed, "metric": stage_metric, "metricval": stage_metricval}
    for s in stages:
        t0 = time.time()
        fns[s](D, R, args)
        log(f"  [{s}] {time.time()-t0:.0f}s")
        write_report(D, R, args)
    if args.rexerr_gpu:
        rexerr_gpu(args.root.resolve(), Path(args.rexerr_gpu), args.medgemma_dir, n_pairs=args.rexerr_pairs,
                   out=args.root.resolve() / "results" / "run_all" / "rexerr_gpu.json")
    if args.rexval_gpu:
        rexval_gpu(args.root.resolve(), Path(args.rexval_gpu), args.medgemma_dir,
                   out=args.root.resolve() / "results" / "run_all" / "rexval_gpu.json")
    if args.gpu:
        stage_gpu(D, R, args)
        if not args.gpu_limit:
            write_report(D, R, args)




# ════════════════════════════════════════════════════════════════════════════
# SAFER v1.1  (word-boundary, case-preserving re-injection)
# ════════════════════════════════════════════════════════════════════════════
V11_MODELS = ["medgemma", "qwen25_vl", "llava15", "phi3_vision", "chexagent", "blip2", "biomedclip"]
V11_BASELINES = ["text_only_baseline", "random", "constant_faithful",
                 "shuffled_image_baseline_medgemma", "shuffled_image_baseline_qwen25_vl"]
DETERMINISTIC = set(V11_MODELS) | {"text_only_baseline", "constant_faithful"}


class V11Paths:
    def __init__(self, root: Path):
        self.root = root
        self.v1_bench = first_existing(root, ["datasets/processed/benchmark_multi_v1.jsonl",
                                              "data/v1/processed/benchmark_multi_v1.jsonl"])
        self.v11_dir = root / "datasets/processed_v11"
        self.v11_bench = self.v11_dir / "benchmark_multi_v1.jsonl"
        self.v1_out = first_existing(root, ["results-2/outputs", "results/v1/outputs"])
        self.v11_out = root / "results-v11/outputs"
        self.cfg = root / "code/v1/config.yaml"
        self.anchors = self.v11_dir / "anchor_ids.json"
        self.changed = self.v11_dir / "changed_ids.json"
        self.infer_dir = root / "code/v1/02_inference"


def _last_per_id(rows):
    d = {}
    for r in rows:
        d[r["id"]] = r
    return d


def v11_prepare(P: V11Paths, seed_models=None):
    if P.v1_bench is None:
        raise SystemExit("v1 benchmark (datasets/processed/benchmark_multi_v1.jsonl) not found — "
                         "build it with code/v1/01_data_prep/build_benchmark_multi.py")
    sm = load_swap_map(P.root)
    old = make_inject(sm, False, False)
    new = make_inject(sm, True, True)
    v1 = list(_last_per_id(load_jsonl(P.v1_bench)).values())
    P.v11_dir.mkdir(parents=True, exist_ok=True)
    changed, flips, out = [], 0, []
    for r in v1:
        r2 = dict(r)
        if as_bool(r.get("hallucinated")):
            t_old, _, _ = old(r["original_report"], r["hallu_type"])
            assert t_old == r["report"], f"v1 reconstruction mismatch for {r['id']}"
            t_new, o, f = new(r["original_report"], r["hallu_type"])
            if o:
                r2.update(report=t_new, original_span=o, injected_span=f)
            else:
                r2.update(report=r["original_report"], hallucinated=False, hallu_type=None,
                          original_span=None, injected_span=None)
                flips += 1
            if r2["report"] != r["report"] or as_bool(r2["hallucinated"]) != as_bool(r["hallucinated"]):
                changed.append(r["id"])
        r2["safer_version"] = "v1.1"
        out.append(r2)
    with open(P.v11_bench, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    cs = set(changed)
    unchanged = [r["id"] for r in out if r["id"] not in cs]
    import random as _random
    anchors = sorted(_random.Random(0).sample(unchanged, min(200, len(unchanged))))
    json.dump(sorted(changed), open(P.changed, "w"))
    json.dump(anchors, open(P.anchors, "w"))
    log(f"[v1.1] {len(out)} studies; changed {len(changed)} (label flips {flips}); anchors {len(anchors)}")
    P.v11_out.mkdir(parents=True, exist_ok=True)
    skip = cs | set(anchors)
    for key in (seed_models or (V11_MODELS + V11_BASELINES)):
        src, dst = P.v1_out / f"{key}_v3.jsonl", P.v11_out / f"{key}_v3.jsonl"
        if not src.exists():
            log(f"  [seed] no v1 output for {key}; it will run in full"); continue
        rows = _last_per_id(load_jsonl(src))
        n = 0
        with open(dst, "w") as f:
            for r in out:
                if r["id"] in skip or r["id"] not in rows:
                    continue
                f.write(json.dumps(rows[r["id"]]) + "\n"); n += 1
        log(f"  [seed] {key}: {n} reused from v1, {len(out) - n} to run")
    return {"n": len(out), "changed": len(changed), "label_flips": flips, "anchors": len(anchors),
            "hallucinated": sum(as_bool(r["hallucinated"]) for r in out)}


class ConfigSwitch:
    """Points code/v1/config.yaml at v1.1 for the duration of a with-block; always restores."""
    def __init__(self, P: V11Paths):
        self.P = P
        self.bak = P.cfg.with_suffix(".yaml.v1backup")

    def __enter__(self):
        if self.bak.exists():   # left over from an interrupted run: restore first
            self.P.cfg.write_text(self.bak.read_text())
        s = self.P.cfg.read_text()
        self.bak.write_text(s)
        for k, v in {"data_processed": "datasets/processed_v11", "outputs": "results-v11/outputs",
                     "metrics": "results-v11/metrics"}.items():
            s, n = re.subn(rf'(^\s+{k}:\s*)"[^"]*"', rf'\g<1>"{v}"', s, count=1, flags=re.M)
            if n != 1:
                raise SystemExit(f"config.yaml: paths.{k} not found")
        self.P.cfg.write_text(s)
        log("[config] -> v1.1")
        return self

    def __exit__(self, *exc):
        self.P.cfg.write_text(self.bak.read_text())
        self.bak.unlink()
        log("[config] restored -> v1")
        return False


def v11_status(P: V11Paths):
    bench = _last_per_id(load_jsonl(P.v11_bench))
    anchors = json.load(open(P.anchors))
    res = {}
    for key in V11_MODELS + V11_BASELINES:
        p = P.v11_out / f"{key}_v3.jsonl"
        if not p.exists():
            res[key] = {"rows": 0, "missing": len(bench)}; continue
        o = _last_per_id(load_jsonl(p))
        r = {"rows": len(o), "missing": len(set(bench) - set(o))}
        v1p = P.v1_out / f"{key}_v3.jsonl"
        if v1p.exists():
            v1 = _last_per_id(load_jsonl(v1p))
            n = agree = close = 0
            for i in anchors:
                if i in o and i in v1:
                    n += 1
                    agree += o[i]["pred_label"] == v1[i]["pred_label"]
                    a, b = o[i].get("pred_prob_hallucinated"), v1[i].get("pred_prob_hallucinated")
                    close += (a is None and b is None) or (a is not None and b is not None and abs(float(a) - float(b)) < 0.01)
            r.update(anchors_compared=n, anchor_verdict_agreement=round(agree / n, 4) if n else None,
                     anchor_prob_agreement=round(close / n, 4) if n else None)
        res[key] = r
    return res


# ════════════════════════════════════════════════════════════════════════════
# External text-only probe (optional; any benchmark with text + labels)
# ════════════════════════════════════════════════════════════════════════════
def external_probe(path: Path, text_col=None, label_col=None, clean_col=None, error_col=None,
                   group_col=None, n_seeds=30):
    rows = load_jsonl(path) if path.suffix == ".jsonl" else None
    if rows is None:
        import csv
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    res = {"file": path.name, "n_rows": len(rows)}
    if clean_col and error_col:       # paired format: one clean and one erroneous version per row
        texts, y, g = [], [], []
        for i, r in enumerate(rows):
            if r.get(clean_col) and r.get(error_col):
                texts += [r[clean_col], r[error_col]]; y += [0, 1]
                gid = r.get(group_col) if group_col else i
                g += [gid, gid]
        y = np.array(y); g = np.array(g); mode = "paired (split by row)"
    else:
        texts = [r[text_col] for r in rows if r.get(text_col) is not None and str(r.get(label_col, "")) != ""]
        y = np.array([int(float(r[label_col]) > 0) for r in rows if r.get(text_col) is not None and str(r.get(label_col, "")) != ""])
        g = np.array([r[group_col] for r in rows if r.get(text_col) is not None]) if group_col else None
        mode = "labelled"
    aucs = []
    for seed in range(n_seeds):
        tr, te = _split(len(texts), y, seed, groups=g)
        aucs.append(fast_auc(y[te], tfidf_lr([texts[i] for i in tr], y[tr], [texts[i] for i in te])[0]))
    res.update(mode=mode, n_texts=len(texts), positives=int(y.sum()), tfidf_auroc=msd(aucs))
    log(f"[external] {path.name} {mode}: TF-IDF AUROC {res['tfidf_auroc']['mean']} ± {res['tfidf_auroc']['sd']}")
    return res



# ════════════════════════════════════════════════════════════════════════════
# External generalisation test: ReXErr-v1 (LLM-injected, open-vocabulary errors)
# ════════════════════════════════════════════════════════════════════════════
def _read_csv_rows(path, limit=None):
    import csv
    csv.field_size_limit(10**8)
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            rows.append(r)
            if limit and len(rows) >= limit:
                break
    return rows


def _pick(cols, *must, avoid=()):
    for c in cols:
        lc = c.lower()
        if all(m in lc for m in must) and not any(a in lc for a in avoid):
            return c
    return None


def _rexerr_files(rdir: Path, level: str):
    d = rdir / f"ReXErr-{level}-level"
    files = sorted(d.glob("*.csv")) if d.exists() else sorted(rdir.glob(f"*{level}*level*.csv"))
    return {f.stem.split("_")[-1]: f for f in files}


def _mimic_jpg(root: Path, subject, study, dicom):
    base = first_existing(root, ["datasets/raw/mimiccxr/official_data_iccv_final/files",
                                 "datasets/raw/mimiccxr/files", "datasets/raw/mimic-cxr-jpg/files"])
    if base is None or not subject or not study or not dicom:
        return None
    subject = str(subject).split(".")[0]; study = str(study).split(".")[0]
    for did in [x.strip() for x in str(dicom).split(",")]:
        p = base / f"p{subject[:2]}" / f"p{subject}" / f"s{study}" / f"{did}.jpg"
        if p.exists():
            return p
    return None


def rexerr_text(root: Path, rdir: Path, n_seeds=10, max_reports=20000, out=None):
    """Text-only probe on ReXErr-v1: original vs error-injected version of the same report,
    split by subject so a pair (and a patient) never straddles train/test."""
    res = {}
    files = _rexerr_files(rdir, "report")
    if not files:
        raise SystemExit(f"no ReXErr report-level CSVs under {rdir}")
    rows = []
    for split in ("train", "val", "test"):
        if split in files:
            rows += _read_csv_rows(files[split])
    cols = list(rows[0].keys())
    c_orig = _pick(cols, "original", avoid=("sentence",)) or _pick(cols, "original")
    c_err = _pick(cols, "error", "report") or _pick(cols, "error", avoid=("type", "sampled", "present", "sentence"))
    c_subj = _pick(cols, "subject")
    c_types = _pick(cols, "error", "sampled") or _pick(cols, "error", "type")
    log(f"[rexerr] report-level columns: {cols}")
    log(f"[rexerr] using original={c_orig!r} error={c_err!r} subject={c_subj!r} types={c_types!r}")
    rows = [r for r in rows if r.get(c_orig) and r.get(c_err) and r[c_orig].strip() != r[c_err].strip()]
    rng = np.random.default_rng(0)
    if max_reports and len(rows) > max_reports:
        rows = [rows[i] for i in sorted(rng.choice(len(rows), max_reports, replace=False))]
    texts = [r[c_orig] for r in rows] + [r[c_err] for r in rows]
    y = np.array([0] * len(rows) + [1] * len(rows))
    groups = np.array([r.get(c_subj) or str(i) for i, r in enumerate(rows)] * 2)
    lens = np.array([len(t.split()) for t in texts]).reshape(-1, 1)
    n = len(rows)
    full, length, editx, nvocab = [], [], [], []
    for seed in range(n_seeds):
        tr, te = _split(len(texts), y, seed, groups=groups)
        full.append(fast_auc(y[te], tfidf_lr([texts[i] for i in tr], y[tr], [texts[i] for i in te])[0]))
        lr = LogisticRegression(max_iter=1000).fit(lens[tr], y[tr])
        length.append(fast_auc(y[te], lr.predict_proba(lens[te])[:, 1]))
        # open-vocabulary analogue of Experiment 7: exclude every token that differs between an
        # original and its error version in the TRAINING pairs (no test information used)
        edit_vocab = set()
        for i in {j % n for j in tr}:
            edit_vocab |= tokens(texts[i]) ^ tokens(texts[i + n])
        nvocab.append(len(edit_vocab))
        editx.append(fast_auc(y[te], tfidf_lr([texts[i] for i in tr], y[tr], [texts[i] for i in te],
                                              stop_words=edit_vocab)[0]))
    res["report_level"] = {"n_pairs": len(rows), "columns": {"original": c_orig, "error": c_err,
                           "subject": c_subj, "types": c_types},
                           "tfidf_auroc": msd(full), "length_only_auroc": msd(length),
                           "edit_vocab_excluded_auroc": msd(editx), "edit_vocab_size": int(np.mean(nvocab))}
    log(f"[rexerr] report-level pairs={len(rows)}  TF-IDF {fmt(res['report_level']['tfidf_auroc'])}  "
        f"length-only {fmt(res['report_level']['length_only_auroc'])}  "
        f"edit-vocab excluded ({int(np.mean(nvocab))} tokens) {fmt(res['report_level']['edit_vocab_excluded_auroc'])}")

    # sentence level: per-error-type detectability from text alone
    sfiles = _rexerr_files(rdir, "sentence")
    if sfiles:
        srows = []
        for split in ("train", "val", "test"):
            if split in sfiles:
                srows += _read_csv_rows(sfiles[split], limit=max_reports * 10)
        scol = list(srows[0].keys())
        so, se = _pick(scol, "original", "sentence"), _pick(scol, "error", "sentence")
        sp, st = _pick(scol, "error", "present"), _pick(scol, "error", "type")
        ss = _pick(scol, "subject")
        pairs = [r for r in srows if r.get(so) and r.get(se) and str(r.get(sp, "")).startswith("1")
                 and r[so].strip() != r[se].strip()]
        if max_reports and len(pairs) > max_reports:
            pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), max_reports, replace=False))]
        st_texts = [r[so] for r in pairs] + [r[se] for r in pairs]
        sy = np.array([0] * len(pairs) + [1] * len(pairs))
        sg = np.array([r.get(ss) or str(i) for i, r in enumerate(pairs)] * 2)
        stype = np.array([r.get(st) or "?" for r in pairs] * 2)
        per = collections.defaultdict(list); overall = []
        for seed in range(min(n_seeds, 5)):
            tr, te = _split(len(st_texts), sy, seed, groups=sg)
            prob = tfidf_lr([st_texts[i] for i in tr], sy[tr], [st_texts[i] for i in te])[0]
            overall.append(fast_auc(sy[te], prob))
            for t in set(stype[te]):
                m = stype[te] == t
                if m.sum() >= 40 and 0 < sy[te][m].sum() < m.sum():
                    per[t].append(fast_auc(sy[te][m], prob[m]))
        res["sentence_level"] = {"n_pairs": len(pairs), "tfidf_auroc": msd(overall),
                                 "per_error_type": {t: msd(v) for t, v in sorted(per.items(), key=lambda kv: -np.mean(kv[1]))},
                                 "type_counts": dict(collections.Counter(r.get(st) for r in pairs))}
        log(f"[rexerr] sentence-level pairs={len(pairs)}  TF-IDF {fmt(res['sentence_level']['tfidf_auroc'])}")
        for t, v in res["sentence_level"]["per_error_type"].items():
            log(f"           {t:30s} {fmt(v)}")
    if out:
        json.dump(res, open(out, "w"), indent=2)
    return res


def rexerr_gpu(root: Path, rdir: Path, model_dir: Path, n_pairs=1000, out=None):
    """Zero-shot MedGemma on ReXErr report pairs: no image, and the true MIMIC-CXR image when
    available on disk. Same prompts as Experiment 11."""
    from vllm import LLM, SamplingParams
    from PIL import Image
    files = _rexerr_files(rdir, "report")
    rows = _read_csv_rows(files.get("test") or next(iter(files.values())))
    cols = list(rows[0].keys())
    c_orig = _pick(cols, "original", avoid=("sentence",)) or _pick(cols, "original")
    c_err = _pick(cols, "error", "report") or _pick(cols, "error", avoid=("type", "sampled", "present", "sentence"))
    c_subj, c_study, c_dicom = _pick(cols, "subject"), _pick(cols, "study"), _pick(cols, "dicom")
    rows = [r for r in rows if r.get(c_orig) and r.get(c_err) and r[c_orig].strip() != r[c_err].strip()]
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in sorted(rng.choice(len(rows), min(n_pairs, len(rows)), replace=False))]
    items = []
    for i, r in enumerate(rows):
        img = _mimic_jpg(root, r.get(c_subj), r.get(c_study), r.get(c_dicom))
        for lab, txt in ((0, r[c_orig]), (1, r[c_err])):
            items.append({"pair": i, "y": lab, "text": txt, "img": str(img) if img else None})
    have_img = sum(1 for it in items if it["img"]) // 2
    log(f"[rexerr-gpu] {len(rows)} pairs; true image found on disk for {have_img}")

    def parse(raw):
        m = VERDICT_RE.search(raw.strip())
        return max(0.0, min(1.0, float(m.group(2)))) if m else None

    def conv(prompt, image=None):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image_pil", "image_pil": image})
        return [{"role": "user", "content": content}]

    llm = LLM(model=str(model_dir), dtype="bfloat16", max_model_len=4096, tensor_parallel_size=1,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.85,
              disable_log_stats=True, enforce_eager=True)
    sp = SamplingParams(temperature=0, max_tokens=100)
    res = {"n_pairs": len(rows), "pairs_with_image": have_img}
    blank = Image.new("RGB", (640, 640), (0, 0, 0))
    conds = [("no_image", [it for it in items], lambda it: conv(PROMPT_NOIMAGE.format(report=it["text"]))),
             ("blank_image", [it for it in items], lambda it: conv(PROMPT_STANDARD.format(report=it["text"]), blank))]
    if have_img:
        sub = [it for it in items if it["img"]]
        conds.append(("true_image", sub, lambda it: conv(PROMPT_STANDARD.format(report=it["text"]),
                                                          Image.open(it["img"]).convert("RGB"))))
        conds.append(("no_image_same_subset", sub, lambda it: conv(PROMPT_NOIMAGE.format(report=it["text"]))))
    for name, its, mk in conds:
        outs = llm.chat([mk(it) for it in its], sampling_params=sp, use_tqdm=True)
        pr = np.array([parse(o.outputs[0].text) for o in outs], dtype=object)
        ok = np.array([p is not None for p in pr])
        yy = np.array([it["y"] for it in its])
        sc = np.array([p if p is not None else 0.5 for p in pr], float)
        boots = [np.random.default_rng(b).integers(0, len(yy), len(yy)) for b in range(1000)]
        res[name] = {"n": int(len(yy)), "parse_ok": int(ok.sum()), "auroc": round(fast_auc(yy, sc), 4),
                     "auroc_ci95": ci([fast_auc(yy[b], sc[b]) for b in boots])}
        res[name]["_scores"] = sc.tolist(); res[name]["_y"] = yy.tolist()
        log(f"[rexerr-gpu] MedGemma {name}: AUROC {res[name]['auroc']} {res[name]['auroc_ci95']} "
            f"(parse {ok.sum()}/{len(yy)})")
    if "true_image" in res and "no_image_same_subset" in res:
        a1, a2 = np.array(res["true_image"]["_scores"]), np.array(res["no_image_same_subset"]["_scores"])
        yy = np.array(res["true_image"]["_y"])
        d = [fast_auc(yy[b], a1[b]) - fast_auc(yy[b], a2[b])
             for b in (np.random.default_rng(k).integers(0, len(yy), len(yy)) for k in range(2000))]
        res["image_minus_noimage"] = {"delta": round(fast_auc(yy, a1) - fast_auc(yy, a2), 4), "ci95": ci(d)}
        log(f"[rexerr-gpu] image − no image (same subset): {res['image_minus_noimage']}")
    for k in list(res):
        if isinstance(res[k], dict):
            res[k].pop("_scores", None); res[k].pop("_y", None)
    if out:
        json.dump(res, open(out, "w"), indent=2)
    return res


# ════════════════════════════════════════════════════════════════════════════
# External negative control: ReXVal (real reports, radiologist-annotated errors)
# ════════════════════════════════════════════════════════════════════════════
REXVAL_CANDS = ("bleu", "bertscore", "s_emb", "radgraph")


def _rexval_load(rdir: Path):
    f_rep = next(iter(sorted(rdir.rglob("50_samples_gt_and_candidates.csv"))), None)
    f_ann = next(iter(sorted(rdir.rglob("6_valid_raters_per_rater_error_categories.csv"))), None)
    if f_rep is None or f_ann is None:
        raise SystemExit(f"ReXVal CSVs not found under {rdir}")
    studies = _read_csv_rows(f_rep)
    ann = _read_csv_rows(f_ann)
    # mean over raters of the total clinically significant errors per (study_number, candidate_type)
    per = collections.defaultdict(lambda: collections.defaultdict(float))
    for a in ann:
        if str(a["clinically_significant"]).strip().upper() != "TRUE":
            continue
        per[(int(float(a["study_number"])), a["candidate_type"].strip())][a["rater_index"]] += float(a["num_errors"])
    items = []
    for sn, srow in enumerate(studies):
        for c in REXVAL_CANDS:
            raters = per.get((sn, c), {})
            items.append({"study_number": sn, "study_id": str(srow.get("study_id", "")).split(".")[0],
                          "cand": c, "text": srow.get(c, ""), "gt": srow.get("gt_report", ""),
                          "sig_errors": float(np.mean(list(raters.values()))) if raters else 0.0})
    med = float(np.median([it["sig_errors"] for it in items]))
    for it in items:
        it["y"] = int(it["sig_errors"] > med)
    return items, med


def _cluster_boot(groups, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    for _ in range(B):
        yield np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])


def rexval_text(root: Path, rdir: Path, n_repeats=20, out=None):
    """Text-only probe on candidate report text alone (no reference, no image), study-grouped CV."""
    from scipy.stats import spearmanr
    from sklearn.model_selection import GroupKFold
    items, med = _rexval_load(rdir)
    texts = [it["text"] for it in items]
    y = np.array([it["y"] for it in items]); cnt = np.array([it["sig_errors"] for it in items])
    g = np.array([it["study_number"] for it in items])
    lens = np.array([len(t.split()) for t in texts]).reshape(-1, 1)
    aucs, rhos, laucs = [], [], []
    for r in range(n_repeats):
        perm = np.random.default_rng(r).permutation(np.unique(g))
        remap = {s: i for i, s in enumerate(perm)}
        gg = np.array([remap[s] for s in g])
        prob = np.zeros(len(y)); lprob = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(texts, y, gg):
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)
            Xtr = vec.fit_transform([texts[i] for i in tr]); Xte = vec.transform([texts[i] for i in te])
            prob[te] = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
            lprob[te] = LogisticRegression(max_iter=1000).fit(lens[tr], y[tr]).predict_proba(lens[te])[:, 1]
        aucs.append(fast_auc(y, prob)); laucs.append(fast_auc(y, lprob))
        rhos.append(spearmanr(prob, cnt).correlation)
    res = {"n_reports": len(items), "n_studies": int(len(np.unique(g))), "label": f"clinically significant errors > median ({med})",
           "positives": int(y.sum()), "tfidf_auroc": msd(aucs), "tfidf_spearman_vs_error_count": msd(rhos),
           "length_only_auroc": msd(laucs),
           "counterfactual_pairs": "not applicable: ReXVal candidates are independent reports retrieved for a "
                                   "different study, not edited versions of the ground truth"}
    log(f"[rexval] {len(items)} reports / {res['n_studies']} studies; TF-IDF AUROC {fmt(res['tfidf_auroc'])}; "
        f"length-only {fmt(res['length_only_auroc'])}")
    if out:
        json.dump(res, open(out, "w"), indent=2)
    return res


def _find_study_jpg(root: Path, study_id):
    base = first_existing(root, ["datasets/raw/mimiccxr/official_data_iccv_final/files",
                                 "datasets/raw/mimiccxr/files", "datasets/raw/mimic-cxr-jpg/files"])
    if base is None or not study_id:
        return None
    hits = sorted(base.glob(f"p*/p*/s{study_id}/*.jpg"))
    return hits[0] if hits else None


def rexval_gpu(root: Path, rdir: Path, model_dir: Path, out=None):
    """Zero-shot MedGemma judges each candidate report against the study image (true / blank / none).
    Here the image is the only source of truth, so a grounded model should gain from it."""
    from scipy.stats import spearmanr
    from vllm import LLM, SamplingParams
    from PIL import Image
    items, med = _rexval_load(rdir)
    for it in items:
        p = _find_study_jpg(root, it["study_id"])
        it["img"] = str(p) if p else None
    have = sorted({it["study_number"] for it in items if it["img"]})
    log(f"[rexval-gpu] {len(items)} candidate reports; true image on disk for {len(have)}/50 studies")

    def parse(raw):
        m = VERDICT_RE.search(raw.strip())
        return max(0.0, min(1.0, float(m.group(2)))) if m else None

    def conv(prompt, image=None):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image_pil", "image_pil": image})
        return [{"role": "user", "content": content}]

    llm = LLM(model=str(model_dir), dtype="bfloat16", max_model_len=4096, tensor_parallel_size=1,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.85,
              disable_log_stats=True, enforce_eager=True)
    sp = SamplingParams(temperature=0, max_tokens=100)
    blank = Image.new("RGB", (640, 640), (0, 0, 0))
    res = {"n_reports": len(items), "studies_with_image": len(have), "label": f"sig. errors > median ({med})"}
    scores = {}
    sub = [it for it in items if it["img"]]
    conds = [("no_image", items, lambda it: conv(PROMPT_NOIMAGE.format(report=it["text"]))),
             ("blank_image", items, lambda it: conv(PROMPT_STANDARD.format(report=it["text"]), blank))]
    if sub:
        conds += [("true_image", sub, lambda it: conv(PROMPT_STANDARD.format(report=it["text"]),
                                                       Image.open(it["img"]).convert("RGB"))),
                  ("no_image_same_subset", sub, lambda it: conv(PROMPT_NOIMAGE.format(report=it["text"])))]
    for name, its, mk in conds:
        outs = llm.chat([mk(it) for it in its], sampling_params=sp, use_tqdm=True)
        pr = [parse(o.outputs[0].text) for o in outs]
        sc = np.array([p if p is not None else 0.5 for p in pr], float)
        yy = np.array([it["y"] for it in its]); cnt = np.array([it["sig_errors"] for it in its])
        gg = np.array([it["study_number"] for it in its])
        res[name] = {"n": len(its), "parse_ok": sum(p is not None for p in pr),
                     "auroc": round(fast_auc(yy, sc), 4),
                     "auroc_ci95_cluster": ci([fast_auc(yy[b], sc[b]) for b in _cluster_boot(gg)]),
                     "spearman_vs_error_count": round(float(spearmanr(sc, cnt).correlation), 4)}
        scores[name] = (sc, yy, gg)
        log(f"[rexval-gpu] {name}: AUROC {res[name]['auroc']} {res[name]['auroc_ci95_cluster']}  "
            f"rho {res[name]['spearman_vs_error_count']}")
    if "true_image" in scores:
        a1, yy, gg = scores["true_image"]; a2 = scores["no_image_same_subset"][0]
        d = [fast_auc(yy[b], a1[b]) - fast_auc(yy[b], a2[b]) for b in _cluster_boot(gg)]
        res["image_minus_noimage"] = {"delta": round(fast_auc(yy, a1) - fast_auc(yy, a2), 4), "ci95": ci(d)}
        log(f"[rexval-gpu] image − no image: {res['image_minus_noimage']}")
    if out:
        json.dump(res, open(out, "w"), indent=2)
    return res

# ════════════════════════════════════════════════════════════════════════════
# Orchestrator: one command, every experiment, resumable
# ════════════════════════════════════════════════════════════════════════════
def _run(cmd, cwd, logfile, env):
    log(f"$ {' '.join(map(str, cmd))}   (cwd={cwd})")
    with open(logfile, "a") as lf:
        lf.write(f"\n\n===== {time.ctime()} :: {' '.join(map(str, cmd))}\n"); lf.flush()
        p = subprocess.Popen(list(map(str, cmd)), cwd=str(cwd), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); lf.write(line)
        return p.wait()


def _infer_cmd(model, title=None):
    """Command for the original run_inference.py. With a title, the script is executed
    via runpy inside a process whose name is set first, so ps/htop/nvtop show the title
    (GPU memory of transformers-based models is held by this process itself)."""
    if not title:
        return [sys.executable, "run_inference.py", "--model", model]
    boot = ("import sys, runpy\n"
            "t = sys.argv[1]\n"
            "try:\n"
            "    import setproctitle; setproctitle.setproctitle(t)\n"
            "except Exception:\n"
            "    import ctypes; ctypes.CDLL('libc.so.6').prctl(15, t.encode()[:15], 0, 0, 0)\n"
            "sys.argv = ['run_inference.py'] + sys.argv[2:]\n"
            "runpy.run_path('run_inference.py', run_name='__main__')\n")
    return [sys.executable, "-c", boot, title, "--model", model]


def _rows(path):
    try:
        return len(_last_per_id(load_jsonl(path)))
    except Exception:
        return 0


def orchestrate(a):
    root = a.root.resolve()
    P = V11Paths(root)
    run_dir = root / "results" / "run_all"; run_dir.mkdir(parents=True, exist_ok=True)
    logfile = run_dir / "run_all.log"
    status_file = run_dir / "status.json"
    status = json.load(open(status_file)) if status_file.exists() and not a.force else {}

    def done(phase):
        return status.get(phase, {}).get("ok") is True and phase not in a.redo

    def mark(phase, ok, **info):
        status[phase] = {"ok": ok, "time": time.ctime(), **info}
        json.dump(status, open(status_file, "w"), indent=2, default=str)

    # environment: keep all temp/cache files off the (full) root disk and out of SAFER/
    scratch = (a.scratch or (root.parent / "safer_scratch")).resolve()
    for d in ("tmp", "triton", "cache", "cache/vllm"):
        (scratch / d).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(TMPDIR=str(scratch / "tmp"), TRITON_CACHE_DIR=str(scratch / "triton"),
               XDG_CACHE_HOME=str(scratch / "cache"), VLLM_CACHE_ROOT=str(scratch / "cache/vllm"),
               TORCHINDUCTOR_CACHE_DIR=str(scratch / "cache/inductor"))
    if a.gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(a.gpu_id)
    me = [sys.executable, "-m", "safer_med", "analysis", "--root", str(root),
          "--n_seeds", str(a.n_seeds), "--n_boot", str(a.n_boot)]
    if a.proc_title:
        me += ["--proc_title", a.proc_title]
    gpu_args = ["--medgemma_dir", str(root / a.medgemma_dir), "--qwen_dir", str(root / a.qwen_dir)]
    v11_args = ["--injector", "v11", "--bench", str(P.v11_bench.relative_to(root)),
                "--outputs", str(P.v11_out.relative_to(root)), "--out_dir", "results/rebuttal_v11"]
    log(f"[run_all] root={root}  scratch={scratch}  log={logfile}")

    if a.cpu_only:
        log("[run_all] --cpu_only: running CPU analyses only (p1 and external text probes)")
        if not done("p1_v1_cpu"):
            rc = _run(me + ["--fresh", "--stages", "audit,reproduce,paired,chain,patient,pairs,fixed,metric,metricval"],
                      root, logfile, env)
            mark("p1_v1_cpu", rc == 0, rc=rc)
        if a.rexerr_dir and not done("p8a_rexerr_text"):
            try:
                rexerr_text(root, Path(a.rexerr_dir).resolve(), n_seeds=min(a.n_seeds, 10),
                            max_reports=a.rexerr_max, out=run_dir / "rexerr_text.json")
                mark("p8a_rexerr_text", True)
            except BaseException as e:
                mark("p8a_rexerr_text", False, error=repr(e))
        if a.rexval_dir and not done("p9a_rexval_text"):
            try:
                rexval_text(root, Path(a.rexval_dir).resolve(), out=run_dir / "rexval_text.json")
                mark("p9a_rexval_text", True)
            except BaseException as e:
                mark("p9a_rexval_text", False, error=repr(e))
        final_summary(root, run_dir, status)
        log(f"\n[run_all] finished (cpu_only). Summary: {run_dir / 'FINAL_SUMMARY.md'}")
        return

    # preflight: every GPU phase imports transformers + vllm; fail fast with a clear message
    pf = None if a.skip_preflight else subprocess.run([sys.executable, "-c",
                         "import huggingface_hub, transformers, vllm; "
                         "print(huggingface_hub.__version__, transformers.__version__, vllm.__version__)"],
                        env=env, capture_output=True, text=True)
    if pf is not None and pf.returncode != 0:
        last = (pf.stderr.strip().splitlines() or ["unknown error"])[-1]
        log(f"[preflight] FAILED: {last}")
        if "huggingface-hub" in last:
            log('[preflight] fix:  pip install "huggingface_hub>=0.34.0,<1.0"   then rerun this command')
        raise SystemExit(2)
    if pf is not None:
        log(f"[preflight] ok: huggingface_hub/transformers/vllm = {pf.stdout.strip()}")

    # ---- Phase 1: v1 CPU analyses ----------------------------------------------------------
    if not done("p1_v1_cpu"):
        rc = _run(me + ["--fresh", "--stages", "audit,reproduce,paired,chain,patient,pairs,fixed,metric,metricval"],
                  root, logfile, env)
        mark("p1_v1_cpu", rc == 0, rc=rc)

    # ---- Phase 2: v1 GPU image ablations (skipped if complete) -----------------------------
    if not done("p2_v1_gpu"):
        have = all(_rows(P.v1_out / f"{k}_v3.jsonl") >= 8166 for k in
                   ("medgemma_noimage", "medgemma_blankimage", "qwen25_vl_noimage", "qwen25_vl_blankimage"))
        if have and not a.rerun_v1_gpu:
            rc = _run(me + ["--stages", "paired"], root, logfile, env)
            mark("p2_v1_gpu", rc == 0, rc=rc, note="existing ablation outputs reused")
        else:
            rc = _run(me + ["--stages", "paired", "--gpu"] + gpu_args, root, logfile, env)
            mark("p2_v1_gpu", rc == 0, rc=rc)

    # ---- Phase 3: build SAFER v1.1 + seed resumable outputs --------------------------------
    if not done("p3_v11_prepare"):
        info = v11_prepare(P)
        mark("p3_v11_prepare", True, **info)

    # ---- Phase 4: original inference pipeline on v1.1 --------------------------------------
    if not done("p4_v11_inference"):
        n_total = _rows(P.v11_bench)
        results = {}
        with ConfigSwitch(P):
            for m in V11_MODELS:
                for attempt in (1, 2):
                    if _rows(P.v11_out / f"{m}_v3.jsonl") >= n_total:
                        break
                    rc = _run(_infer_cmd(m, a.proc_title), P.infer_dir, logfile, env)
                    log(f"  [{m}] attempt {attempt} rc={rc} rows={_rows(P.v11_out / f'{m}_v3.jsonl')}/{n_total}")
                results[m] = _rows(P.v11_out / f"{m}_v3.jsonl")
            rc = _run(_infer_cmd("baselines", a.proc_title), P.infer_dir, logfile, env)
            for b in V11_BASELINES:
                results[b] = _rows(P.v11_out / f"{b}_v3.jsonl")
        ok = all(v >= n_total for v in results.values())
        mark("p4_v11_inference", ok, rows=results, expected=n_total)
        if not ok:
            log("[run_all] some v1.1 outputs are incomplete — see run_all.log; rerun this script to resume.")

    # ---- Phase 5: completeness + determinism; full re-run where reuse is not safe -----------
    if not done("p5_v11_check"):
        st = v11_status(P)
        bad = [k for k, v in st.items() if k in DETERMINISTIC and v.get("anchor_verdict_agreement") is not None
               and v["anchor_verdict_agreement"] < a.anchor_threshold]
        if bad:
            log(f"[check] anchor agreement below {a.anchor_threshold} for {bad}: "
                "re-running those systems on ALL v1.1 studies (no reuse of v1 outputs)")
            n_total = _rows(P.v11_bench)
            with ConfigSwitch(P):
                for k in bad:
                    target = P.v11_out / f"{k}_v3.jsonl"
                    target.rename(target.with_suffix(".jsonl.seeded_backup"))
                    if k in V11_MODELS:
                        _run(_infer_cmd(k, a.proc_title), P.infer_dir, logfile, env)
                    else:
                        _run(_infer_cmd("baselines", a.proc_title), P.infer_dir, logfile, env)
            st = v11_status(P)
            for k in bad:
                st[k]["full_rerun"] = True
        ok = all(v["missing"] == 0 for v in st.values())
        json.dump(st, open(run_dir / "v11_check.json", "w"), indent=2)
        mark("p5_v11_check", ok, systems=st)

    # ---- Phase 6: v1.1 CPU analyses --------------------------------------------------------
    if not done("p6_v11_cpu"):
        rc = _run(me + v11_args + ["--fresh", "--stages", "audit,reproduce,paired,chain,patient,pairs,metric,metricval"],
                  root, logfile, env)
        mark("p6_v11_cpu", rc == 0, rc=rc)

    # ---- Phase 7: v1.1 GPU image ablations -------------------------------------------------
    if not done("p7_v11_gpu"):
        rc = _run(me + v11_args + ["--stages", "paired,metricval", "--gpu"] + gpu_args, root, logfile, env)
        mark("p7_v11_gpu", rc == 0, rc=rc)

    # ---- Phase 8: ReXErr generalisation test (text-only probe + zero-shot MedGemma) -------------
    if a.rexerr_dir:
        rdir = Path(a.rexerr_dir).resolve()
        if not done("p8a_rexerr_text"):
            try:
                rexerr_text(root, rdir, n_seeds=min(a.n_seeds, 10), max_reports=a.rexerr_max,
                            out=run_dir / "rexerr_text.json")
                mark("p8a_rexerr_text", True)
            except BaseException as e:
                mark("p8a_rexerr_text", False, error=repr(e))
        if not done("p8b_rexerr_gpu"):
            rc = _run(me + ["--stages", "audit", "--rexerr_gpu", str(rdir), "--rexerr_pairs", str(a.rexerr_pairs),
                            "--medgemma_dir", str(root / a.medgemma_dir)], root, logfile, env)
            mark("p8b_rexerr_gpu", rc == 0, rc=rc)

    # ---- Phase 9: ReXVal negative control (human-annotated errors in real reports) ---------------
    if a.rexval_dir:
        vdir = Path(a.rexval_dir).resolve()
        if not done("p9a_rexval_text"):
            try:
                rexval_text(root, vdir, out=run_dir / "rexval_text.json")
                mark("p9a_rexval_text", True)
            except BaseException as e:
                mark("p9a_rexval_text", False, error=repr(e))
        if not done("p9b_rexval_gpu"):
            rc = _run(me + ["--stages", "audit", "--rexval_gpu", str(vdir),
                            "--medgemma_dir", str(root / a.medgemma_dir)], root, logfile, env)
            mark("p9b_rexval_gpu", rc == 0, rc=rc)

    # ---- Phase 8c: optional generic external benchmark ------------------------------------------
    if a.external and not done("p8_external"):
        try:
            ext = external_probe(Path(a.external), a.ext_text_col, a.ext_label_col,
                                 a.ext_clean_col, a.ext_error_col, a.ext_group_col, a.n_seeds)
            json.dump(ext, open(run_dir / "external_probe.json", "w"), indent=2)
            mark("p8_external", True, **{k: v for k, v in ext.items() if k != "tfidf_auroc"},
                 auroc=ext["tfidf_auroc"])
        except Exception as e:
            mark("p8_external", False, error=repr(e))

    # ---- Phase 9: final summary ------------------------------------------------------------
    final_summary(root, run_dir, status)
    log(f"\n[run_all] finished. Status: {status_file}\n           Summary: {run_dir / 'FINAL_SUMMARY.md'}")


def final_summary(root, run_dir, status):
    def J(p):
        p = root / p
        return json.load(open(p)) if p.exists() else {}
    a, b = J("results/rebuttal/rebuttal_results.json"), J("results/rebuttal_v11/rebuttal_results.json")
    L = ["# SAFER — all experiments", "", f"Generated {time.ctime()}", "", "## Phase status", "",
         "| Phase | OK | Info |", "|---|---|---|"]
    for k, v in status.items():
        info = {kk: vv for kk, vv in v.items() if kk not in ("ok", "time", "systems", "rows")}
        L.append(f"| {k} | {v.get('ok')} | {json.dumps(info, default=str)[:160]} |")
    L += ["", "## AUROC on all studies: v1 vs v1.1", "",
          "| System | v1 AUROC [95% CI] | v1.1 AUROC [95% CI] | Δ | v1 MCC | v1.1 MCC |", "|---|---|---|---|---|---|"]
    for k in a.get("unique_8166", {}):
        if k in b.get("unique_8166", {}):
            x, y = a["unique_8166"][k], b["unique_8166"][k]
            L.append(f"| {k} | {x['auroc']} {x['auroc_ci95']} | {y['auroc']} {y['auroc_ci95']} | "
                     f"{y['auroc'] - x['auroc']:+.4f} | {x['mcc']} | {y['mcc']} |")
    L += ["", "## Text-only probe", "", "| Quantity | v1 | v1.1 |", "|---|---|---|"]
    if "reproduce_exp5" in a and "reproduce_exp5" in b:
        L.append(f"| TF-IDF seed-42 AUROC | {a['reproduce_exp5']['auroc']} | {b['reproduce_exp5']['auroc']} |")
    for k in ["exp5_full", "exp6_grammar_repaired", "exp7_swap_vocab_excluded", "exp7_random_control",
              "exp8_swap_plus_broader_excluded", "exp8_length_only", "exp9_within_openi", "exp9_within_mimiccxr"]:
        if k in a.get("chain", {}) and k in b.get("chain", {}):
            L.append(f"| 30-run {k} | {fmt(a['chain'][k])} | {fmt(b['chain'][k])} |")
    for k in ["pairs_full", "pairs_swap_vocab_excluded", "benchmark_site_tokens_excluded",
              "eligible_matched_site_tokens_excluded"]:
        if k in a.get("pairs", {}) and k in b.get("pairs", {}):
            L.append(f"| {k} | {fmt(a['pairs'][k])} | {fmt(b['pairs'][k])} |")
    for tag, R in (("v1", a), ("v1.1", b)):
        pr = R.get("paired_2042", {})
        if pr:
            L += ["", f"## {tag}: matched comparison on its seed-42 test split", "",
                  "| System | AUROC [95% CI] | TF-IDF − system [paired 95% CI] | DeLong p |", "|---|---|---|---|"]
            tf = pr.get("tfidf_text_only", {})
            L.append(f"| TF-IDF | {tf.get('auroc')} {tf.get('auroc_ci95')} | — | — |")
            for k, v in pr.items():
                if k != "tfidf_text_only":
                    L.append(f"| {k} | {v['auroc']} {v['auroc_ci95']} | {v['tfidf_minus_model_auroc']:+.4f} "
                             f"{v['tfidf_minus_model_ci95_paired_bootstrap']} | {v['delong_p']} |")
        u = R.get("unique_8166", {})
        if "medgemma" in u and "medgemma_noimage" in u and u["medgemma"]["auroc"] > 0.5:
            img, ni = u["medgemma"]["auroc"], u["medgemma_noimage"]["auroc"]
            L.append(f"\n**{tag}:** MedGemma image {img}, no image {ni}, blank {u.get('medgemma_blankimage', {}).get('auroc')}; "
                     f"above-chance AUROC retained without image = {(ni - 0.5) / (img - 0.5):.1%}")
    for tag, R in (("v1", a), ("v1.1", b)):
        mv = R.get("metricval", {})
        if mv:
            L += ["", f"## {tag}: HalluScore validation", "",
                  "| System | MCC [95% CI] | qualifies (MCC LB>0) | HS paper | HS gated τ=.05 | HS threshold-free | AUROC |",
                  "|---|---|---|---|---|---|---|"]
            for k, v in mv["systems"].items():
                L.append(f"| {k} | {v['mcc']} {v['mcc_ci95']} | {v['qualifies_mcc_lower_bound_gt_0']} | "
                         f"{v['hs_paper']} | {v['hs_gated_0.05']} | {v['hs_threshold_free']} | {v['auroc']} |")
            for col, s in mv["summary"].items():
                L.append(f"\n- **{col}**: best degenerate {s['best_degenerate']}; real VLMs scoring below it: "
                         f"{s['real_vlms_beaten_by_a_degenerate']}; top real VLM: {s['top_real']}")
    rt, rg = run_dir / "rexerr_text.json", run_dir / "rexerr_gpu.json"
    if rt.exists() or rg.exists():
        L += ["", "## Generalisation: ReXErr-v1 (LLM-injected, open-vocabulary errors)", ""]
        if rt.exists():
            t = json.load(open(rt))
            r = t.get("report_level", {})
            L += [f"- Report level ({r.get('n_pairs')} original/error pairs, subject-grouped splits): "
                  f"TF-IDF AUROC {fmt(r.get('tfidf_auroc', {}))}; length only {fmt(r.get('length_only_auroc', {}))}; "
                  f"edit vocabulary excluded ({r.get('edit_vocab_size')} tokens, learned on train pairs) "
                  f"{fmt(r.get('edit_vocab_excluded_auroc', {}))}"]
            sl = t.get("sentence_level")
            if sl:
                L += [f"- Sentence level ({sl['n_pairs']} pairs): TF-IDF AUROC {fmt(sl['tfidf_auroc'])}", "",
                      "| Error type | n | TF-IDF AUROC |", "|---|---|---|"]
                for k, v in sl["per_error_type"].items():
                    L.append(f"| {k} | {sl['type_counts'].get(k, '')} | {fmt(v)} |")
        if rg.exists():
            g = json.load(open(rg))
            L += ["", f"- Zero-shot MedGemma ({g['n_pairs']} pairs; true image available for {g['pairs_with_image']}):"]
            for k in ("no_image", "blank_image", "true_image", "no_image_same_subset"):
                if k in g:
                    L.append(f"  - {k}: AUROC {g[k]['auroc']} {g[k]['auroc_ci95']} (parse {g[k]['parse_ok']}/{g[k]['n']})")
            if "image_minus_noimage" in g:
                L.append(f"  - image − no image (same subset): {g['image_minus_noimage']}")
    vt, vg = run_dir / "rexval_text.json", run_dir / "rexval_gpu.json"
    if vt.exists() or vg.exists():
        L += ["", "## Negative control: ReXVal (real reports, radiologist-annotated errors)", ""]
        if vt.exists():
            t = json.load(open(vt))
            L += [f"- {t['n_reports']} candidate reports / {t['n_studies']} studies; label: {t['label']} "
                  f"({t['positives']} positive)",
                  f"- Text-only TF-IDF AUROC (study-grouped 5-fold, {len(t['tfidf_auroc'])} repeats): {fmt(t['tfidf_auroc'])}; "
                  f"Spearman vs error count {fmt(t['tfidf_spearman_vs_error_count'])}; length only {fmt(t['length_only_auroc'])}",
                  f"- Counterfactual pairs: {t['counterfactual_pairs']}"]
        if vg.exists():
            g = json.load(open(vg))
            L.append(f"- Zero-shot MedGemma (true image on disk for {g['studies_with_image']}/50 studies):")
            for k in ("no_image", "blank_image", "true_image", "no_image_same_subset"):
                if k in g:
                    L.append(f"  - {k}: AUROC {g[k]['auroc']} {g[k]['auroc_ci95_cluster']}, "
                             f"Spearman {g[k]['spearman_vs_error_count']} (parse {g[k]['parse_ok']}/{g[k]['n']})")
            if "image_minus_noimage" in g:
                L.append(f"  - image − no image: {g['image_minus_noimage']}")
    ext = run_dir / "external_probe.json"
    if ext.exists():
        e = json.load(open(ext))
        L += ["", "## External benchmark text-only probe", "", f"{e['file']} ({e['mode']}, n={e['n_texts']}): "
              f"TF-IDF AUROC {fmt(e['tfidf_auroc'])}"]
    chk = run_dir / "v11_check.json"
    if chk.exists():
        L += ["", "## v1.1 completeness and determinism (anchor studies)", "",
              "| System | rows | missing | anchor verdict agreement | anchor P_ERROR agreement | full re-run |",
              "|---|---|---|---|---|---|"]
        for k, v in json.load(open(chk)).items():
            L.append(f"| {k} | {v.get('rows')} | {v.get('missing')} | {v.get('anchor_verdict_agreement')} | "
                     f"{v.get('anchor_prob_agreement')} | {v.get('full_rerun', False)} |")
    (run_dir / "FINAL_SUMMARY.md").write_text("\n".join(L) + "\n")


def run_all_main(argv=None):
    ap = argparse.ArgumentParser(description="Run every SAFER experiment (v1 + v1.1 + metric validation).")
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--n_seeds", type=int, default=30)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--gpu_id", default=None, help="sets CUDA_VISIBLE_DEVICES for every phase")
    ap.add_argument("--medgemma_dir", default="models/medgemma-27b-it")
    ap.add_argument("--qwen_dir", default="models/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--scratch", type=Path, default=None,
                    help="temp/cache dir (default: <root>/../safer_scratch, outside the repo)")
    ap.add_argument("--proc_title", default=None)
    ap.add_argument("--anchor_threshold", type=float, default=0.98,
                    help="min anchor verdict agreement before v1 outputs are considered reusable")
    ap.add_argument("--rerun_v1_gpu", action="store_true", help="redo v1 no-image/blank runs even if present")
    ap.add_argument("--force", action="store_true", help="ignore previous phase status and redo everything")
    ap.add_argument("--cpu_only", action="store_true",
                    help="run only CPU analyses (p1 + external text probes); no GPU, no inference")
    ap.add_argument("--skip_preflight", action="store_true",
                    help="do not check that transformers/vllm import (for testing)")
    ap.add_argument("--redo", default="", help="comma-separated phase names to redo, e.g. p6_v11_cpu,p7_v11_gpu")
    ap.add_argument("--rexerr_dir", default=None,
                    help="folder of ReXErr-v1 (contains ReXErr-report-level/ and ReXErr-sentence-level/)")
    ap.add_argument("--rexerr_max", type=int, default=20000, help="max report pairs for the text probe")
    ap.add_argument("--rexval_dir", default=None, help="folder containing the ReXVal CSVs")
    ap.add_argument("--rexerr_pairs", type=int, default=1000, help="report pairs for zero-shot MedGemma")
    ap.add_argument("--external", default=None, help="optional external benchmark (.csv or .jsonl)")
    ap.add_argument("--ext_text_col"); ap.add_argument("--ext_label_col")
    ap.add_argument("--ext_clean_col"); ap.add_argument("--ext_error_col"); ap.add_argument("--ext_group_col")
    a = ap.parse_args(argv)
    a.redo = set(x.strip() for x in a.redo.split(",") if x.strip())
    if a.proc_title:
        set_process_title(a.proc_title)
    orchestrate(a)
