"""
The SAFER modality-dependence audit, as a library.

Three controls for any benchmark whose negatives were made by editing text
(see the SAFER paper, ICLR 2027):

1. ``text_probe``            – can a text-only classifier recover the label?
2. ``counterfactual_probe``  – can it separate the clean and edited version of the SAME report?
3. ``paired_auroc_difference`` – does a VLM do better with the image than without it?
   (score the same items with and without the image, then compare paired AUROCs)

Example
-------
>>> from safer_med import text_probe, counterfactual_probe
>>> res = counterfactual_probe(originals, edited, groups=patient_ids)   # doctest: +SKIP
>>> res["auroc"]["mean"]                                                # doctest: +SKIP
0.876

All AUROCs are reported as mean, standard deviation and 2.5–97.5 percentile range over
re-split, re-trained runs; chance is 0.5.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

from . import core as _c

__all__ = [
    "text_probe",
    "counterfactual_probe",
    "paired_auroc_difference",
    "retained_signal",
    "parse_verdict",
    "PROMPT_WITH_IMAGE",
    "PROMPT_NO_IMAGE",
]

#: Prompt used for image-conditioned verification (format with ``report=``).
PROMPT_WITH_IMAGE: str = _c.PROMPT_STANDARD
#: Same prompt with the instruction to look at the image replaced (no-image control).
PROMPT_NO_IMAGE: str = _c.PROMPT_NOIMAGE


def _as_groups(groups, n):
    if groups is None:
        return None
    g = np.asarray(list(groups))
    if len(g) != n:
        raise ValueError(f"groups has length {len(g)}, expected {n}")
    return g


def text_probe(
    texts: Sequence[str],
    labels: Sequence[int],
    groups: Optional[Sequence] = None,
    n_seeds: int = 30,
    exclude_vocab: Optional[Iterable[str]] = None,
    test_size: float = 0.25,
) -> dict:
    """Trained text-only probe (TF-IDF unigram+bigram, 5,000 features, class-balanced
    logistic regression), re-split and re-trained ``n_seeds`` times.

    Parameters
    ----------
    texts, labels : report texts and 0/1 labels (1 = contains an error).
    groups : optional group ids (e.g. patient) so a group never straddles train/test.
    exclude_vocab : words removed as whole tokens before n-grams are formed
        (e.g. a benchmark's closed substitution vocabulary).

    Returns ``{"auroc": {"mean", "sd", "ci95_empirical"}, "n", "n_positive", "runs"}``.
    """
    texts = list(texts)
    y = np.asarray(labels, dtype=int)
    if len(texts) != len(y):
        raise ValueError("texts and labels differ in length")
    if len(set(y.tolist())) != 2:
        raise ValueError("labels must contain both classes")
    g = _as_groups(groups, len(y))
    stop = set(exclude_vocab) if exclude_vocab else None
    aucs = []
    for seed in range(n_seeds):
        tr, te = _split(len(texts), y, seed, g, test_size)
        prob = _c.tfidf_lr([texts[i] for i in tr], y[tr], [texts[i] for i in te], stop_words=stop)[0]
        aucs.append(_c.fast_auc(y[te], prob))
    return {"auroc": _c.msd(aucs), "n": len(y), "n_positive": int(y.sum()), "runs": [round(a, 4) for a in aucs]}


def counterfactual_probe(
    originals: Sequence[str],
    edited: Sequence[str],
    groups: Optional[Sequence] = None,
    n_seeds: int = 30,
    exclude_vocab: Optional[Iterable[str]] = None,
    exclude_edit_tokens: bool = False,
) -> dict:
    """Counterfactual-pair control: original (label 0) vs. edited (label 1) version of the
    SAME report, split by report (or by ``groups``) so a pair never straddles train/test.

    Because both classes contain the same reports, any signal comes from the edit itself,
    not from which reports were selected for editing.

    ``exclude_edit_tokens=True`` additionally removes every token that differs between an
    original and its edited version in the *training* pairs of each run (no test
    information is used). This localises the signal; with open-vocabulary edits it can
    remove a large part of the vocabulary, so treat it as a diagnostic, not a fix.
    """
    o, e = list(originals), list(edited)
    if len(o) != len(e):
        raise ValueError("originals and edited differ in length")
    n = len(o)
    texts = o + e
    y = np.array([0] * n + [1] * n)
    base = _as_groups(groups, n) if groups is not None else np.arange(n)
    g = np.concatenate([base, base])
    stop0 = set(exclude_vocab) if exclude_vocab else set()
    aucs, vocab_sizes = [], []
    for seed in range(n_seeds):
        tr, te = _split(len(texts), y, seed, g, 0.25)
        stop = set(stop0)
        if exclude_edit_tokens:
            for i in {j % n for j in tr}:
                stop |= _c.tokens(texts[i]) ^ _c.tokens(texts[i + n])
            vocab_sizes.append(len(stop))
        prob = _c.tfidf_lr([texts[i] for i in tr], y[tr], [texts[i] for i in te], stop_words=stop or None)[0]
        aucs.append(_c.fast_auc(y[te], prob))
    out = {"auroc": _c.msd(aucs), "n_pairs": n, "runs": [round(a, 4) for a in aucs]}
    if exclude_edit_tokens:
        out["excluded_tokens_mean"] = int(np.mean(vocab_sizes))
    return out


def paired_auroc_difference(
    labels: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    groups: Optional[Sequence] = None,
    seed: int = 0,
) -> dict:
    """Paired comparison of two scorers on the SAME items, e.g. a VLM with vs. without the image.

    Returns AUROC of each, the difference ``a - b`` with a paired bootstrap 95% interval
    (resampling items, or whole groups if ``groups`` is given) and a DeLong p-value.
    Missing scores (``None``/NaN) are treated as 0.5.
    """
    y = np.asarray(labels, dtype=int)
    a = np.array([0.5 if v is None or v != v else float(v) for v in scores_a])
    b = np.array([0.5 if v is None or v != v else float(v) for v in scores_b])
    if not (len(y) == len(a) == len(b)):
        raise ValueError("labels and scores differ in length")
    rng = np.random.default_rng(seed)
    if groups is None:
        boots = (rng.integers(0, len(y), len(y)) for _ in range(n_boot))
    else:
        g = _as_groups(groups, len(y))
        ug = np.unique(g)
        idx = {k: np.where(g == k)[0] for k in ug}
        boots = (np.concatenate([idx[k] for k in rng.choice(ug, len(ug), replace=True)]) for _ in range(n_boot))
    diffs = []
    for bi in boots:
        if 0 < y[bi].sum() < len(bi):
            diffs.append(_c.fast_auc(y[bi], a[bi]) - _c.fast_auc(y[bi], b[bi]))
    auc_a, auc_b, d, se, p = _c.delong_paired(y, a, b)
    return {"auroc_a": round(auc_a, 4), "auroc_b": round(auc_b, 4), "delta": round(d, 4),
            "ci95": _c.ci(diffs), "delong_p": float(f"{p:.3g}"), "n": int(len(y))}


def retained_signal(auroc_with_image: float, auroc_without_image: float) -> float:
    """Share of above-chance AUROC that remains without the image:
    ``(AUROC_no_image - 0.5) / (AUROC_image - 0.5)``."""
    if auroc_with_image <= 0.5:
        raise ValueError("AUROC with the image must be above chance (0.5)")
    return (auroc_without_image - 0.5) / (auroc_with_image - 0.5)


def parse_verdict(raw: str) -> dict:
    """Parse ``VERDICT: YES|NO | P_ERROR: x`` (the SAFER prompt format).
    Returns ``{"pred_label", "pred_prob_hallucinated", "parse_ok"}``; ``YES`` means faithful."""
    m = _c.VERDICT_RE.search(raw.strip())
    if not m:
        return {"pred_label": "unknown", "pred_prob_hallucinated": None, "parse_ok": False}
    return {"pred_label": "faithful" if m.group(1).upper() == "YES" else "hallucinated",
            "pred_prob_hallucinated": max(0.0, min(1.0, float(m.group(2)))), "parse_ok": True}


def _split(n, y, seed, groups, test_size):
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    idx = np.arange(n)
    if groups is None:
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(idx, y, groups))
