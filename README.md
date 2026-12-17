# safer-med

**Modality-dependence audits for multimodal hallucination benchmarks.**
Code for *SAFER: When Text Beats Vision in Radiology VLM Hallucination Detection*
(Durgesh Rao and Shirshendu Layek, ICLR 2027).

Benchmarks for visual hallucination detection are often built by editing report text:
a word is swapped, a finding is negated, an error is injected by an LLM. SAFER shows that
such edits can leave the label readable from the text alone. A text-only classifier with no
image access reaches AUROC 0.918 on a radiology hallucination benchmark, above every
evaluated vision-language model, and the best VLM keeps about 90% of its above-chance AUROC
when the image is removed. The same leak appears in an independent, LLM-built benchmark
(ReXErr-v1): a text-only probe separates the clean and edited versions of the same reports
with AUROC 0.876.

`safer-med` packages the audit as three controls you can run on any benchmark whose
negatives were made by editing text, together with the full pipeline that reproduces
the paper.

| Control | Question it answers | Function |
|---|---|---|
| Text-only probe | Is the label recoverable from text alone? | `text_probe` |
| Counterfactual pairs | Does the edit itself leak, independent of which reports were chosen? | `counterfactual_probe` |
| No-image control | Does the model actually use the image? | `paired_auroc_difference` |

## Install

```bash
pip install safer-med
```

Source code and issues: https://github.com/DURGESH716/safer-med

Python 3.10 or newer. The core package needs only NumPy, SciPy, scikit-learn and PyYAML.

## Audit your own benchmark

```python
from safer_med import text_probe, counterfactual_probe, paired_auroc_difference, retained_signal

# 1. Text-only probe: one text per item, 0/1 label (1 = contains an error)
res = text_probe(texts, labels, groups=patient_ids)
print(res["auroc"])            # {'mean': ..., 'sd': ..., 'ci95_empirical': [...]}

# 2. Counterfactual pairs: original and edited version of the same report
res = counterfactual_probe(original_reports, edited_reports, groups=patient_ids)

# 3. No-image control: score the same items with and without the image
cmp = paired_auroc_difference(labels, scores_with_image, scores_without_image)
print(cmp["delta"], cmp["ci95"], cmp["delong_p"])
print(retained_signal(cmp["auroc_a"], cmp["auroc_b"]))   # share of signal kept without the image
```

Each probe is a TF-IDF (unigram+bigram) logistic regression, re-split and re-trained 30 times
(`n_seeds`). Splits respect `groups`, so a patient or a clean/edited pair never straddles
train and test. Pass `exclude_vocab=[...]` to test whether a closed substitution vocabulary
carries the leak.

The prompts used for the image and no-image conditions are exported as `PROMPT_WITH_IMAGE`
and `PROMPT_NO_IMAGE` (format with `report=...`), and `parse_verdict` parses model answers.

From the command line, on a CSV or JSONL file:

```bash
# one text per row with a 0/1 label
safer-med probe data.csv --text_col report --label_col has_error --group_col patient_id
# original and edited report in the same row
safer-med probe pairs.csv --clean_col original_report --edited_col error_report --group_col subject_id
```

A value well above 0.5 means a model can score well on the benchmark without looking at the image.

## Reproduce the paper

```bash
pip install "safer-med[pipeline]"
safer-med init SAFER && cd SAFER
bash setup_safer_assets.sh          # datasets -> datasets/, model weights -> models/
cd code/v1/01_data_prep && python build_benchmark_multi.py && cd ../../..
safer-med run-all --gpu_id 0        # every experiment, resumable
```

`safer-med init` writes the original SAFER pipeline (benchmark construction, VLM inference,
metrics, figures) into the project folder. `run-all` then runs every experiment in order and
records progress in `results/run_all/status.json`. If it stops, run the same command again
and it resumes where it left off. The summary is written to `results/run_all/FINAL_SUMMARY.md`.

| Phase | What it does |
|---|---|
| `p1_v1_cpu` | Text-only probe, matched comparison, 30-run elimination, counterfactual pairs, patient/duplicate controls, metric validation |
| `p2_v1_gpu` | MedGemma and Qwen2.5-VL with no image and with a blank image |
| `p3`–`p5` | Builds SAFER v1.1 (word-boundary injection), re-runs all seven VLMs on it, checks reproducibility |
| `p6`, `p7` | Every analysis and image ablation repeated on v1.1 |
| `p8`, `p9` | Optional external benchmarks: `--rexerr_dir` (ReXErr-v1), `--rexval_dir` (ReXVal) |

Useful options: `--cpu_only` (CPU analyses only, no GPU), `--redo p6_v11_cpu,p7_v11_gpu`,
`--force`, `--n_seeds 30`, `--n_boot 2000`. Run `safer-med run-all --help` for the full list.
Individual stages run with `safer-med analysis --root . --stages paired,metric`.

**GPU stack.** The pipeline was run with Python 3.11, PyTorch 2.10.0 (CUDA 12.8) and vLLM 0.19.0.
Install these before the `[pipeline]` extra, with the CUDA build that matches your GPU:

```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.19.0
pip install "safer-med[pipeline]"
```

Keep `huggingface_hub` below 1.0: `transformers` 4.56 does not import with later versions.

**Without MIMIC-CXR access.** If no benchmark text is present, `safer-med analysis` runs in
labels-only mode on released per-study model outputs. It recomputes every VLM metric, its
confidence intervals and the HalluScore validation, and skips the stages that need report text.
Pass `--id_order` with a file listing the studies in benchmark order (for example a v1 output file)
so that bootstrap intervals match a run with benchmark text exactly:

```bash
safer-med analysis --root . --outputs results-v11/outputs --id_order results-2/outputs/medgemma_v3.jsonl \
    --stages paired,metric,metricval
```

## Data and licences

This package contains code only. SAFER is built from OpenI (open access) and MIMIC-CXR
(credentialed access via PhysioNet). MIMIC-CXR report text must not be redistributed, so
benchmark files are never included and must be rebuilt by each user from the source data
under its Data Use Agreement. ReXErr-v1 and ReXVal are also distributed by PhysioNet under
their own terms.

Before publishing your own results, strip report text from them:

```bash
safer-med export-public SAFER SAFER_public
```

This removes benchmark files, free-text model outputs for MIMIC-CXR studies, image paths,
logs and local file paths, and keeps the labels and scores needed to recompute the metrics.

## Notes

- `run_inference.py` also contains a BioViL-T wrapper. In our environment its checkpoint
  loaded without an image encoder and fell back to a text-only score, so BioViL-T is not part
  of `run-all` or the paper's results.
- Composite scores such as HalluScore are reported for comparability with the paper. In our
  validation no composite variant was robust to degenerate classifiers. Report AUROC and MCC
  with confidence intervals as the primary result, and calibration separately.

## Citation

```bibtex
@inproceedings{rao2027safer,
  title     = {{SAFER}: When Text Beats Vision in Radiology {VLM} Hallucination Detection},
  author    = {Rao, Durgesh and Layek, Shirshendu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Licence

MIT. See `LICENSE`.
