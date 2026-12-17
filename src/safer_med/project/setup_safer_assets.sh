#!/usr/bin/env bash
# =============================================================================
# SAFER — put every dataset under  SAFER/datasets/  and every model under
# SAFER/models/, and wire the existing code to find them.
#
# Run from the SAFER folder (the one containing code/ results/ results-2/):
#
#   bash setup_safer_assets.sh                 # layout + config + rebuttal models
#   bash setup_safer_assets.sh --all-models    # all 8 models (~135 GB)
#   bash setup_safer_assets.sh --reuse ../Health2/data/v1   # link the data you already
#                                                           # downloaded for the paper
#   bash setup_safer_assets.sh --skip-data     # models only
#   bash setup_safer_assets.sh --skip-models   # datasets only
#   bash setup_safer_assets.sh --verify-only   # just check everything
#
# Final layout:
#   SAFER/
#     code/v1/        <- your code moved here (scripts compute ROOT = parents[3])
#     datasets/
#       raw/
#         indiana_reports.csv, indiana_projections.csv
#         images/images_normalized/*.png          (OpenI / IU X-ray)
#         mimiccxr/mimic_cxr_aug_{train,validate}.csv
#         mimiccxr/official_data_iccv_final/files/p10..p19/
#       processed/    <- benchmark_multi_v1.jsonl (built by Stage 1)
#     models/
#       medgemma-27b-it/  Qwen2.5-VL-7B-Instruct/  BiomedVLP-BioViL-T/  ...
#     results/  results-2/   (untouched; config points outputs at results-2/)
# =============================================================================
set -euo pipefail

ROOT="$(pwd)"
REUSE=""
ALL_MODELS=0
SKIP_DATA=0
SKIP_MODELS=0
VERIFY_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reuse)       REUSE="$(realpath "$2")"; shift 2 ;;
    --all-models)  ALL_MODELS=1; shift ;;
    --skip-data)   SKIP_DATA=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    -h|--help)     sed -n 2,30p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

say()  { printf "\n\033[1;34m== %s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m[warn] %s\033[0m\n" "$*"; }
die()  { printf "\033[1;31m[error] %s\033[0m\n" "$*"; exit 1; }

[[ -d "$ROOT/code" && -d "$ROOT/results-2" ]] || die "run this from the SAFER folder (needs code/ and results-2/)"

DATA="$ROOT/datasets"
RAW="$DATA/raw"
PROC="$DATA/processed"
MODELS="$ROOT/models"

# --------------------------------------------------------------------------
# 1. Code layout: scripts expect ROOT/code/v1/config.yaml with ROOT = parents[3]
# --------------------------------------------------------------------------
fix_layout() {
  say "1/5  Code layout -> code/v1/"
  if [[ -f "$ROOT/code/v1/config.yaml" ]]; then
    echo "  already in code/v1/"
  else
    mkdir -p "$ROOT/code/v1"
    shopt -s dotglob
    for item in "$ROOT"/code/*; do
      [[ "$(basename "$item")" == "v1" ]] && continue
      mv "$item" "$ROOT/code/v1/"
    done
    shopt -u dotglob
    echo "  moved code/* -> code/v1/"
  fi

  local cfg="$ROOT/code/v1/config.yaml"
  [[ -f "$cfg.orig" ]] || cp "$cfg" "$cfg.orig"
  # Relative to ROOT (= SAFER). Only the six keys in the paths: block change.
  python3 - "$cfg" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()
new = {
    "data_raw":       "datasets/raw",
    "data_processed": "datasets/processed",
    "models":         "models",
    "outputs":        "results-2/outputs",
    "metrics":        "results-2/metrics",
    "figures":        "results/figures",
}
for k, v in new.items():
    s, n = re.subn(rf'(^\s+{k}:\s*)"[^"]*"', rf'\g<1>"{v}"', s, count=1, flags=re.M)
    print(f"  config paths.{k:15s} -> {v}" + ("" if n else "   [NOT FOUND — edit by hand]"))
open(p, "w").write(s)
PY
  echo "  original saved as code/v1/config.yaml.orig"
}

# --------------------------------------------------------------------------
# 2. Tools + disk
# --------------------------------------------------------------------------
check_tools() {
  say "2/5  Tools and disk space"
  if command -v hf >/dev/null; then HF="hf download"
  elif command -v huggingface-cli >/dev/null; then HF="huggingface-cli download"
  else HF=""; warn "no 'hf' CLI — pip install -U 'huggingface_hub[cli]'"; fi
  command -v kaggle >/dev/null || warn "no 'kaggle' CLI — pip install kaggle, and put kaggle.json in ~/.kaggle/"
  df -h "$ROOT" | tail -1 | awk '{print "  free space on this disk: "$4}'
  echo "  needs ~6 GB (OpenI) + ~your MIMIC mirror size + 90 GB (rebuttal models) or ~135 GB (all models)"
}

# --------------------------------------------------------------------------
# 3. Datasets
# --------------------------------------------------------------------------
link_or_copy() {  # $1 src  $2 dst
  if [[ -e "$2" ]]; then echo "  exists: $2"; return; fi
  ln -s "$1" "$2" && echo "  linked $2 -> $1"
}

get_data() {
  say "3/5  Datasets -> datasets/"
  mkdir -p "$RAW" "$PROC"

  if [[ -n "$REUSE" ]]; then
    [[ -d "$REUSE/raw" ]] || die "--reuse expects a folder containing raw/ (e.g. ../Health2/data/v1)"
    for f in indiana_reports.csv indiana_projections.csv images mimiccxr; do
      [[ -e "$REUSE/raw/$f" ]] && link_or_copy "$REUSE/raw/$f" "$RAW/$f"
    done
    [[ -f "$REUSE/processed/benchmark_multi_v1.jsonl" && ! -e "$PROC/benchmark_multi_v1.jsonl" ]] && \
      cp "$REUSE/processed/benchmark_multi_v1.jsonl" "$PROC/" && echo "  copied original benchmark_multi_v1.jsonl"
    if [[ -d "$REUSE/models" && ! -e "$MODELS" ]]; then
      ln -s "$REUSE/models" "$MODELS" && echo "  linked models/ -> $REUSE/models"
    fi
  fi

  # OpenI / IU X-ray. The CSV + images_normalized layout the code reads is the
  # Kaggle packaging (raddar/chest-xrays-indiana-university); the NLM tarball
  # ships XML reports, not these CSVs.
  if [[ ! -f "$RAW/indiana_reports.csv" ]]; then
    echo "  downloading OpenI (Kaggle: raddar/chest-xrays-indiana-university) ..."
    kaggle datasets download -d raddar/chest-xrays-indiana-university -p "$RAW" --unzip
  else
    echo "  OpenI present"
  fi

  # MIMIC-CXR. The paper's numbers were built from this Kaggle mirror; keep it
  # only if that is compatible with your PhysioNet credentials / DUA.
  if [[ ! -f "$RAW/mimiccxr/mimic_cxr_aug_train.csv" ]]; then
    warn "MIMIC-CXR: the paper used the Kaggle mirror simhadrisadaram/mimic-cxr-dataset."
    warn "MIMIC-CXR is PhysioNet credentialed data; confirm your DUA permits this source."
    read -r -p "  Download that mirror now? [y/N] " ans
    if [[ "${ans:-N}" =~ ^[Yy]$ ]]; then
      mkdir -p "$RAW/mimiccxr"
      kaggle datasets download -d simhadrisadaram/mimic-cxr-dataset -p "$RAW/mimiccxr" --unzip
    else
      echo "  skipped MIMIC-CXR"
    fi
  else
    echo "  MIMIC-CXR present"
  fi
}

# --------------------------------------------------------------------------
# 4. Models  (local folder names must match config.yaml local_dir values)
# --------------------------------------------------------------------------
declare -A REPO=(
  [medgemma-27b-it]="google/medgemma-27b-it"
  [Qwen2.5-VL-7B-Instruct]="Qwen/Qwen2.5-VL-7B-Instruct"
  [BiomedVLP-BioViL-T]="microsoft/BiomedVLP-BioViL-T"
  [llava-1.5-13b-hf]="llava-hf/llava-1.5-13b-hf"
  [Phi-3-vision-128k-instruct]="microsoft/Phi-3-vision-128k-instruct"
  [CheXagent-8b]="StanfordAIMI/CheXagent-8b"
  [BiomedCLIP-PubMedBERT_256-vit_base_patch16_224]="microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
  [blip2-opt-6.7b]="Salesforce/blip2-opt-6.7b"
)
# Needed for the rebuttal: zero-shot no-image runs (MedGemma, Qwen) + BioViL-T rerun.
REBUTTAL_SET=(medgemma-27b-it Qwen2.5-VL-7B-Instruct BiomedVLP-BioViL-T)
ALL_SET=(medgemma-27b-it Qwen2.5-VL-7B-Instruct BiomedVLP-BioViL-T llava-1.5-13b-hf
         Phi-3-vision-128k-instruct CheXagent-8b BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 blip2-opt-6.7b)

get_models() {
  say "4/5  Models -> models/"
  [[ -n "$HF" ]] || die "install the Hugging Face CLI first"
  mkdir -p "$MODELS"
  local set=("${REBUTTAL_SET[@]}")
  [[ $ALL_MODELS -eq 1 ]] && set=("${ALL_SET[@]}")
  echo "  MedGemma is gated: accept the licence at https://huggingface.co/google/medgemma-27b-it and run 'hf auth login' first."
  for d in "${set[@]}"; do
    if [[ -f "$MODELS/$d/config.json" || -f "$MODELS/$d/open_clip_config.json" ]]; then
      echo "  present: $d"; continue
    fi
    echo "  downloading ${REPO[$d]} -> models/$d"
    $HF "${REPO[$d]}" --local-dir "$MODELS/$d" --repo-type model
  done
}

# --------------------------------------------------------------------------
# 5. Verify
# --------------------------------------------------------------------------
verify() {
  say "5/5  Verify"
  python3 - "$ROOT" <<'PY'
import json, sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
cfg_p = root / "code/v1/config.yaml"
ok = True
def chk(label, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'ok' if cond else '--'}] {label} {extra}")

chk("code/v1/config.yaml", cfg_p.exists())
cfg = yaml.safe_load(open(cfg_p))
P = {k: root / v for k, v in cfg["paths"].items()}
raw = P["data_raw"]
imgs = raw / "images" / "images_normalized"
chk("OpenI reports CSV", (raw / "indiana_reports.csv").exists())
chk("OpenI projections CSV", (raw / "indiana_projections.csv").exists())
n_img = len(list(imgs.glob("*.png"))) if imgs.exists() else 0
chk("OpenI images", n_img > 3000, f"({n_img} png)")
mim = raw / "mimiccxr"
chk("MIMIC CSV", (mim / "mimic_cxr_aug_train.csv").exists())
chk("MIMIC images", (mim / "official_data_iccv_final" / "files").exists())

for d in ["medgemma-27b-it", "Qwen2.5-VL-7B-Instruct", "BiomedVLP-BioViL-T", "llava-1.5-13b-hf",
          "Phi-3-vision-128k-instruct", "CheXagent-8b",
          "BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "blip2-opt-6.7b"]:
    md = P["models"] / d
    has = md.exists() and (any(md.rglob("*.safetensors")) or any(md.rglob("*.bin")))
    print(f"  [{'ok' if has else '  '}] model {d}")

chk("outputs dir", P["outputs"].exists(), str(P["outputs"]))

# If a benchmark file exists, it must match the outputs the paper was scored on,
# otherwise resumed inference would silently mix two different benchmarks.
bench = P["data_processed"] / "benchmark_multi_v1.jsonl"
ref = P["outputs"] / "medgemma_v3.jsonl"
if bench.exists() and ref.exists():
    b = [json.loads(l) for l in open(bench)]
    r = [json.loads(l) for l in open(ref)]
    same_ids = [x["id"] for x in b] == [x["id"] for x in r]
    lab_b = [bool(x["hallucinated"]) for x in b]
    lab_r = [str(x["gt_hallucinated"]) == "True" for x in r]
    chk("benchmark matches released outputs (ids, order, labels)",
        same_ids and lab_b == lab_r, f"({len(b)} vs {len(r)} rows)")
else:
    print("  [  ] benchmark_multi_v1.jsonl not built yet "
          "(cd code/v1/01_data_prep && python build_benchmark_multi.py), then re-run --verify-only")
print("\n  ALL REQUIRED PRESENT" if ok else "\n  some items missing (see [--] above)")
PY
}

if [[ $VERIFY_ONLY -eq 1 ]]; then verify; exit 0; fi
fix_layout
check_tools
[[ $SKIP_DATA -eq 1 ]]   || get_data
[[ $SKIP_MODELS -eq 1 ]] || get_models
verify

cat <<EOF

Next:
  cd code/v1/01_data_prep && python build_benchmark_multi.py      # only if datasets/processed is empty
  cd $ROOT && bash setup_safer_assets.sh --verify-only            # must say benchmark matches outputs
  safer-med run-all --root $ROOT --gpu_id 0                      # every experiment
  safer-med run-all --root $ROOT --cpu_only                      # CPU analyses only
EOF
