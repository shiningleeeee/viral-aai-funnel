#!/usr/bin/env bash
# One-click end-to-end runner: CSV -> Stage-1 -> Boltz-2.2.1 -> [optional Chai-1 v2] -> Dual-Model Fusion.
#
# Example (Stage-1 + Boltz-2 + GFP decoy):
#   bash scripts/run_pipeline.sh \
#     --input examples/sample_antibodies.csv \
#     --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350" \
#     --out_dir runs/demo --top_k 10 --gfp_decoy
#
# Example (Full heterogeneous Boltz-2 + Chai-1 dual-model pipeline):
#   bash scripts/run_pipeline.sh \
#     --input examples/sample_antibodies.csv \
#     --targets "EBV_gB EBV_gp350" --out_dir runs/demo_dual --top_k 5 --with_chai1
set -euo pipefail

STAGE1_PY="${STAGE1_PY:-python}"
BOLTZ_BIN="${BOLTZ_BIN:-boltz}"
CHAI1_PY="${CHAI1_PY:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

INPUT=""
TARGETS="EBV_gB EBV_gH_gL_gp42 EBV_EBNA1_DBD CHIKV_E2_AB_trimer"
CUSTOM_AG=""
OUT_DIR="runs/latest"
TOP_K=10
SAMPLES=4
STEPS=75
RECYCLES=3
MSA_SUBSAMPLE=256
SEED=42
USE_MSA_SERVER=1
DUAL_TPL=0
ADD_NGLYCANS=0
GFP_DECOY=0
WITH_CHAI1=0
USE_PROD=0
NO_KERNELS=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) INPUT="$2"; shift 2 ;;
    --targets) TARGETS="$2"; shift 2 ;;
    --custom_ag) CUSTOM_AG="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --top_k) TOP_K="$2"; shift 2 ;;
    --samples) SAMPLES="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --recycles) RECYCLES="$2"; shift 2 ;;
    --msa_subsample) MSA_SUBSAMPLE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dual_template) DUAL_TPL=1; shift ;;
    --add_nglycans) ADD_NGLYCANS=1; shift ;;
    --gfp_decoy) GFP_DECOY=1; shift ;;
    --with_chai1) WITH_CHAI1=1; shift ;;
    --use_prod) USE_PROD=1; shift ;;
    --no_msa_server) USE_MSA_SERVER=0; shift ;;
    --use_kernels) NO_KERNELS=0; shift ;;
    --dry_run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      echo "Flags: --input CSV --targets 'T1 T2' [--custom_ag SEQ] --out_dir DIR --top_k N"
      echo "       --samples 4 --steps 75 --recycles 3 --msa_subsample 256 --seed 42"
      echo "       [--dual_template] [--add_nglycans] [--gfp_decoy] [--with_chai1] [--use_prod] [--dry_run]"
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$INPUT" ]]; then
  echo "[ERROR] --input CSV is required (must contain columns: name, vh, vl)." >&2
  exit 1
fi

run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "0" ]]; then
    "$@"
  fi
}

mkdir -p "$OUT_DIR"

# ---- Step 1: Stage-1 sequence scoring + YAML / FASTA emission ----
S1_ARGS=(src/predict_v3.py --input "$INPUT" --out "$OUT_DIR/stage1_scores.csv"
         --emit_boltz_dir "$OUT_DIR/boltz_yamls" --top_k "$TOP_K")
if [[ -n "$CUSTOM_AG" ]]; then
  S1_ARGS+=(--custom_ag "$CUSTOM_AG")
else
  # shellcheck disable=SC2206
  T_ARR=($TARGETS)
  S1_ARGS+=(--targets "${T_ARR[@]}")
fi
[[ "$USE_PROD" == "1" ]] && S1_ARGS+=(--use_prod)
[[ "$DUAL_TPL" == "1" ]] && S1_ARGS+=(--dual_template_mode)
[[ "$ADD_NGLYCANS" == "1" ]] && S1_ARGS+=(--add_nglycans)
[[ "$GFP_DECOY" == "1" ]] && S1_ARGS+=(--emit_decoy_gfp)
[[ "$WITH_CHAI1" == "1" ]] && S1_ARGS+=(--emit_chai1_dir "$OUT_DIR/chai1_fastas")

echo "=== [Stage 1] Sequence screening (paired IgBert + ESM-2 650M) ==="
run_cmd "$STAGE1_PY" "${S1_ARGS[@]}"

# ---- Step 2a: Boltz-2.2.1 3D co-folding ----
B_ARGS=(predict "$OUT_DIR/boltz_yamls" --out_dir "$OUT_DIR/boltz_out" --model boltz2
        --recycling_steps "$RECYCLES" --sampling_steps "$STEPS" --diffusion_samples "$SAMPLES"
        --max_parallel_samples 1 --num_subsampled_msa "$MSA_SUBSAMPLE" --seed "$SEED"
        --accelerator gpu --devices 1)
[[ "$USE_MSA_SERVER" == "1" ]] && B_ARGS+=(--use_msa_server)
[[ "$NO_KERNELS" == "1" ]] && B_ARGS+=(--no_kernels)

echo "=== [Stage 2a] Boltz-2.2.1 co-folding ==="
run_cmd "$BOLTZ_BIN" "${B_ARGS[@]}"

echo "=== [Stage 2a Parse] Extracting strict protein-only ipTM, PAE & physics ==="
run_cmd "$STAGE1_PY" src/predict_v3.py \
  --parse_boltz_dir "$OUT_DIR/boltz_out" \
  --out "$OUT_DIR/boltz2_scores.csv"

# ---- Step 2b (Optional): Chai-1 v2 (reusing Boltz-2 MSAs!) + Dual-Model 50/50 rank fusion ----
if [[ "$WITH_CHAI1" == "1" ]]; then
  if [[ -z "$CHAI1_PY" ]]; then
    echo "[ERROR] --with_chai1 set, please export CHAI1_PY=/path/to/venv_chai1/bin/python" >&2
    exit 1
  fi
  echo "=== [Stage 2b] Chai-1 v2 co-folding (reusing Boltz-2 MSAs) ==="
  run_cmd "$CHAI1_PY" src/run_chai1.py \
    --fasta_dir "$OUT_DIR/chai1_fastas" \
    --boltz_msa_dir "$OUT_DIR/boltz_out" \
    --msa_cache_dir "$OUT_DIR/chai1_msas" \
    --out_dir "$OUT_DIR/chai1_out" \
    --out_csv "$OUT_DIR/chai1_scores.csv" \
    --recycles "$RECYCLES" --steps "$STEPS" --samples "$SAMPLES" --seed "$SEED"

  echo "=== [Fusion] Zero-tuning 50/50 dual-model rank fusion ==="
  run_cmd "$STAGE1_PY" src/predict_v3.py \
    --fuse_boltz_csv "$OUT_DIR/boltz2_scores.csv" \
    --fuse_chai1_csv "$OUT_DIR/chai1_scores.csv" \
    --out "$OUT_DIR/dual_model_fused.csv"
fi

echo ""
echo "Pipeline finished! Key outputs in $OUT_DIR/:"
echo "  - $OUT_DIR/stage1_scores.csv"
echo "  - $OUT_DIR/boltz2_scores.csv"
[[ "$WITH_CHAI1" == "1" ]] && echo "  - $OUT_DIR/chai1_scores.csv" && echo "  - $OUT_DIR/dual_model_fused.csv"
