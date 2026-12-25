# Source from the repository root with: source docs/paths.sh wsivqa
# Select one dataset. All three environments can use the same paths.
case "${1:-}" in
    wsivqa|bcnb) ;;
    *) echo "Usage: source docs/paths.sh {wsivqa|bcnb}" >&2; return 2 ;;
esac

export DATASET="$1"
export DATA_ROOT="${DATA_ROOT:-/data}"
export FEATURE_ROOT="${FEATURE_ROOT:-$DATA_ROOT/features}"
export TRIDENT_DIR="${TRIDENT_DIR:-$HOME/TRIDENT-pathnavigate}"
export RESULTS_DIR="${RESULTS_DIR:-$PWD/outputs}"
export PATHO_R1_CKPT="${PATHO_R1_CKPT:-WenchuanZhang/Patho-R1-7B}"
export PLIP_CKPT="${PLIP_CKPT:-vinid/plip}"
export QWEN35_MODEL="${QWEN35_MODEL:-Qwen/Qwen3.5-4B}"
export VLLM_URL="${VLLM_URL:-http://127.0.0.1:8100/v1}"

# Preserve an explicitly empty RAG_INDEX for archive-free runs.
export RAG_INDEX="${RAG_INDEX-$PWD/indices/wsivqa-train.pt}"
export TRAIN_FEATURE_DIR_5X="$FEATURE_ROOT/wsivqa-train/5x/5.0x_512px_0px_overlap/features_conch_v15"
export FEATURE_DIR_5X="$FEATURE_ROOT/$DATASET/5x/5.0x_512px_0px_overlap/features_conch_v15"
export FEATURE_DIR_20X="$FEATURE_ROOT/$DATASET/20x/20.0x_512px_0px_overlap/features_conch_v15"

if [[ $DATASET == wsivqa ]]; then
    export SVS_DIR="$DATA_ROOT/wsivqa/slides"
    export QUESTIONS_FILE="$DATA_ROOT/wsivqa/WsiVQA_test.json"
else
    export SVS_DIR="$DATA_ROOT/bcnb/WSIs"
    export QUESTIONS_FILE="$PWD/annotations/BCNB_VQA_test.json"
fi
