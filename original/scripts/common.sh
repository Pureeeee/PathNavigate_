# Shared settings from the two-pass WSI-VQA and BCNB runs.
# Source this file from a launcher. All relative paths are resolved from the caller's directory.
original_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python}
results=${RESULTS_DIR:-outputs}

: "${PATHO_R1_CKPT:?Set PATHO_R1_CKPT to the Patho-R1-7B checkpoint}"
: "${PLIP_CKPT:?Set PLIP_CKPT to the PLIP checkpoint}"
: "${QWEN35_MODEL:?Set QWEN35_MODEL to the served Qwen3.5-4B model name}"
: "${QUESTIONS_FILE:?Set QUESTIONS_FILE to the dataset question JSON}"
: "${FEATURE_DIR_5X:?Set FEATURE_DIR_5X to the 5x H5 directory}"
: "${FEATURE_DIR_20X:?Set FEATURE_DIR_20X to the 20x H5 directory}"
: "${SVS_DIR:?Set SVS_DIR to the original slide directory}"
: "${RAG_INDEX?Set RAG_INDEX to the training index path or explicitly export RAG_INDEX='' to disable retrieval}"
for dir in "$FEATURE_DIR_5X" "$FEATURE_DIR_20X" "$SVS_DIR"; do
    if [[ ! -d "$dir" ]]; then echo "Missing input directory: $dir" >&2; exit 1; fi
done
if [[ ! -f "$QUESTIONS_FILE" ]]; then echo "Missing questions: $QUESTIONS_FILE" >&2; exit 1; fi
if [[ -n "$RAG_INDEX" && ! -f "$RAG_INDEX" ]]; then echo "Missing index: $RAG_INDEX" >&2; exit 1; fi

common=(
    --qwen_ckpt "${QWEN_CKPT:-$QWEN35_MODEL}"
    --patho_r1_ckpt "$PATHO_R1_CKPT"
    --questions_file "$QUESTIONS_FILE"
    --feature_dir_5x "$FEATURE_DIR_5X" --feature_dir_20x "$FEATURE_DIR_20X"
    --svs_dir "$SVS_DIR" --yaad_dim 768
    --query_navigation --plip_ckpt "$PLIP_CKPT" --query_alpha 0.5
    --vllm_url "${VLLM_URL:-http://localhost:8100/v1}" --vllm_model "$QWEN35_MODEL"
    --vlm_device "${VLM_DEVICE:-cuda:0}" --plip_device "${PLIP_DEVICE:-cuda:0}"
    --no_mcq_debiasing --seed 42 --top_k_jumps 10 --max_reflection_rounds 1
    --max_vlm_calls 15 --top_n_per_roi 2 --multi_scale
    --rag_index "$RAG_INDEX" --rag_top_k 3
)
