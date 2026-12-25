# Original experiment code

[PathNavigate](../README.md) / [Features](../docs/features.md) / [WSI-VQA](#wsi-vqa) / [BCNB](#slidebench-bcnb) / [Evaluation](#evaluation)

This directory contains the archived inference code, task prompts and scoring functions. The launchers replace machine-specific paths and GPU assignments with environment variables. The source still uses the development name *SurpriseNav*. Run the commands below from the **repository root**.

## Setup

The [quickstart](../README.md#quickstart) includes the download links, environment creation commands and automatic path setup. The examples below show the equivalent manual settings for custom layouts. Use separate environments for [TRIDENT feature extraction](../docs/features.md), the vLLM server and the inference client.

**Server.** The experiments used vLLM 0.19.0 to serve [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). In a dedicated server environment, start an OpenAI-compatible endpoint on a GPU with sufficient memory.

```bash
python -m pip install vllm==0.19.0
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8100
```

**Client.** The original client used Python 3.9, PyTorch 2.7.0 with CUDA 12.6 and Transformers 4.57.6. Install the OpenSlide system library and a compatible PyTorch build. [Client dependencies](requirements.txt) are pinned separately from the server. In another terminal, select a GPU for [Patho-R1-7B](https://github.com/Wenchuan-Zhang/Patho-R1) and [PLIP](https://huggingface.co/vinid/plip). Adjust GPU IDs for your machine.

```bash
python -m pip install -r original/requirements.txt
export CUDA_VISIBLE_DEVICES=1
export PATHO_R1_CKPT=WenchuanZhang/Patho-R1-7B
export PLIP_CKPT=vinid/plip
export VLLM_URL=http://127.0.0.1:8100/v1
export QWEN35_MODEL=Qwen/Qwen3.5-4B
export RESULTS_DIR="$PWD/outputs"
```

Use the exact model name advertised by the server. The client does not load an additional local Qwen checkpoint in vLLM mode. The [shared launcher options](scripts/common.sh) set seed 42, PLIP weight 0.5, 10 jumps, up to 15 VLM calls, two patches per ROI and one round. The final vLLM request uses temperature 0, top_p 1, a 512-token limit and disabled thinking.

## Case archive

Both workflows support the same training index. To use retrieval, build it from **WSI-VQA training annotations and corresponding 5× features**. Use only training data disjoint from the evaluation cases. For BCNB, keep the WSI-VQA index when switching the input feature directories. Do not index the SlideBench-BCNB evaluation CSV.

```bash
export RAG_INDEX="$PWD/indices/wsivqa-train.pt"
python build_rag_index.py \
  --train_json /data/wsivqa/WsiVQA_train.json \
  --feature_dir /data/features/wsivqa-train/5x/5.0x_512px_0px_overlap/features_conch_v15 \
  --output_path "$RAG_INDEX"
```

[The builder](../build_rag_index.py) mean-pools and L2-normalizes a slide's features, then stores `embeddings`, `wsi_ids` and `qa_pairs`. The archived index contained 801 training slides. Its slide IDs did not overlap with the WSI-VQA test or BCNB IDs. The [retriever](main_bcnb_v2.py#L1896) has no query-ID exclusion. With `rag_top_k=3` it considers up to six nearest slides and appends up to five question–answer pairs after keyword filtering. References enter the final answer context.

For a run without retrieval, explicitly set `export RAG_INDEX=""`. A missing index path makes the shell launchers stop. Use a fresh `RESULTS_DIR` when changing settings, since the original scripts resume from existing files.

## WSI-VQA

After [extracting SVS features](../docs/features.md#wsi-vqa), set the client variables and choose the archive setting above.

```bash
export QUESTIONS_FILE=/data/wsivqa/WsiVQA_test.json
export SVS_DIR=/data/wsivqa/slides
export FEATURE_DIR_5X=/data/features/wsivqa/5x/5.0x_512px_0px_overlap/features_conch_v15
export FEATURE_DIR_20X=/data/features/wsivqa/20x/20.0x_512px_0px_overlap/features_conch_v15
bash original/scripts/reproduce_wsivqa_sota.sh
```

The [two-pass launcher](scripts/reproduce_wsivqa_sota.sh) runs [main.py](main.py) twice and invokes [ensemble_eval.py](scripts/ensemble_eval.py).

| Pass | Setting | Answers used |
| --- | --- | --- |
| 1 | Base prompt | Multiple choice |
| 2 | [`--open_ended_cancer_prior`](main.py#L733) | Open-ended |

The prior changes the adjudicator prompt for selected open-ended histological-type questions. It gives priority to invasive findings in the TCGA-BRCA cohort. It does not change every open-ended prompt. The [fixed-answer branch](main.py#L2397) handles vital status and survival time without a visual call. These benchmark rules should be considered when interpreting visual performance.

## SlideBench-BCNB

Use the [JPEG extraction instructions](../docs/features.md#slidebench-bcnb). `SVS_DIR` is the historical name of the input argument. For BCNB it points to the folder of numbered JPEGs.

```bash
export SVS_DIR=/data/bcnb/WSIs
export FEATURE_DIR_5X=/data/features/bcnb/5x/5.0x_512px_0px_overlap/features_conch_v15
export FEATURE_DIR_20X=/data/features/bcnb/20x/20.0x_512px_0px_overlap/features_conch_v15
export QUESTIONS_FILE="$PWD/annotations/BCNB_VQA_test.json"

python original/scripts/convert_bcnb_to_schema.py \
  --csv /data/bcnb/SlideBench-VQA-BCNB.csv \
  --features-5x "$FEATURE_DIR_5X" --output "$QUESTIONS_FILE"
bash original/scripts/run_bcnb.sh
```

The [CSV converter](scripts/convert_bcnb_to_schema.py) reads `Slide, Task, Question, A, B, C, D, Answer`. It reports rows dropped for missing 5× files and writes a sibling `_missing.txt`. Check this list before inference. The full annotation set contains 7,274 questions across 1,058 slides.

The [BCNB launcher](scripts/run_bcnb.sh) runs the saved [main_bcnb_v2.py](main_bcnb_v2.py) on all provided questions. For parallel runs, set a common `NUM_SHARDS` and distinct zero-based `SHARD_ID` and GPU per process. Sharding is by slide. Use one output directory per configuration.

| Component | Implementation |
| --- | --- |
| Native 20× JPEG reader | [Load and crop](main_bcnb_v2.py#L69) |
| Seven-task routing | [Infer task from question and options](main_bcnb_v2.py#L292) |
| Patho-R1 guidance | [Patch-specific prompts](main_bcnb_v2.py#L345) |
| Qwen guidance | [Task prompts and class priors](main_bcnb_v2.py#L424) |
| Magnification and budget | [Task-dependent search](main_bcnb_v2.py#L2792) |

Some of these prompts use cohort frequencies and default answers. In particular, the HER2 status prompt defaults to Negative. HER2 expression uses separate instructions. The two tasks should be inspected separately.

## Evaluation

Score saved predictions on CPU from the repository root. If you already have the [client environment](../README.md#prepare-the-client), activate it and skip the installation below. Otherwise, these packages cover both scoring commands.

```bash
conda create -y -n pathnav-eval python=3.9
conda activate pathnav-eval
python -m pip install Pillow==11.3.0 numpy==2.0.2 pycocotools==2.0.10 pycocoevalcap==1.2
```

Set `RESULTS_DIR` to the parent directory of your predictions. The examples use the default output layout.

```bash
export RESULTS_DIR="${RESULTS_DIR:-$PWD/outputs}"
```

**WSI-VQA.** Use the two directories from the same experiment in pass order.

```bash
python original/scripts/ensemble_eval.py \
  "$RESULTS_DIR/wsivqa-pass1-no-prior" "$RESULTS_DIR/wsivqa-pass2-cancer-prior"
```

The original evaluator joins the two sets on their common questions. It expands MCQ letters to option text and uses SequenceMatcher. Open accuracy uses a case-insensitive substring check in either direction. The final scorer uses saved answers directly. The per-run diagnostic summary in the original inference code has separate normalization logic.

| Scorer | Predictions | BLEU and ROUGE scope |
| --- | --- | --- |
| [Original ensemble](scripts/ensemble_eval.py) | Pass 1 MCQ and pass 2 open | Both types, with expanded MCQ text |
| [Original single run](scripts/eval_pathagent_metrics.py) | One archived run with embedded ground truth | Both types |
| [Modular release](../scripts/eval_wsivqa.py) | Single run, optional annotation join | Open-ended only |

**BCNB.** Use [letter-exact scoring](../scripts/eval_bcnb.py). Point `--questions_file` to the JSON produced by the [CSV converter](#slidebench-bcnb). You can omit that option if every prediction includes `ground_truth`. The example is for a single shard. For several shards, pass the disjoint shard directories for the same run. The evaluator concatenates all records and does not deduplicate repeated predictions.

```bash
python scripts/eval_bcnb.py --questions_file "$PWD/annotations/BCNB_VQA_test.json" \
  --merge --label "PathNavigate BCNB" "$RESULTS_DIR/bcnb-1-shards/shard-0"
```

Overall accuracy counts questions across the seven tasks. The compact paper table averages the two HER2 accuracies for display.

## Protocol notes

- The archived WSI-VQA passes had 726 common predictions out of 735 questions. Nine questions were skipped because one slide lacked 5× features. Always report coverage and the scoring scope alongside accuracy.
- BCNB experiments used multiple prompt revisions and task-specific runs. This release provides the available consolidated source. Running that file on every task is a single-configuration run and may differ from the historical combination.
- The historical H5 lookup matched the first filename with the requested prefix. For numeric IDs, this could read `100.h5` for slide `1`. The [BCNB launcher](scripts/run_bcnb.sh) sets `BCNB_EXACT_IDS=1` to require exact filenames. Set the same variable when invoking the Python entry point directly. The [original prefix fallback](data_processing/feature_utils.py#L25) remains available for inspection.
- The scripts preserve experimental prompts and scoring logic. They do not guarantee exact recovery of every table entry. No historical prediction files or patient slides are distributed.
