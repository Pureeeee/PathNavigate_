<p align="center">
  <img src="docs/pathnavigate.svg" width="100%" alt="PathNavigate · Accepted at NeurIPS 2026 · Training-free whole-slide image VQA">
</p>

<h2 align="center">PathNavigate: A Training-Free Pathology Agent with Surprise-Guided Scan and Shared Slide Memory for Whole-Slide Image VQA</h2>

<p align="center">
  <strong>Accepted at NeurIPS 2026</strong><br>
  Chunze Yang, Qidong Liu, Wenjie Zhao, Yue Tang, Jiusong Ge, Di Zhang,<br>
  Jiashuai Liu, Lei Wu, Junbo Lu, Ni Zhang, Xian Wu, Zeyu Gao, Chen Li
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.23559"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2605.23559">PDF</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="docs/features.md">Feature extraction</a> &nbsp;·&nbsp;
  <a href="original/README.md">Inference</a> &nbsp;·&nbsp;
  <a href="original/README.md#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

PathNavigate answers questions about gigapixel pathology slides under a limited viewing budget. It scans a slide at low magnification, ranks candidate regions against a question, then combines local observations with a summary of the slide.

| 01 · Scan | 02 · Search | 03 · Readout |
| --- | --- | --- |
| Online memory identifies unusual regions in 5× CONCH features. | PLIP ranks these candidates by relevance to the question. | Patho-R1 describes selected regions. Qwen combines the evidence and slide context. |

## Quickstart

Use the [original experiment code](original/README.md) for the WSI-VQA two-pass workflow and the BCNB task prompts. The [modular release](docs/modular.md) is the earlier single-pass WSI-VQA implementation. Both use the development name *SurpriseNav*.

| Starting point | Where to begin |
| --- | --- |
| Raw slides | [1 · Prepare inputs](#prepare-inputs) → [2 · Extract features](#extract-features) |
| Existing CONCH v1.5 features | [1 · Set paths](#prepare-inputs) → [3 · Prepare the client](#prepare-the-client) |
| Saved predictions | [Score WSI-VQA or BCNB](original/README.md#evaluation) without starting a model |

### Prepare inputs

**1 · Choose a dataset.** Run the commands in Bash from the repository root. The examples use Conda, Linux and CUDA. Use the same terminal for data preparation and inference.

```bash
git clone https://github.com/Pureeeee/PathNavigate_.git
cd PathNavigate_
export DATA_ROOT=/data
source docs/paths.sh wsivqa    # Replace wsivqa with bcnb for SlideBench-BCNB
```

Set `DATA_ROOT` to your data directory. The [path settings](docs/paths.sh) derive both feature directories, questions, model IDs and output paths. In a new terminal, repeat the last two lines from the repository root. Obtain the inputs for your dataset and, for retrieval, the WSI-VQA training data.

| Input | Files relative to `$DATA_ROOT` | Source |
| --- | --- | --- |
| WSI-VQA | `wsivqa/WsiVQA_test.json` and `wsivqa/slides/*.svs` | [Questions](https://github.com/cpystan/WSI-VQA) · [TCGA-BRCA slides](https://portal.gdc.cancer.gov/projects/TCGA-BRCA) |
| SlideBench-BCNB | `bcnb/SlideBench-VQA-BCNB.csv` and `bcnb/WSIs/1.jpg`, `2.jpg`, … | [Questions](https://huggingface.co/datasets/General-Medical-AI/SlideChat/blob/main/SlideBench-VQA-BCNB.csv) · [BCNB slides](https://bupt-ai-cz.github.io/BCNB/) |
| Case archive for either dataset | `wsivqa/WsiVQA_train.json` and `wsivqa/train-slides/*.svs` | [WSI-VQA training split](https://github.com/cpystan/WSI-VQA) |

Request access to [CONCH v1.5](https://huggingface.co/MahmoodLab/conchv1_5) for extraction and [Patho-R1-7B](https://huggingface.co/WenchuanZhang/Patho-R1-7B) for inference. Authenticate with Hugging Face on the machine that runs the models. You can also point `PATHO_R1_CKPT` and `PLIP_CKPT` at local checkpoints.

### Extract features

**2 · Run once per slide collection.** Install OpenSlide and libvips on the host, then use a dedicated [TRIDENT environment](docs/features.md#extraction-environment).

<details>
<summary>First time only · Install TRIDENT and activate the feature environment</summary>

```bash
conda create -y -n pathnav-features python=3.10
conda activate pathnav-features
git clone https://github.com/mahmoodlab/TRIDENT.git "$TRIDENT_DIR"
git -C "$TRIDENT_DIR" checkout bb45da57d2927b9e70bb4f1383c3455e428febb7
python -m pip install -e "$TRIDENT_DIR"
```

On later runs, use `conda activate pathnav-features`. For a local CONCH checkpoint, see the [feature guide](docs/features.md).

</details>

The first command prepares your selected dataset. Skip the second command if you already have an index or plan to disable retrieval.

```bash
python scripts/extract_features.py "$DATASET" \
  --slides "$SVS_DIR" --out "$FEATURE_ROOT/$DATASET"
python scripts/extract_features.py wsivqa --mag 5 \
  --slides "$DATA_ROOT/wsivqa/train-slides" --out "$FEATURE_ROOT/wsivqa-train"
```

The launcher handles BCNB JPEG metadata automatically. It prints the H5 paths and checks every input slide. Keep the source slides available for inference. For existing features, see [expected filenames and shapes](docs/features.md#check-the-output).

### Prepare the client

**3 · Check features and choose the case archive.** Install the OpenSlide system library. Create the client environment once, then activate it whenever you run inference or evaluation.

```bash
conda create -y -n pathnav-client python=3.9
conda activate pathnav-client
python -m pip install -r original/requirements.txt
python scripts/extract_features.py "$DATASET" --check-only \
  --slides "$SVS_DIR" --out "$FEATURE_ROOT/$DATASET"
```

The check prints the number of slides with valid features at each scale. If your H5 files use a custom layout, set `FEATURE_DIR_5X` and `FEATURE_DIR_20X` directly and skip the layout-specific check.

For the [original retrieval setup](original/README.md#case-archive), build the index once from WSI-VQA training data. Reuse it for BCNB. If you have an existing index, set `export RAG_INDEX=/path/to/index.pt` and skip the build. For a run without retrieval, set `export RAG_INDEX=""` and skip the build.

```bash
if [[ -n "$RAG_INDEX" && ! -f "$RAG_INDEX" ]]; then
  python build_rag_index.py --train_json "$DATA_ROOT/wsivqa/WsiVQA_train.json" \
    --feature_dir "$TRAIN_FEATURE_DIR_5X" --output_path "$RAG_INDEX"
fi
```

### Start the server

**4 · Keep this running in a second terminal.** The example reserves GPU 0 for Qwen and GPU 1 for the client. Adjust the device IDs for your machine. If you already serve Qwen, set `VLLM_URL` and `QWEN35_MODEL` in the client terminal and skip this step.

```bash
conda create -y -n pathnav-server python=3.11
conda activate pathnav-server
python -m pip install vllm==0.19.0
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8100
```

### Run inference and evaluation

**5 · Back in the client terminal**, check that the endpoint lists the model named by `QWEN35_MODEL`. Run only the section for the dataset you selected in step 1.

```bash
export CUDA_VISIBLE_DEVICES=1
curl -fsS "$VLLM_URL/models"
```

#### WSI-VQA

```bash
[[ "$DATASET" == wsivqa ]] && bash original/scripts/reproduce_wsivqa_sota.sh
```

This runs [both passes](original/README.md#wsi-vqa) and prints the ensemble scores automatically. The two prediction directories are `wsivqa-pass1-no-prior` and `wsivqa-pass2-cancer-prior` under `$RESULTS_DIR`. To score them again, see [evaluation](original/README.md#evaluation).

#### SlideBench-BCNB

Make sure the client terminal shows `bcnb` for `echo "$DATASET"`. To switch from WSI-VQA, run `source docs/paths.sh bcnb` and prepare the BCNB features.

```bash
[[ "$DATASET" == bcnb ]] && python original/scripts/convert_bcnb_to_schema.py \
  --csv "$DATA_ROOT/bcnb/SlideBench-VQA-BCNB.csv" \
  --features-5x "$FEATURE_DIR_5X" --output "$QUESTIONS_FILE"
```

Check the conversion report before launching. The full CSV has 7,274 questions. If any rows were dropped, inspect `annotations/BCNB_VQA_test_missing.txt`, restore the missing features and repeat the conversion. The next two commands run [one shard](original/README.md#slidebench-bcnb) and score it.

```bash
if [[ "$DATASET" == bcnb ]]; then
  NUM_SHARDS=1 SHARD_ID=0 bash original/scripts/run_bcnb.sh && \
    python scripts/eval_bcnb.py --questions_file "$QUESTIONS_FILE" \
      --merge --label "PathNavigate BCNB" "$RESULTS_DIR/bcnb-1-shards/shard-0"
fi
```

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing H5 files | Point `FEATURE_DIR_5X` and `FEATURE_DIR_20X` at the folders containing the H5 files. Check slide names and the [feature layout](docs/features.md#check-the-output). |
| Model missing or connection refused | Wait for the server to finish loading. Match `QWEN35_MODEL` to the ID returned by `$VLLM_URL/models`. |
| Questions skipped on restart | The launchers resume existing outputs. When changing settings, select a fresh `RESULTS_DIR` before running. |
| Different scores across scripts | Compare the prediction counts, [metric scope](original/README.md#evaluation) and [protocol notes](original/README.md#protocol-notes). |

For research use. The experiment guide describes the [prompt settings and task-specific rules](original/README.md#wsi-vqa) used in these benchmarks.

## Citation

```bibtex
@inproceedings{yang2026pathnavigate,
  title     = {{PathNavigate}: A Training-Free Pathology Agent with Surprise-Guided Scan and Shared Slide Memory for Whole-Slide Image {VQA}},
  author    = {Yang, Chunze and Liu, Qidong and Zhao, Wenjie and Tang, Yue and Ge, Jiusong and Zhang, Di and Liu, Jiashuai and Wu, Lei and Lu, Junbo and Zhang, Ni and Wu, Xian and Gao, Zeyu and Li, Chen},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2605.23559}
}
```

## Acknowledgements

We thank the authors of [TRIDENT](https://github.com/mahmoodlab/TRIDENT), [CONCH v1.5](https://huggingface.co/MahmoodLab/conchv1_5), [PLIP](https://huggingface.co/vinid/plip), [Patho-R1](https://github.com/Wenchuan-Zhang/Patho-R1) and [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B), and the teams behind the WSI-VQA and SlideBench-BCNB benchmarks.
