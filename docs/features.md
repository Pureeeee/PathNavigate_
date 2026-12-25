# From slides to H5 features

[PathNavigate](../README.md) / Feature extraction

`FEATURE_DIR_5X` and `FEATURE_DIR_20X` point to folders of precomputed patch features. Each slide has one HDF5 file per magnification. You also need the original slide at inference time to read the selected tissue regions. The [quickstart](../README.md#prepare-inputs) sets these paths automatically for the layout below.

## Extraction environment

Use a separate Python 3.10 environment with CUDA-enabled PyTorch. Install OpenSlide and libvips for your platform. The batch runner, processor and patch encoder loader in the experiment checkout match [this TRIDENT revision](https://github.com/mahmoodlab/TRIDENT/tree/bb45da57d2927b9e70bb4f1383c3455e428febb7). From the PathNavigate root, install it outside this repository.

```bash
conda create -y -n pathnav-features python=3.10
conda activate pathnav-features
export TRIDENT_DIR="${TRIDENT_DIR:-$HOME/TRIDENT-pathnavigate}"
git clone https://github.com/mahmoodlab/TRIDENT.git "$TRIDENT_DIR"
git -C "$TRIDENT_DIR" checkout bb45da57d2927b9e70bb4f1383c3455e428febb7
python -m pip install -e "$TRIDENT_DIR"
```

Obtain access to [CONCH v1.5](https://huggingface.co/MahmoodLab/conchv1_5) and authenticate with Hugging Face in this environment. TRIDENT also needs its [HEST segmentation weights](https://huggingface.co/MahmoodLab/hest-tissue-seg). If you already have the CONCH vision weights, add `--checkpoint /path/to/pytorch_model_vision.bin` to the extraction command.

## Extract features

Use a flat directory for each dataset. The launcher runs segmentation, coordinate generation and feature extraction for each scale. It uses 512 × 512 patches, zero overlap and the `conch_v15` encoder. The magnifications run sequentially on GPU 0 by default. Select a different GPU with `--gpu`, reduce the feature batch size with `--batch-size`, or run just one scale with `--mag 5` or `--mag 20`.

### WSI-VQA

Use the original `.svs` filenames. Keep the same slide stem across both scales and the source directory. If a TCGA case has several slides with the same short ID, select the intended slide consistently before extraction. The historical reader takes the first matching prefix.

```bash
python scripts/extract_features.py wsivqa \
  --slides /data/wsivqa/slides --out /data/features/wsivqa
```

If the training slides are separate, extract their 5× features for the [case archive](../original/README.md#case-archive).

```bash
python scripts/extract_features.py wsivqa --mag 5 \
  --slides /data/wsivqa/train-slides --out /data/features/wsivqa-train
```

### SlideBench-BCNB

Use numeric JPEG names such as `1.jpg`, `2.jpg` and `100.jpg`. The launcher calls [the manifest helper](../scripts/prepare_bcnb_mpp_csv.py) to write `bcnb_wsi_list.csv` with columns `wsi,mpp`. The original preprocessing assumed 0.5 µm/pixel at native 20× for these single-resolution images. The reader crops directly from the JPEG.

```bash
python scripts/extract_features.py bcnb \
  --slides /data/bcnb/WSIs --out /data/features/bcnb
```

## Check the output

For an input named `1.jpg`, the two output files are

```text
/data/features/bcnb/
├── 5x/5.0x_512px_0px_overlap/features_conch_v15/1.h5
└── 20x/20.0x_512px_0px_overlap/features_conch_v15/1.h5
```

| H5 key | Shape | Contents |
| --- | --- | --- |
| `coords` | N × 2 | Tile origins (x, y) in level-0 pixels |
| `features` | N × 768 | CONCH v1.5 embeddings in the same row order |

The launcher checks the H5 files for every input slide and prints both feature paths. To repeat this check without loading a model, append `--check-only` to the same command. If a file is missing, inspect the TRIDENT logs under that scale's job directory. Check that the supplied slide list also covers your question IDs. The original inference code skips slides without 5× features.

Continue to [step 3 of the quickstart](../README.md#prepare-the-client). If you configure paths manually, use the directory containing the H5 files directly for each environment variable.
