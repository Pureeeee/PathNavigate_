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
  <a href="docs/features.md">Feature extraction</a> &nbsp;·&nbsp;
  <a href="original/README.md">Inference</a> &nbsp;·&nbsp;
  <a href="original/README.md#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

PathNavigate answers questions about gigapixel pathology slides under a limited viewing budget. It scans a slide at low magnification, ranks candidate regions against a question, then combines local observations with a summary of the slide.

| 01 · Scan | 02 · Search | 03 · Readout |
| --- | --- | --- |
| Online memory identifies unusual regions in 5× CONCH features. | PLIP ranks these candidates by relevance to the question. | Patho-R1 describes selected regions. Qwen combines the evidence and slide context. |

## Run PathNavigate

Start with the [environment setup](original/README.md#setup) and [feature guide](docs/features.md). Commands run from the repository root. Model weights and slides are obtained separately.

| I have… | Start here | Main entry point |
| --- | --- | --- |
| Raw WSI-VQA slides or BCNB JPEGs | [Extract 5× and 20× features](docs/features.md#extract-features) | [TRIDENT launcher](scripts/extract_features.py) |
| WSI-VQA training annotations | [Build the case archive](original/README.md#case-archive) | [Index builder](build_rag_index.py) |
| WSI-VQA questions and features | [Run both prompt settings](original/README.md#wsi-vqa) | [Two-pass launcher](original/scripts/reproduce_wsivqa_sota.sh) |
| SlideBench-BCNB CSV and features | [Convert questions and run BCNB](original/README.md#slidebench-bcnb) | [BCNB launcher](original/scripts/run_bcnb.sh) |
| Saved predictions | [Select the scoring protocol](original/README.md#evaluation) | [WSI-VQA](original/scripts/ensemble_eval.py) · [BCNB](scripts/eval_bcnb.py) |

### Which code should I use?

- **[Original experiment code](original/README.md)** includes the WSI-VQA prompt prior, two-pass evaluation, BCNB image reader and task-specific guidance. See the [protocol notes](original/README.md#protocol-notes) for data coverage, prompt versions and slide matching.
- **[Modular release](docs/modular.md)** retains the earlier single-pass WSI-VQA interface under [`surprisenav/`](surprisenav). *SurpriseNav* is the development name used in the source.

For research use. Some benchmark answers use dataset priors or fixed rules. See the [prompt and scoring details](original/README.md#evaluation) before interpreting the results.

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
