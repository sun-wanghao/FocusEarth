<h1 align="center">
FocusEarth: Where to Look and What to Preserve<br>
for Ultra-High-Resolution Remote Sensing VQA
</h1>

<p align="center">
  Wanghao Sun<sup>1</sup>,
  Nanqing Liu<sup>1,*</sup>,
  Yu Sun<sup>1</sup>,
  Zhanxuan Hu<sup>1</sup>,
  Qi Ming<sup>2</sup>,
  Heng-Chao Li<sup>3</sup>
</p>

<p align="center">
  <sup>1</sup> Yunnan Normal University &nbsp;
  <sup>2</sup> Beijing University of Technology &nbsp;
  <sup>3</sup> Southwest Jiaotong University
  <br>
  <sub>* Corresponding author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.36278">
    <img src="https://img.shields.io/badge/arXiv-2611.36278-b31b1b" alt="arXiv">
  </a>
  <a href="#citation">
    <img src="https://img.shields.io/badge/BibTeX-Citation-blue" alt="BibTeX">
  </a>
</p>

<p align="center">
  <b>Paper:</b>
  <a href="https://arxiv.org/abs/2611.36278">https://arxiv.org/abs/2611.36278</a>
</p>

## Overview

**FocusEarth** is a training-free framework that connects **where to look** with **what to preserve** for ultra-high-resolution remote sensing visual question answering (UHR RS-VQA).

Entity and context descriptions guide multi-encoder region scoring and selection. FocusEarth maps the selected regions onto a single resized full-scene image, preserves the corresponding visual tokens, and compresses the remaining features through spatially connected aggregation.

On MME-RealWorld-RS, FocusEarth with Qwen3-VL-8B-Instruct reduces the mean visual-token count by **54.0%** and answering-stage latency by **49.0%** relative to direct inference. The reported latency includes input preparation, time to first token, and answer generation, with region scoring and selection performed offline.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of FocusEarth">
</p>

## Benchmarks

| Benchmark | Questions | Accuracy (%) |
| :--- | ---: | ---: |
| [MME-RealWorld-RS](https://huggingface.co/datasets/yifanzhang114/MME-RealWorld) | 3,738 | 55.91 |
| [LRS-VQA](https://huggingface.co/datasets/ll-13/LRS-VQA) | 7,333 | 34.32 |
| [XLRS-Bench-Lite](https://huggingface.co/datasets/initiacms/XLRS-Bench-lite) | 3,080 | 52.99 |
| [LRS-GRO](https://huggingface.co/datasets/HappyBug/LRS-GRO) | 9,734 | 62.85 |

Results reported in our paper using Qwen3-VL-8B-Instruct as the answer model.

## Installation

FocusEarth requires Python 3.12 and a CUDA-capable GPU for inference.

```bash
git clone https://github.com/sun-wanghao/FocusEarth.git
cd FocusEarth

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install .

python -m pip install \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

## Models

Download and verify the pretrained checkpoints from the repository root:

```bash
python scripts/download_models.py
```

| Model | Checkpoint | Role |
| :--- | :--- | :--- |
| CLIP | [ViT-B/32](https://github.com/openai/CLIP) | Region scoring |
| GeoRSCLIP | [ViT-B/32](https://huggingface.co/Zilun/GeoRSCLIP/blob/main/ckpt/RS5M_ViT-B-32.pt) | Region scoring |
| RemoteCLIP | [ViT-B/32](https://huggingface.co/chendelong/RemoteCLIP/blob/main/RemoteCLIP-ViT-B-32.pt) | Region scoring |
| SkyCLIP-50 | [ViT-B/32, Top 50%, Epoch 20](https://opendatasharing.s3.us-west-2.amazonaws.com/SkyScript/ckpt/SkyCLIP_ViT_B32_top50pct.zip) | Region scoring |
| Qwen3-VL | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) | Answer model |

The script uses the default model paths under `models/`. See the [reproduction guide](docs/reproduction.md#checkpoints) for manual setup and verification.

## Data Preparation

Run the corresponding command to prepare your benchmark from its official dataset repository:

```bash
python scripts/prepare_data.py --benchmark mme_realworld_rs
python scripts/prepare_data.py --benchmark lrs_vqa
python scripts/prepare_data.py --benchmark lrs_gro
python scripts/prepare_data.py --benchmark xlrs_bench_lite
```

LRS-VQA requires 7-Zip. For LRS-GRO evaluation, install WordNet 3.0:

```bash
python -m nltk.downloader wordnet
```

See the [data preparation guide](docs/reproduction.md#data-and-resources) for dataset versions, directory layouts, and manual setup. Models and datasets are obtained under their respective terms.

## Evaluation

Run from the repository root:

```bash
python scripts/eval_mme_realworld_rs.py
python scripts/eval_lrs_vqa.py
python scripts/eval_lrs_gro.py
python scripts/eval_xlrs_bench_lite.py
```

Each script uses its corresponding default configuration in [`configs/`](configs/). The default mode performs both inference and evaluation. Results are saved under `outputs/`, including `predictions.jsonl`, `traces.jsonl`, `results.json`, and `run_manifest.json`.

Use `--mode infer` for inference only, or `--mode score --predictions PATH --output-dir PATH` to evaluate saved predictions against the local dataset. Use a new output directory for each run.

- [Implementation guide](docs/implementation.md)
- [Reproduction guide](docs/reproduction.md)

## Citation

If you find our work useful, please consider citing:

```bibtex
@misc{sun2026focusearth,
  title={FocusEarth: Where to Look and What to Preserve for Ultra-High-Resolution Remote Sensing {VQA}},
  author={Sun, Wanghao and Liu, Nanqing and Sun, Yu and Hu, Zhanxuan and Ming, Qi and Li, Heng-Chao},
  year={2026},
  eprint={2611.36278},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.36278}
}
```
## Acknowledgements

- [ZoomSearch](https://github.com/kiki-zyq/ZoomSearch), [WeaveEarth](https://github.com/XianZhi-Ma/WeaveEarth)
- [MME-RealWorld-RS](https://huggingface.co/datasets/yifanzhang114/MME-RealWorld), [LRS-VQA](https://huggingface.co/datasets/ll-13/LRS-VQA), [XLRS-Bench-Lite](https://huggingface.co/datasets/initiacms/XLRS-Bench-lite), [LRS-GRO](https://huggingface.co/datasets/HappyBug/LRS-GRO)
