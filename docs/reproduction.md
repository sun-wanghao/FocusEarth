# Reproduction Guide

## Environment

Follow the [installation instructions](../README.md#installation) to set up Python 3.12 and `en_core_web_sm` 3.8.0. The Python dependencies are specified in [requirements.txt](../requirements.txt) and [pyproject.toml](../pyproject.toml). Inference requires a CUDA-capable GPU with sufficient memory. The Qwen3-VL integration uses Transformers 4.57.6 and Accelerate 1.12.0.

Run all commands from the repository root.

## Checkpoints

Download and verify the four scoring encoders and the answer model:

```bash
python scripts/download_models.py
```

The default checkpoint layout is:

```text
models/
├── CLIP/ViT-B-32.pt
├── GeoRSCLIP/RS5M_ViT-B-32.pt
├── RemoteCLIP/RemoteCLIP-ViT-B-32.pt
├── SkyCLIP-50/epoch_20.pt
└── Qwen3-VL-8B-Instruct/
```

The answer model is `Qwen/Qwen3-VL-8B-Instruct` at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. Keep the complete snapshot, including its model configuration, processor, tokenizer, and weight shards, in the indicated directory. The Qwen snapshot requires approximately 17.5 GB, in addition to the encoder weights and download cache.

The [model preparation script](../scripts/download_models.py) verifies encoder SHA-256 hashes and Qwen snapshot file identities. Use `--only` with `CLIP`, `GeoRSCLIP`, `RemoteCLIP`, `SkyCLIP-50`, or `Qwen` to prepare individual models. Use `--config PATH` for custom checkpoint paths, or `--check-only` to verify existing checkpoints without downloading weights (Qwen verification uses online metadata). Verified files are reused on subsequent runs. Move an invalid checkpoint aside before downloading its replacement. Use trusted checkpoint files.

For manual preparation, use the model sources in the [README](../README.md#models). The expected encoder hashes are:

| Encoder | SHA-256 |
| :--- | :--- |
| CLIP ViT-B/32 | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |
| GeoRSCLIP RS5M ViT-B/32 | `129bafaa6a097b8be52e2babf27d24f0a934dae919201e538dc698611bd1ea01` |
| RemoteCLIP ViT-B/32 | `60014e395d930a3f2963d1d89c8522bf4ad56775571e4356e866864789af85c4` |
| SkyCLIP-50 ViT-B/32 | `69ba9fa7089322a83e9164fe515a222bcece2a715888db5749ab5ce4d1602313` |

## Data and resources

### Automatic preparation

Prepare the benchmark to be evaluated:

```bash
python scripts/prepare_data.py --benchmark mme_realworld_rs
python scripts/prepare_data.py --benchmark lrs_vqa
python scripts/prepare_data.py --benchmark lrs_gro
python scripts/prepare_data.py --benchmark xlrs_bench_lite
```

The [data preparation script](../scripts/prepare_data.py) retrieves native files at the revisions below, verifies file inventories and content identities, extracts image archives, and organizes the dataset under `data/`. The benchmark loader checks the annotation population and image references. Existing datasets are reused after local layout and population checks; use `--check-only` for these checks without downloading. Downloaded files are cached under `data/.downloads/`.

| Benchmark | Dataset repository | Revision | Resources |
| :--- | :--- | :--- | :--- |
| MME-RealWorld-RS | [MME-RealWorld](https://huggingface.co/datasets/yifanzhang114/MME-RealWorld) | `fe3602f7ddbd4dbf038ebb00eefa1cb5b6327c81` | JSON, 12 remote-sensing tar.gz parts |
| LRS-VQA | [LRS-VQA](https://huggingface.co/datasets/ll-13/LRS-VQA) | `f7c0f5f5a28666dddaad5ca2a09b1cec39984d79` | JSONL, 13 7z parts |
| LRS-GRO | [LRS-GRO](https://huggingface.co/datasets/HappyBug/LRS-GRO) | `869acdcdd13eb9b6687871c96101fe431d202dec` | Test JSONL, 14 tar parts |
| XLRS-Bench-Lite | [XLRS-Bench-lite](https://huggingface.co/datasets/initiacms/XLRS-Bench-lite) | `e540ee2aa745ce9a83784ae76541ddb7f79f03ac` | 74 native Arrow shards |

LRS-VQA requires 7-Zip (`7zz`, `7z`, or `7za`); on Debian/Ubuntu, install it with `sudo apt install p7zip-full`. XLRS uses PyArrow from the pinned Python dependencies. Data and model preparation do not require a GPU. Allocate disk space for both downloaded archives and extracted images. Run one preparation command per target directory at a time. Models and datasets are obtained under their respective terms.

### Manual preparation

Place the original annotations and image resources in the following layout:

```text
data/
├── MME-RealWorld-RS/
│   ├── MME_RealWorld.json
│   └── remote_sensing/...
├── LRS-VQA/
│   ├── LRS_VQA_merged.jsonl
│   └── image/...
├── LRS-GRO/
│   ├── test.jsonl
│   └── images/...
└── XLRS-Bench-Lite/
    └── train/
        ├── data-00000-of-00074.arrow
        ├── ...
        └── data-00073-of-00074.arrow
```

| Configuration | Questions | Evaluation population |
| :--- | ---: | :--- |
| [mme_realworld_rs.yaml](../configs/mme_realworld_rs.yaml) | 3,738 | Color 1,255; Count 1,226; Position 1,257 |
| [lrs_vqa.yaml](../configs/lrs_vqa.yaml) | 7,333 | FAIR 2,272; GLH-Bridge 1,062; STAR 3,999 |
| [lrs_gro.yaml](../configs/lrs_gro.yaml) | 9,734 | Global 2,328; Region 2,296; Object 5,110 |
| [xlrs_bench_lite.yaml](../configs/xlrs_bench_lite.yaml) | 3,080 | 13 native tasks; eight reporting groups |

MME uses the original `Image` paths and five labeled answer choices. LRS-VQA resolves `image` by basename under `image/`; LRS-GRO resolves `image_name` relative to `images/`. Preserve original image resolution and annotation fields. XLRS uses the embedded image bytes and original task metadata in the Arrow shards, with `category::index` as the question identity. The 60 temporal questions contain images from 2006 and 2012 in chronological order. The loader also accepts JSON/JSONL XLRS exports that preserve the original question identity, task, options, answer and source-image metadata.

Use `--data-dir PATH` during preparation for a different data parent directory, and `--data-root` and `--annotations` during evaluation to specify the corresponding dataset paths.

### WordNet for LRS-GRO

Install WordNet 3.0 for the English short-answer evaluator:

```bash
python -m nltk.downloader wordnet
python -c "from nltk.corpus import wordnet; print(wordnet.get_version())"
```

The expected version is `3.0`, with NLTK 3.9.1. The WordNet archive (`corpora/wordnet.zip`) has SHA-256 `cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59`.

## Inference and evaluation

Each benchmark has a dedicated entry point with its corresponding default configuration:

```bash
python scripts/eval_mme_realworld_rs.py
python scripts/eval_lrs_vqa.py
python scripts/eval_lrs_gro.py
python scripts/eval_xlrs_bench_lite.py
```

The default command performs inference and evaluation. To separate the two stages, use `--mode infer` and `--mode score`, for example:

```bash
python scripts/eval_lrs_gro.py --mode infer
python scripts/eval_lrs_gro.py --mode score \
    --predictions outputs/lrs_gro/predictions.jsonl \
    --output-dir outputs/lrs_gro_score
```

Saved-prediction scoring requires the corresponding local dataset and evaluation resources, but no model weights or CUDA. Use a new output directory for each invocation. Prediction records must cover the evaluation population with unique question IDs and original decoded responses.

The entry points support `--config`, `--data-root`, `--annotations`, and `--output-dir`. Paths are resolved relative to the working directory. The configurations specify the fixed scientific settings; checkpoint and dataset paths, scoring device, and encoder image batch size can be set locally.

All four benchmarks use the method described in the [implementation guide](implementation.md). Region scoring and selection precede answer generation; the scoring encoders are released before Qwen loading. The answer model uses greedy generation, BF16, SDPA, KV caching, and a maximum of 64 new tokens. Offline region scoring and selection are excluded from the reported answering-stage latency.

## Evaluation definitions

The aggregate accuracy is the number of correct predictions divided by the number of questions. Invalid answers and execution failures count as incorrect. Macro averages are reported separately.

### MME-RealWorld-RS

The [MME evaluator](../focusearth/evaluation/mme_metrics.py) extracts an answer-tag span, then a JSON answer using `response`, `answer`, `final_answer`, or `prediction` in that order. For plain-text responses in the Evidence/Final answer format or standalone labeled responses, it reads a unique `Final answer:` on the last nonempty line; otherwise it uses the first nonempty line. The selected answer must be a valid option A–E with supported surrounding punctuation. Report Color, Count, Position, and pooled accuracy.

### LRS-VQA

The [LRS-VQA evaluator](../focusearth/evaluation/lrs_vqa.py) lowercases answers, standardizes whitespace, removes explanatory suffixes and ASCII punctuation, and normalizes yes/no expressions and zero–ten number words. Literal `1` and `0` are mapped to yes/no before number-word mapping. A prediction is correct if it satisfies normalized equality, integer equality, bidirectional substring matching (both strings at least three characters), or token-multiset F1 ≥ 0.8. Answers are extracted using the answer-tag, JSON, and first-nonempty-line order. Report all eight categories, subset overall and macro-category accuracy, and pooled accuracy.

### LRS-GRO

The [LRS-GRO evaluator](../focusearth/evaluation/lrs_gro.py) uses the same short-answer extraction order. Predictions and references are lowercased and stripped. A prediction is correct if the nonempty strings match exactly or if any WordNet synset pair after noun lemmatization has path similarity ≥ 0.8. Lemmatization and synset lookup operate on whole strings; synset lookup is unrestricted by part of speech. Report Global, Region, Object, and pooled answer accuracy, separately from localization metrics.

### XLRS-Bench-Lite

The [XLRS evaluator](../focusearth/evaluation/xlrs_bench_lite.py) accepts valid option letters or normalized option text. Single-answer predictions must resolve to exactly one option; multiple-answer predictions must match the reference option set exactly. Report the 13 native tasks, eight reporting groups, pooled accuracy, and native-task macro accuracy.

There are 2,980 single-answer questions (2,860 four-option, 60 two-option, and 60 bitemporal questions) and 100 multiple-answer Overall Land Use Classification questions. The reported result uses task-format prompts selected using evaluation-set outcomes. Inference routes prompts by task and option count.

The evaluation includes 1,657 explicit-ROI questions and 1,423 question-guided retrieval questions. Explicit ROI inputs bypass encoder-based retrieval and use the expanded source-frame box for canvas construction and token protection. One-pixel dimension mismatches use full-frame coordinate normalization; larger mismatches use retrieval. The ROI coordinates are interpreted in the operational source frame. The trace field `expansion_contains_mapped` records whether the expanded ROI contains the mapped box. The 60 temporal questions use two chronological images with separate visual compression plans and one joint answer generation. See [benchmark-specific visual inputs](implementation.md#benchmark-specific-visual-inputs) for the visual representation rules.

## Outputs

Each benchmark writes to its configured subdirectory under `outputs/`:

| File | Contents | Mode |
| :--- | :--- | :--- |
| `predictions.jsonl` | Question IDs, decoded responses, and execution status | Inference |
| `traces.jsonl` | Query roles, selected regions, visual routes, geometry, token budgets, and generation records | Inference |
| `results.json` | Overall and benchmark-specific accuracy | Scoring |
| `run_manifest.json` | Effective settings, resource and source identities, and execution status | Both |

Default execution produces all four files. Separate inference and scoring modes produce the corresponding subsets. Runs with execution failures retain their records and report `PARTIAL` or `FAILED` in the manifest. Each invocation uses a new output directory.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover query construction, region geometry, token compression, benchmark loading, prompts, answer scoring, resource preparation, and single-image and multi-image model interfaces.
