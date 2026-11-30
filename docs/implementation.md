# Implementation

FocusEarth couples question-guided region selection with spatially aligned visual feature retention. The region-scoring encoders and the answer model are frozen. [`pipeline.py`](../focusearth/pipeline.py) connects the three stages described below.

## 1. Query-Adaptive Region Prioritization

### Query construction

[`query_processing.py`](../focusearth/query_processing.py) constructs Context and Entity descriptions for region scoring. Context descriptions retain the relations, spatial constraints, and instance selectors in the question. Entity descriptions identify the relevant object mentions. The original question is used for answer generation.

The query-processing rules are adapted to each benchmark:

- **MME-RealWorld-RS:** rule-based Context reformulation and nominal-phrase Entity extraction with spaCy `en_core_web_sm`. Explicit target nouns are recovered by rule, and Entity occurrence order and repeated mentions are preserved.
- **LRS-VQA:** normalized question text and target/supporting Entity descriptions from the [question-role parser](../focusearth/evaluation/lrs_vqa.py). Repeated canonical descriptions are deduplicated.
- **LRS-GRO:** rule-based Context reformulation and target-aware Entity extraction with an admissible-head filter.
- **XLRS-Bench-Lite:** the original question provides Context, with counting-operator removal for matching single-image counting questions. Entity descriptions use the target-aware extractor.

If Context reformulation fails, the original question is used. When no valid Entity description is available, selection follows the Context ranking. The [`_query_processing/`](../focusearth/_query_processing/) package contains the linguistic rules.

### Candidate regions and multi-view scoring

[`candidate_regions.py`](../focusearth/region_prioritization/candidate_regions.py) divides the source image into a row-major 6 × 6 grid. Each region is expanded by 5% of its cell width and height on each side, rounded to integer coordinates, and clipped to the source boundary. The five views comprise the full region and four corner crops, each corner crop having two-thirds of the region width and height, rounded upward. All views are cropped from the source before encoder preprocessing.

[`image_text_encoders.py`](../focusearth/models/image_text_encoders.py) loads four ViT-B/32 encoders: CLIP, GeoRSCLIP (RS5M), RemoteCLIP, and SkyCLIP-50. Each uses its native image transform and tokenizer. Image and text embeddings are L2-normalized with a norm floor of `1e-12`. [`encoder_scoring.py`](../focusearth/region_prioritization/encoder_scoring.py) computes FP32 cosine similarities; the combined score tensor has axes `[description, encoder, view, candidate]`.

### Entropy-matched fusion

[`entropy_matching.py`](../focusearth/region_prioritization/entropy_matching.py) takes the maximum similarity over the five views for each candidate and encoder. Candidate scores are standardized using the population standard deviation with a floor of `1e-6`. For each description, the entropy target is the median of the four unit-temperature softmax entropies. Temperature matching uses 40 bisection steps over `[0.25, 4.0]`, selecting the endpoint with the smaller entropy error (the lower temperature breaks ties). Standardization uses FP32; softmax and entropy use FP64. The four entropy-matched distributions are averaged with equal weights.

## 2. Multi-Query Region Selection

[`region_selection.py`](../focusearth/region_selection.py) takes the top-ranked candidate of the Context description, followed by the top-ranked candidate of each Entity description in query order. Duplicate candidate IDs occupy one slot. Up to six distinct proposals are retained, and remaining slots are filled in descending Context-score order. Score ties follow ascending candidate ID; selected boxes are ordered by source-grid position.

## 3. Spatially Aligned Visual Representation

### Spatially Aligned Image Construction

[`canvas_geometry.py`](../focusearth/visual_representation/canvas_geometry.py) determines the reference canvas using source aspect ratio, reference token capacity, and selected-region geometry. The factor-aligned search considers region scale and aspect-ratio constraints. When the region-scale targets are feasible, it selects the smallest visual-token capacity among qualifying candidates; otherwise it selects the maximum common processor scale among aspect-consistent candidates. The reference dimensions are scaled by `0.875` and rounded to multiples of 28. Source boxes are mapped through the reference and final canvas dimensions using sequential integer rounding.

[`spatially_aligned_image.py`](../focusearth/visual_representation/spatially_aligned_image.py) bilinearly resizes the full source image and renders a two-tone outer outline around each selected region. The inner and outer outline distances are 4 and 8 pixels, respectively. White takes precedence over black, and both masks exclude the union of selected-region interiors. The source-relative spatial layout and selected-region pixels are preserved on the resized canvas.

### Region-Protected Token Compression

[`feature_mapping.py`](../focusearth/visual_representation/feature_mapping.py) maps the selected boxes, including their 8-pixel envelopes, to the actual Qwen post-merger feature grid. Half-open rectangles and floor/ceiling cell bounds protect every intersecting cell. The union of protected indices eliminates duplicate protection across overlapping regions.

[`token_budget.py`](../focusearth/visual_representation/token_budget.py) determines the output budget from the grid capacity and protection reserve. Let `L` be the post-merger grid size, `P` the maximum protected-cell count among standard grid regions with fully represented outer envelopes, `E = 6P` the protection reserve, `R` the actual number of protected cells, and `C` the number of unprotected connected components.

```text
E = 6 * P
B = min(L, E + max(C, ceil(0.605 * (L - E))))
Context groups = B - R
```

The budget requires `R <= E <= L` and sufficient capacity for at least one group per unprotected component. Unused protection reserve is assigned to context groups.

[`region_protected_compression.py`](../focusearth/visual_representation/region_protected_compression.py) partitions the unprotected cells into four-neighbor connected components. Group counts are allocated proportionally to component size with deterministic integer rounding, at least one group per component, and a maximum of one group per cell. Morton-order quantile seeds initialize multi-source breadth-first grouping. Protected cells form singleton groups. Each context group is represented by its mean feature and the member nearest its coordinate centroid, with row-major tie-breaking. All output groups follow representative row-major order.

### Answer-model integration

[`qwen3_vl.py`](../focusearth/models/qwen3_vl.py) applies factor-28 RGB preprocessing and passes the canvas and task-specific answering prompt to the Qwen3-VL processor and chat template. [`qwen3_vl_integration.py`](../focusearth/models/qwen3_vl_integration.py) aggregates visual features in FP32 and casts them back to the stream dtype. Protected singleton features remain unchanged. The final and DeepStack streams share group memberships and representative coordinates. Image placeholders are shortened to match the retained sequence; sparse multimodal rotary positions retain the original representative grid coordinates. The single-image adapter operates at batch size one. Qwen3-VL-8B-Instruct generates answers greedily using BF16, SDPA, caching, and a 64-token output limit.

## Benchmark-specific visual inputs

The standard single-image path uses question-guided region selection. [`xlrs_bench_lite.py`](../focusearth/evaluation/xlrs_bench_lite.py) additionally parses explicit ROI metadata and maps valid coordinates into the source frame. A one-pixel dimension mismatch is normalized across the full frame; larger mismatches use question-guided selection. The expanded ROI replaces the retrieved regions for canvas construction and protection, bypassing the four scoring encoders. Both paths use the common geometry and token-budget algorithms.

Temporal XLRS questions use two images in chronological order (2006, then 2012). Each image has its own region selection, canvas, protection mask, and compression plan. [`qwen3_vl_multi_image.py`](../focusearth/models/qwen3_vl_multi_image.py) applies the shared compression algorithm independently to both images and preserves their ordered multimodal positions for one joint answer generation.

Each benchmark has its own [evaluation entry point](../scripts/) and task-specific answering and scoring rules. See the [reproduction guide](reproduction.md) for data preparation, commands, evaluation definitions, and output formats.
