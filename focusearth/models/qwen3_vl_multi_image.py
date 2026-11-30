"""Ordered two-image Qwen3-VL integration; no cross-image feature grouping.

Each image uses the shared aggregation and sparse-coordinate implementation.
"""
from __future__ import annotations
import types
import hashlib
import json
from contextlib import AbstractContextManager
from typing import Any
from ..io_utils import canonical_json_sha256
from .qwen3_vl_integration import build_sparse_visual_position_triplets,compress_final_and_deepstack
EXTENSION_ID='focusearth_ordered_two_image_v1'
def check_transformers_version():
 import transformers
 if transformers.__version__!='4.57.6':raise RuntimeError('requires transformers==4.57.6')

def _grid_counts(grid_thw, plans: tuple[dict, dict]) -> list[int]:
    import torch
    if not isinstance(grid_thw, torch.Tensor) or tuple(grid_thw.shape) != (2, 3):
        raise ValueError('exactly two image grids are required')
    counts = []
    for ordinal, (grid, plan) in enumerate(zip(grid_thw.tolist(), plans), 1):
        t, height, width = map(int, grid)
        if t != 1 or height <= 0 or width <= 0 or height % 2 or width % 2:
            raise ValueError(f'unsupported grid for image {ordinal}: {grid}')
        merged = [height // 2, width // 2]
        expected = merged[0] * merged[1]
        if not plan.get('valid') or plan.get('grid') != merged or plan.get('original_tokens') != expected:
            raise ValueError(f'per-image frozen mapping/grid mismatch at image {ordinal}')
        if not 0 < plan.get('retained_tokens', 0) <= expected:
            raise ValueError(f'invalid retained count at image {ordinal}')
        if canonical_json_sha256({k: v for k, v in plan.items() if k != 'mapping_sha256'}) != plan.get('mapping_sha256'):
            raise ValueError(f'frozen mapping digest mismatch at image {ordinal}')
        members = [member for group in plan['output_groups'] for member in group['members']]
        if sorted(members) != list(range(expected)):
            raise ValueError(f'mapping is not an exact image-local partition at image {ordinal}')
        if len(plan['output_groups']) != plan['retained_tokens']:
            raise ValueError(f'mapping group count mismatch at image {ordinal}')
        counts.append(expected)
    return counts

def _image_runs(ids: list[int], image_id: int, start_id: int, end_id: int, counts: list[int]) -> list[tuple[int, int]]:
    if len({image_id, start_id, end_id}) != 3:
        raise ValueError('image and vision marker IDs must differ')
    if ids.count(start_id) != 2 or ids.count(end_id) != 2:
        raise ValueError('exactly two image marker pairs are required')
    runs = []
    index = 0
    while index < len(ids):
        if ids[index] != image_id:
            index += 1
            continue
        begin = index
        while index < len(ids) and ids[index] == image_id:
            index += 1
        end = index
        runs.append((begin, end))
    if len(runs) != 2:
        raise ValueError('expected two distinct contiguous image-token runs')
    for ordinal, ((begin, end), expected) in enumerate(zip(runs, counts), 1):
        if end - begin != expected or begin == 0 or end == len(ids):
            raise ValueError(f'image-token count mismatch at image {ordinal}')
        if ids[begin - 1] != start_id or ids[end] != end_id:
            raise ValueError(f'image markers do not bound run {ordinal}')
    if not runs[0][1] < runs[1][0]:
        raise ValueError('image runs are not ordered and disjoint')
    return runs

def _validate_bindings(bindings: tuple[dict, dict], request: dict) -> None:
    if request.get('method') != 'EMEF_V1' or any((x.get('source_route') != 'EMEF_V1' for x in bindings)):
        raise ValueError('current temporal adapter requires two authentic EMEF_V1 sources')
    if request.get('route_type') != 'FOCUSEARTH_XLRS_TEMPORAL_TWO_IMAGE_V1' or request.get('content_types') != ['image', 'image', 'text']:
        raise ValueError('request is not the frozen ordered temporal interface')
    if request.get('prompt_profile') != 'FOCUSEARTH_XLRS_TEMPORAL_ANSWER_V1':
        raise ValueError('temporal prompt profile mismatch')
    if len(bindings) != 2 or [x.get('ordinal') for x in bindings] != [1, 2]:
        raise ValueError('T1/T2 plan ordinal mismatch')
    if [x.get('source_image_sha256') for x in bindings] != request.get('source_image_sha256s'):
        raise ValueError('T1/T2 source image identity mismatch')
    if [x.get('carrier_id') for x in bindings] != request.get('carrier_ids'):
        raise ValueError('T1/T2 carrier identity mismatch')
    if len({x['source_image_sha256'] for x in bindings}) != 2 or len({x['carrier_id'] for x in bindings}) != 2:
        raise ValueError('duplicate temporal source or carrier')
    if [x.get('year') for x in bindings] != [2006, 2012]:
        raise ValueError('T1/T2 year order mismatch')

def rewrite_processor_batch_two_images(batch: dict[str, Any], bindings: tuple[dict, dict], request: dict, *, image_token_id: int, vision_start_token_id: int, vision_end_token_id: int, video_token_id: int | None=None) -> tuple[dict[str, Any], dict]:
    """Shorten each image placeholder run; retain original pixels and two grids."""
    import torch
    check_transformers_version()
    _validate_bindings(bindings, request)
    plans = tuple((x['plan'] for x in bindings))
    counts = _grid_counts(batch.get('image_grid_thw'), plans)
    ids = batch.get('input_ids')
    mask = batch.get('attention_mask')
    if not isinstance(ids, torch.Tensor) or tuple(ids.shape[:1]) != (1,) or ids.ndim != 2:
        raise ValueError('only batch-one input_ids are supported')
    if not isinstance(mask, torch.Tensor) or mask.shape != ids.shape or (not bool(torch.all(mask == 1))):
        raise ValueError('batch-one unpadded all-active attention mask required')
    if video_token_id is not None and bool(torch.any(ids == video_token_id)):
        raise ValueError('video tokens are unsupported')
    if batch.get('video_grid_thw') is not None or batch.get('pixel_values_videos') is not None:
        raise ValueError('video inputs are unsupported')
    if batch.get('position_ids') is not None:
        raise ValueError('precomputed position IDs are unsupported')
    pixels = batch.get('pixel_values')
    if not isinstance(pixels, torch.Tensor) or pixels.ndim != 2 or pixels.shape[0] != sum((int(torch.prod(g)) for g in batch['image_grid_thw'])):
        raise ValueError('pixel values do not match the two image grids')
    for key, value in batch.items():
        if key not in {'input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw'} and value is not None:
            raise ValueError(f'unsupported processor field {key}')
    before = ids[0].tolist()
    runs = _image_runs(before, image_token_id, vision_start_token_id, vision_end_token_id, counts)
    remove = set()
    for (begin, end), plan in zip(runs, plans):
        remove.update(range(begin + plan['retained_tokens'], end))
    keep = [i for i in range(ids.shape[1]) if i not in remove]
    selector = torch.tensor(keep, device=ids.device, dtype=torch.long)
    result = dict(batch)
    result['input_ids'] = ids.index_select(1, selector)
    result['attention_mask'] = mask.index_select(1, selector)
    after = result['input_ids'][0].tolist()
    new_runs = _image_runs(after, image_token_id, vision_start_token_id, vision_end_token_id, [p['retained_tokens'] for p in plans])
    if [v for v in before if v != image_token_id] != [v for v in after if v != image_token_id]:
        raise RuntimeError('a nonvisual token changed')
    audit = {'extension_id': EXTENSION_ID, 'source_image_sha256s': request['source_image_sha256s'], 'carrier_ids': request['carrier_ids'], 'processor_grid_thw': batch['image_grid_thw'].tolist(), 'original_image_runs': runs, 'rewritten_image_runs': new_runs, 'per_image_original_tokens': counts, 'per_image_retained_tokens': [p['retained_tokens'] for p in plans], 'combined_original_tokens': sum(counts), 'combined_retained_tokens': sum((p['retained_tokens'] for p in plans)), 'per_image_mapping_sha256': [p['mapping_sha256'] for p in plans], 'original_input_length': int(ids.shape[1]), 'rewritten_input_length': int(result['input_ids'].shape[1]), 'nonvisual_token_sha256': hashlib.sha256(json.dumps([v for v in after if v != image_token_id]).encode()).hexdigest(), 'attention_mask_all_active': True}
    return (result, audit)

def build_two_image_rope_index(input_ids, attention_mask, image_grid_thw, plans: tuple[dict, dict], *, image_token_id: int, vision_start_token_id: int, vision_end_token_id: int, video_token_id: int | None=None):
    """Qwen3-VL sequential MRoPE positions with image-local sparse cells."""
    import torch
    _grid_counts(image_grid_thw, plans)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or attention_mask.shape != input_ids.shape or (not bool(torch.all(attention_mask == 1))):
        raise ValueError('batch-one unpadded mask required for sparse two-image RoPE')
    ids = input_ids[0].tolist()
    if video_token_id is not None and video_token_id in ids:
        raise ValueError('video tokens are unsupported in two-image RoPE')
    runs = _image_runs(ids, image_token_id, vision_start_token_id, vision_end_token_id, [plan['retained_tokens'] for plan in plans])
    triplets: list[list[int]] = []
    cursor = 0
    next_position = 0
    for (begin, end), plan in zip(runs, plans):
        text_count = begin - cursor
        triplets.extend([[next_position + i] * 3 for i in range(text_count)])
        next_position += text_count
        image_positions = build_sparse_visual_position_triplets(plan, next_position)
        if len(image_positions) != plan['retained_tokens']:
            raise RuntimeError('image-local sparse position count mismatch')
        triplets.extend(image_positions)
        next_position = max((max(values) for values in image_positions)) + 1
        cursor = end
    trailing = len(ids) - cursor
    triplets.extend([[next_position + i] * 3 for i in range(trailing)])
    if len(triplets) != len(ids):
        raise RuntimeError('sparse multimodal position length mismatch')
    positions = torch.tensor(triplets, device=input_ids.device, dtype=input_ids.dtype).T.unsqueeze(1)
    delta = torch.tensor([[max((max(values) for values in triplets)) + 1 - len(ids)]], device=input_ids.device, dtype=input_ids.dtype)
    return (positions, delta)

class TwoImageFocusEarthModelPatch(AbstractContextManager):
    """Versioned batch-one two-image interception; original one-image class is untouched."""

    def __init__(self, model, bindings: tuple[dict, dict], request: dict, acknowledgement: str = ""):
        check_transformers_version()
        pass  # public integration uses explicit validated bindings
        _validate_bindings(bindings, request)
        self.core = model.model
        if self.core.config.vision_config.spatial_merge_size != 2:
            raise RuntimeError('frozen spatial merger size mismatch')
        self.plans = tuple((x['plan'] for x in bindings))
        self.original_get_image_features = self.core.get_image_features
        self.original_get_rope_index = self.core.get_rope_index
        self.original_rope_deltas = self.core.rope_deltas
        self.runtime_evidence: dict[str, Any] = {'extension_id': EXTENSION_ID}

    def __enter__(self):
        plans = self.plans

        def get_image_features(core, pixel_values, image_grid_thw=None):
            import torch
            counts = _grid_counts(image_grid_thw, plans)
            if pixel_values is None or pixel_values.ndim != 2 or pixel_values.shape[0] != sum((int(torch.prod(g)) for g in image_grid_thw)):
                raise ValueError('two-image pixel tensor/grid mismatch')
            full, deep = core.visual(pixel_values.type(core.visual.dtype), grid_thw=image_grid_thw)
            if full.ndim != 2 or full.shape[0] != sum(counts) or any((layer.shape != full.shape for layer in deep)):
                raise RuntimeError('post-merger image streams do not match grid-derived counts')
            final_parts = torch.split(full, counts, dim=0)
            deep_parts = [torch.split(layer, counts, dim=0) for layer in deep]
            compressed_final = []
            compressed_deep = [[] for _ in deep]
            for i, (part, plan) in enumerate(zip(final_parts, plans)):
                local_deep = [layer[i] for layer in deep_parts]
                reduced, reduced_deep = compress_final_and_deepstack(part, local_deep, plan)
                compressed_final.append(reduced)
                for j, value in enumerate(reduced_deep):
                    compressed_deep[j].append(value)
            deep_joined = [torch.cat(parts, dim=0) for parts in compressed_deep]
            self.runtime_evidence['per_image_original_tokens'] = counts
            self.runtime_evidence['per_image_DeepStack_retained_tokens'] = [[int(layer[i].shape[0]) for layer in compressed_deep] for i in range(2)]
            self.runtime_evidence['DeepStack_stream_count'] = len(deep)
            self.runtime_evidence['per_image_retained_tokens'] = [int(x.shape[0]) for x in compressed_final]
            self.runtime_evidence['combined_retained_tokens'] = sum(self.runtime_evidence['per_image_retained_tokens'])
            return (compressed_final, deep_joined)

        def get_rope_index(core, input_ids=None, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
            import torch
            if video_grid_thw is not None or input_ids is None or image_grid_thw is None:
                raise ValueError('two-image hook requires image-only prefill input')
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            positions, delta = build_two_image_rope_index(input_ids, attention_mask, image_grid_thw, plans, image_token_id=core.config.image_token_id, vision_start_token_id=core.config.vision_start_token_id, vision_end_token_id=core.config.vision_end_token_id, video_token_id=core.config.video_token_id)
            self.runtime_evidence['prefill_rope_delta'] = int(delta[0, 0])
            return (positions, delta)
        self.core.get_image_features = types.MethodType(get_image_features, self.core)
        self.core.get_rope_index = types.MethodType(get_rope_index, self.core)
        self.core.rope_deltas = None
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.core.get_image_features = self.original_get_image_features
        self.core.get_rope_index = self.original_get_rope_index
        self.core.rope_deltas = self.original_rope_deltas
        return False

