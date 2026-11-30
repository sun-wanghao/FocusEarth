"""Shared FocusEarth inference for single-image and ordered temporal inputs."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .evaluation.prompt import build_mme_prompt
from .query_processing import construct_roles
from .evaluation.benchmarks import build_prompt, prompt_identity
from .evaluation.xlrs_bench_lite import route
from .models.qwen3_vl import (
    build_processor_batch,
    generate_answer,
    GENERATION,
    _prepare_image,
)
from .region_prioritization.entropy_matching import entropy_matched_fusion
from .region_prioritization.candidate_regions import candidate_boxes
from .region_selection import select_regions
from .visual_representation.token_budget import compute_budget
from .visual_representation.canvas_geometry import spatially_aligned_canvas_geometry
from .visual_representation.spatially_aligned_image import (
    construct_spatially_aligned_image,
)
from .visual_representation.feature_mapping import protected_cell_indices
from .visual_representation.region_protected_compression import (
    unprotected_components,
    build_mapping_plan,
)


def prioritize_sample(sample, scorer, *, role_result=None, source_image=None) -> dict[str, Any]:
    """Score query roles, select six regions, and compute canvas geometry."""
    from PIL import Image
    from .query_processing import construct_mme_roles

    if role_result is None:
        role_result = construct_mme_roles(
            sample.question_id, sample.category, sample.question
        )
    roles = role_result["roles"]
    if source_image is None:
        with Image.open(sample.image_path) as opened:
            image = opened.convert("RGB")
    else:
        image = source_image.copy()
    try:
        source_size = image.size
        raw_scores = scorer.score(image, [role["text"] for role in roles])
        if raw_scores.shape != (len(roles), 4, 5, 36):
            raise RuntimeError(
                f"unexpected fresh score tensor shape: {raw_scores.shape}"
            )
        fused = entropy_matched_fusion(raw_scores)
        selection = select_regions(
            fused["fused"][0], [row for row in fused["fused"][1:]]
        )
        boxes = candidate_boxes(*source_size)
        regions = [
            {
                "id": f"R{index + 1}",
                "row": index // 6,
                "col": index % 6,
                "bbox": boxes[index],
                "patch_index": index,
            }
            for index in selection["selected_ids"]
        ]
        geometry = spatially_aligned_canvas_geometry(source_size, regions)
    finally:
        image.close()
    return {
        "roles": roles,
        "context_trace": role_result["context_trace"],
        "selection": selection,
        "regions": regions,
        "geometry": geometry,
        "source_size": list(source_size),
        "role_rankings": [
            np.argsort(-field, kind="stable").tolist() for field in fused["fused"]
        ],
        "role_temperature": fused["temperatures"].tolist(),
        "target_entropy": fused["target_entropy"].tolist(),
    }


def visual_placements(prepared, *, strict=False):
    """Map selected regions to the canvas.

    Strict mode uses row-major region order and validates canvas bounds.
    Otherwise, placements follow the supplied region order.
    """
    geometry, regions = prepared["geometry"], prepared["regions"]
    if strict:
        regions = sorted(regions, key=lambda r: (r["row"], r["col"], r["id"]))
    placements = [
        dict(support_id=region["id"], source_box=region["bbox"],
             canvas_box=box, row=region["row"], col=region["col"])
        for region, box in zip(regions, geometry["spatially_aligned_region_boxes"])
    ]
    if strict:
        width, height = geometry["spatially_aligned_canvas"]
        for placement in placements:
            x1, y1, x2, y2 = placement["canvas_box"]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("collapsed or out-of-bounds canvas region")
    return placements


def visual_plan(prepared, placements, grid, *, strict=False):
    """Shared protected cells, budget, and compression mapping."""
    geometry = prepared["geometry"]
    canvas_size = tuple(geometry["spatially_aligned_canvas"])
    if strict and list(grid) != geometry["canvas_processor_geometry"]["image_grid_thw"]:
        raise ValueError("processor geometry changed")
    protected, protection_audit = protected_cell_indices(placements, canvas_size, grid)
    rows, cols = grid[1] // 2, grid[2] // 2
    components = len(unprotected_components(rows, cols, set(protected)))
    budget = compute_budget(
        source_size=tuple(prepared["source_size"]),
        base_canvas_size=geometry["reference_canvas"],
        canvas_size=canvas_size,
        image_grid_thw=grid,
        protected_indices=protected,
        outside_component_count=components,
    )
    if not budget["valid"]:
        if strict:
            raise ValueError("infeasible selected-route protection budget")
        raise RuntimeError(f"protected-token budget is infeasible: {budget.get('failure')}")
    if strict and len(protected) > budget["retained_token_budget"]:
        raise ValueError("infeasible selected-route protection budget")
    plan = build_mapping_plan(rows, cols, protected, budget["retained_token_budget"])
    if strict and (not plan["valid"] or plan["retained_tokens"] != budget["retained_token_budget"]):
        raise ValueError("mapping budget mismatch")
    if not plan["valid"]:
        raise RuntimeError(f"feature mapping is infeasible: {plan.get('failure')}")
    return protected, protection_audit, budget, plan


def answer_prioritized_sample(
    sample, prepared: dict[str, Any], model, processor
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct the protected visual input and generate one MME answer."""
    from PIL import Image

    geometry, regions = prepared["geometry"], prepared["regions"]
    canvas_size = tuple(geometry["spatially_aligned_canvas"])
    placements = visual_placements(prepared)
    with Image.open(sample.image_path) as opened:
        image = opened.convert("RGB")
    try:
        canvas, construction = construct_spatially_aligned_image(
            image, canvas_size, placements
        )
    finally:
        image.close()
    try:
        prompt = build_mme_prompt(sample.question, sample.answer_choices)
        batch, grid = build_processor_batch(processor, canvas, prompt)
    finally:
        canvas.close()
    protected, protection_audit, budget, plan = visual_plan(prepared, placements, grid)
    raw_response, generation_trace = generate_answer(model, processor, batch, plan)
    prediction = {
        "question_id": sample.question_id,
        "category": sample.category,
        "question": sample.question,
        "ground_truth": sample.ground_truth,
        "raw_response": raw_response,
        "status": "OK",
    }
    trace = {
        "question_id": sample.question_id,
        "query_roles": prepared["roles"],
        "context_trace": prepared["context_trace"],
        "role_temperature": prepared["role_temperature"],
        "target_entropy": prepared["target_entropy"],
        "role_rankings": prepared["role_rankings"],
        "selection": prepared["selection"],
        "regions": regions,
        "canvas_geometry": geometry,
        "construction": construction,
        "processor_grid_thw": grid,
        "protected_token_count": len(protected),
        "feature_protection": protection_audit,
        "token_budget": budget,
        "mapping_sha256": plan["mapping_sha256"],
        "retained_tokens": plan["retained_tokens"],
        "generation": generation_trace,
    }
    return prediction, trace


def raster_sha256(image):
    """Compute an RGB raster hash in bounded-memory stripes."""
    digest = hashlib.sha256()
    for top in range(0, image.height, 64):
        with image.crop((0, top, image.width, min(image.height, top + 64))) as stripe:
            digest.update(stripe.tobytes())
    return digest.hexdigest()


def load_source(source):
    """Decode an RGB image from a file or an Arrow image record."""
    from PIL import Image

    if 'path' in source:
        with Image.open(source['path']) as opened:
            image = opened.convert('RGB')
    else:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        with pa.memory_map(source['shard_path'], 'r') as handle:
            table = ipc.open_stream(handle).read_all()
            encoded = table.column('image')[source['row']][source['image_ordinal']]['bytes'].as_buffer()
            with pa.BufferReader(encoded) as buffer, Image.open(buffer) as opened:
                image = opened.convert('RGB')
    if 'width' in source and image.size != (source['width'], source['height']):
        image.close()
        raise ValueError('canonical source dimensions changed')
    return image


def prepare_sample(sample, benchmark, scorer):
    """Select question-guided regions or use an explicit ROI for each image."""
    sources = []
    for ordinal, source in enumerate(sample.sources, 1):
        with load_source(source) as image:
            sources.append({
                'ordinal': ordinal,
                'sha256': raster_sha256(image),
                'width_height': list(image.size),
            })
    decisions = (
        route(sample.question, sources)
        if benchmark == 'XLRS-Bench-Lite'
        else [dict(route='EMEF_V1', reason='QUESTION_GUIDED') for _ in sources]
    )
    roles = None
    prepared = []
    for source, identity, decision in zip(sample.sources, sources, decisions):
        if decision['route'] == 'DIRECT_QUESTION_ROI':
            regions = [dict(id='QROI', row=0, col=0, bbox=decision['expanded_box'])]
            geometry = spatially_aligned_canvas_geometry(identity['width_height'], regions)
            item = dict(
                regions=regions,
                geometry=geometry,
                source_size=identity['width_height'],
                roles=[],
                context_trace={'route': 'EXPLICIT_ROI_NO_RETRIEVAL'},
                selection=None,
            )
        else:
            if roles is None:
                roles = construct_roles(sample, benchmark)
            with load_source(source) as image:
                item = prioritize_sample(sample, scorer, role_result=roles, source_image=image)
        item.update(source_identity=identity, source_route=decision['route'], route=decision)
        prepared.append(item)
    return prepared


def placements_and_plan(prepared, grid):
    placements = visual_placements(prepared, strict=True)
    _, audit, budget, plan = visual_plan(prepared, placements, grid, strict=True)
    return placements, plan, dict(
        feature_protection=audit,
        token_budget=budget,
        mapping_sha256=plan["mapping_sha256"],
        retained_tokens=plan["retained_tokens"],
    )


def build_processor_batch_multi(processor, images, prompt):
    """Construct a Qwen processor batch with two ordered images."""
    if len(images) != 2:
        raise ValueError('exactly two ordered images required')
    prepared = [_prepare_image(image) for image in images]
    try:
        messages = [{
            'role': 'user',
            'content': [{'type': 'image', 'image': image} for image in prepared]
            + [{'type': 'text', 'text': prompt}],
        }]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = processor(
            text=[rendered], images=prepared, videos=None, padding=True, return_tensors='pt'
        )
    finally:
        for image in prepared:
            image.close()
    if tuple(batch['image_grid_thw'].shape) != (2, 3):
        raise ValueError('two processor grids required')
    return batch, batch['image_grid_thw'].tolist()


def temporal_bindings(sample, prepared, plans):
    """Bind ordered temporal images to their individual compression plans."""
    if [s.get('year') for s in sample.sources] != [2006, 2012]:
        raise ValueError('temporal input order must be 2006,2012')
    bindings = tuple(
        dict(
            ordinal=i,
            year=source['year'],
            source_route=p['source_route'],
            source_image_sha256=p['source_identity']['sha256'],
            carrier_id=str(i) + ':' + p['carrier_sha256'],
            plan=plan,
        )
        for i, (source, p, plan) in enumerate(zip(sample.sources, prepared, plans), 1)
    )
    request = dict(
        method='EMEF_V1',
        route_type='FOCUSEARTH_XLRS_TEMPORAL_TWO_IMAGE_V1',
        content_types=['image', 'image', 'text'],
        prompt_profile='FOCUSEARTH_XLRS_TEMPORAL_ANSWER_V1',
        source_image_sha256s=[b['source_image_sha256'] for b in bindings],
        carrier_ids=[b['carrier_id'] for b in bindings],
    )
    return bindings, request


def answer_sample(sample, benchmark, prepared, model, processor):
    """Construct compressed visual inputs and generate a benchmark answer."""
    canvases = []
    plans = []
    source_traces = []
    bound_prepared = []
    try:
        for source, p in zip(sample.sources, prepared):
            grid = p['geometry']['canvas_processor_geometry']['image_grid_thw']
            placements, plan, trace = placements_and_plan(p, grid)
            with load_source(source) as image:
                if raster_sha256(image) != p['source_identity']['sha256']:
                    raise ValueError('source raster changed after prioritization')
                canvas, construction = construct_spatially_aligned_image(
                    image, tuple(p['geometry']['spatially_aligned_canvas']), placements
                )
            p = {**p, 'carrier_sha256': raster_sha256(canvas)}
            bound_prepared.append(p)
            canvases.append(canvas)
            plans.append(plan)
            source_traces.append(dict(**p, **trace, construction=construction))
        prompt = build_prompt(sample, benchmark)
        if len(canvases) == 1:
            batch, grid = build_processor_batch(processor, canvases[0], prompt)
            if grid != prepared[0]['geometry']['canvas_processor_geometry']['image_grid_thw']:
                raise ValueError('runtime processor grid mismatch')
            raw, generation = generate_answer(model, processor, batch, plans[0])
        else:
            import torch
            from .models.qwen3_vl_multi_image import (
                rewrite_processor_batch_two_images,
                TwoImageFocusEarthModelPatch,
            )

            batch, grids = build_processor_batch_multi(processor, canvases, prompt)
            if grids != [p['geometry']['canvas_processor_geometry']['image_grid_thw'] for p in prepared]:
                raise ValueError('runtime temporal grid mismatch')
            bindings, request = temporal_bindings(sample, bound_prepared, plans)
            tokens = processor.tokenizer
            rewritten, audit = rewrite_processor_batch_two_images(
                batch,
                bindings,
                request,
                image_token_id=int(tokens.convert_tokens_to_ids(processor.image_token)),
                vision_start_token_id=model.model.config.vision_start_token_id,
                vision_end_token_id=model.model.config.vision_end_token_id,
                video_token_id=model.model.config.video_token_id,
            )
            device = next(model.parameters()).device
            inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in rewritten.items()}
            with TwoImageFocusEarthModelPatch(model, bindings, request) as patch, torch.inference_mode():
                generated = model.generate(**inputs, **GENERATION)
            length = inputs['input_ids'].shape[1]
            raw = processor.batch_decode(
                generated[:, length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            generation = dict(audit=audit, runtime=patch.runtime_evidence, generation=dict(GENERATION))
        return (
            dict(
                question_id=sample.question_id,
                benchmark=benchmark,
                raw_response=raw,
                status='OK',
                prompt_identity=prompt_identity(sample, benchmark),
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            ),
            dict(question_id=sample.question_id, sources=source_traces, generation=generation),
        )
    finally:
        for canvas in canvases:
            canvas.close()
