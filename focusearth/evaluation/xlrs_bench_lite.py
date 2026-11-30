"""XLRS-Bench-Lite annotation, answer, and source-space ROI protocols."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from .benchmarks import Sample, _relative, _records, _source

MULTI_TASK = "Land use classification/Overall Land use classification"


TEMPORAL_TASK = "Counting/Counting with changing detection"


TASK_GROUPS = {
    "Complex reasoning/Anomaly Detection and Interpretation": "Anomaly Reasoning",
    "Complex reasoning/Environmental condition reasoning": "Complex Reasoning",
    "Complex reasoning/Route planning": "Planning",
    "Counting/Counting with changing detection": "Spatiotemporal Reasoning",
    "Counting/Counting with complex reasoning": "Complex Reasoning",
    "Counting/Overall counting": "Counting",
    "Counting/Regional counting": "Counting",
    "Land use classification/Overall Land use classification": "Scene Classification",
    "Land use classification/Regional Land use classification": "Scene Classification",
    "Object properties/Object classification": "Object Properties",
    "Object properties/Object color": "Object Properties",
    "Object properties/Object motion state": "Object Properties",
    "Object spatial relationship/Object spatial relationship": "Object Spatial Relationship",
}


TASK_COUNTS = dict(zip(TASK_GROUPS, (100, 100, 100, 60, 100, 60, 100, 100, 200, 800, 800, 60, 500)))


def declared_dimensions(question: str):
    match = re.search(r"(?:image\s+(?:resolution|size)|resolution)\s*[:=]?\s*(\d+)\s*[x×]\s*(\d+)", question, re.I)
    return [int(match[1]), int(match[2])] if match else None


def _year(value: str):
    years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", value)
    return int(years[0]) if len(years) == 1 else None


def _xlrs_sample(row: dict, sources: list[dict]) -> Sample:
    task = row.get("task", row.get("category"))
    if task not in TASK_GROUPS:
        raise ValueError(f"unknown XLRS native task: {task!r}")
    question = row["question"]
    options = row.get("options", row.get("multi-choice options"))
    if not isinstance(options, list) or len(options) != (2 if task == "Object properties/Object motion state" else 4):
        raise ValueError(f"invalid XLRS option count for {task}")
    if any(not isinstance(s, str) or not s.startswith(f"({chr(65+i)}) ") or not s[4:].strip() for i, s in enumerate(options)):
        raise ValueError("XLRS options must retain contiguous labels and original order")
    truth = row.get("ground_truth", row.get("answer"))
    if not isinstance(truth, str) or not truth or len(set(truth)) != len(truth) or not set(truth) <= set("ABCD"[:len(options)]):
        raise ValueError("invalid canonical XLRS answer set")
    if task != MULTI_TASK and len(truth) != 1:
        raise ValueError("multiple answer truth in a single-answer task")
    if len(sources) != (2 if task == TEMPORAL_TASK else 1):
        raise ValueError("XLRS source count/task mismatch")
    if task == TEMPORAL_TASK:
        if sorted(s.get("year") for s in sources if s.get("year") is not None) != [2006, 2012]:
            raise ValueError("temporal sources require unambiguous 2006 and 2012 years")
        sources = sorted(sources, key=lambda s: s["year"])
    qid = row.get("question_id", f"{task}::{row.get('index')}")
    if not isinstance(qid, str) or not re.fullmatch(re.escape(task) + r"::\d+", qid):
        raise ValueError("XLRS sample IDs must be native-task::<native-index>")
    return Sample(qid, question, tuple(sources), truth, task, TASK_GROUPS[task], task,
                  {"options": options, "multiple": task == MULTI_TASK,
                   "declared_size": declared_dimensions(question),
                   "native_l2": row.get("l2-category", row.get("native_l2", "default")),
                   "native_path": row.get("path", "")})


def _xlrs_arrow(root: Path, annotations: Path) -> list[Sample]:
    """Read embedded JPEG headers through Arrow buffers without copying payloads."""
    if not annotations.exists():
        raise FileNotFoundError(f"annotation path does not exist: {annotations}")
    where = annotations
    files = [where] if where.is_file() else sorted(where.glob("*.arrow"))
    if not files and where.is_dir():
        files = sorted((where / "train").glob("*.arrow"))
    if not files:
        raise FileNotFoundError(f"no native Arrow shards under {where}")
    import pyarrow as pa
    import pyarrow.ipc as ipc
    from PIL import Image
    output = []
    for path in files:
        with pa.memory_map(str(path), "r") as handle:
            table = ipc.open_stream(handle).read_all()
            metadata = table.drop(["image"]).to_pylist()
            for ordinal, row in enumerate(metadata):
                sources = []
                for image_ordinal, image in enumerate(table.column("image")[ordinal]):
                    encoded = image["bytes"]
                    native_path = image["path"].as_py() or ""
                    if encoded.is_valid:
                        with pa.BufferReader(encoded.as_buffer()) as stream, Image.open(stream) as decoded:
                            width, height = decoded.size
                        source = {"shard_path": str(path.absolute()), "row": ordinal,
                                  "image_ordinal": image_ordinal, "width": width, "height": height}
                    else:
                        source = _source(_relative(root, native_path))
                    source["native_path"] = native_path
                    year = _year(native_path)
                    if year is not None:
                        source["year"] = year
                    sources.append(source)
                output.append(_xlrs_sample(row, sources))
    return output


def _xlrs_export(root: Path, annotations: Path) -> list[Sample]:
    output = []
    for row in _records(annotations):
        sources = []
        for original in row["sources"]:
            source = dict(original)
            if "path" in source:
                resolved = _relative(root, source["path"])
                source.update(_source(resolved, [source["width"], source["height"]] if "width" in source and "height" in source else None))
            elif "shard_path" in source:
                for key in ("row", "image_ordinal", "width", "height"):
                    if type(source.get(key)) is not int or source[key] < (1 if key in {"width", "height"} else 0):
                        raise ValueError(f"invalid Arrow source {key}")
                source["shard_path"] = str(_relative(root, source["shard_path"]))
                if not Path(source["shard_path"]).is_file():
                    raise FileNotFoundError(source["shard_path"])
            else:
                raise ValueError("XLRS export source needs path or shard_path")
            sources.append(source)
        output.append(_xlrs_sample(row, sources))
    return output

SINGLE_PREFIX = (
    "Answer the question about the remote sensing image.\n"
    "Image 1 is one source-aligned FocusEarth carrier for one source image. The full scene is bilinearly resized from the original image. "
    "Outlined regions mark selected evidence locations at their source-relative positions. Outlines identify locations only and do not encode an answer.\n"
    "Question and choices:\n"
)


TEMPORAL_PREFIX = (
    "Answer the question about the two remote sensing images.\n"
    "Image 1 is the FocusEarth carrier for T1 (2006). Image 2 is the FocusEarth carrier for T2 (2012). "
    "They are shown in chronological order. Each carrier has source-aligned evidence within its own image; "
    "pixel registration between dates is not assumed. Outlines identify selected locations only and do not encode an answer.\n"
    "Question and choices:\n"
)


SINGLE_SUFFIX = (
    "\nSelect the best answer for the multiple-choice question based on the image. "
    "Only respond with the letter corresponding to the correct answer ({letters}). Do not include an explanation.\n"
    "The answer is:"
)

VERSION='FOCUSEARTH_XLRS_OPTION_SET_TOLERANT_V1'
def textkey(s):
 s=' '.join(s.casefold().split())
 return s[:-1].rstrip() if s.endswith('.') else s

def parse(answer,options,multiple):
 if not isinstance(answer,str):return None,'invalid_type'
 texts={};labeled={}
 for item in options:
  m=re.fullmatch(r'\(([A-Z])\)\s*(.+)',item,re.S)
  if not m or m[1] in texts:raise ValueError('invalid canonical options')
  texts[m[1]]=textkey(m[2]);labeled[m[1]]=textkey(item)
 if list(texts)!=list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:len(texts)]):raise ValueError('invalid option alphabet')
 s=answer.strip();candidates=[];ambiguous=False;letter_error=None
 if not s:return None,'empty'
 # A complete letter grammar. No scanning arbitrary text for incidental letters.
 token=r'(?:\([A-Za-z]\)|[A-Za-z])'
 sep=r'(?:\s*[,;/|&+]\s*|\s+)'
 grammar_input=re.sub(r'\band\b',',',s,flags=re.I)
 if re.fullmatch(token+r'(?:(?:'+sep+r')?'+token+r')*\.?',grammar_input,flags=re.I):
  letters=re.findall(r'[A-Za-z]',grammar_input)
  letters=[x.upper() for x in letters]
  if len(set(letters))!=len(letters):letter_error='duplicate_letters'
  elif not set(letters)<=texts.keys():letter_error='invalid_option_letters'
  else:candidates.append(frozenset(letters))
 k=textkey(s)
 hits=[a for a,t in texts.items() if k==t]
 if len(hits)>1:ambiguous=True
 elif len(hits)==1:candidates.append(frozenset(hits))
 full=[a for a,t in labeled.items() if k==t]
 if len(full)==1:candidates.append(frozenset(full))
 if ambiguous or len(set(candidates))>1:return None,'ambiguous'
 if not candidates:return None,letter_error or 'unparseable'
 result=candidates[0]
 if not result:return None,'empty'
 if not multiple and len(result)!=1:return None,'single_choice_extra_options'
 return result,'valid'

def correct(answer,gt,options,multiple):
 parsed,status=parse(answer,options,multiple)
 labels={re.match(r'\(([A-Z])\)',x)[1] for x in options}
 truth=set(gt)
 if not truth or not truth<=labels or len(truth)!=len(gt) or (not multiple and len(truth)!=1):raise ValueError('invalid canonical GT')
 return parsed is not None and parsed==truth,status


# Extract explicit spatial references from question text.
_NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)"


_SIZE_PATTERNS = (
    re.compile(
        r"(?:image\s+)?(?:resolution|size|dimensions?)\s*(?:is|are|=|:)?\s*"
        r"(?P<width>\d+)\s*[xX×]\s*(?P<height>\d+)",
        flags=re.I,
    ),
    re.compile(
        r"(?:\"|')?(?:image[_\s-]*)?(?:width|w)(?:\"|')?\s*[=:]\s*(?P<width>\d+)"
        r"[\s,;]+(?:\"|')?(?:image[_\s-]*)?(?:height|h)(?:\"|')?\s*[=:]\s*(?P<height>\d+)",
        flags=re.I,
    ),
)


_BOX_PATTERN = re.compile(
    rf"(?:\"|')?(?P<label>bounding\s*box|bbox|target\s*box|reference\s*box|"
    rf"region\s*coordinates?|target\s*coordinates?|reference\s*coordinates?|roi)"
    rf"(?:\"|')?\s*(?:is|are|=|:)?\s*[\[(]\s*"
    rf"(?P<x1>{_NUMBER})\s*[,;]\s*(?P<y1>{_NUMBER})\s*[,;]\s*"
    rf"(?P<x2>{_NUMBER})\s*[,;]\s*(?P<y2>{_NUMBER})\s*[\])]",
    flags=re.I,
)


_SOURCE_PATTERNS = (
    re.compile(r"\b(?:image|source)\s*(?:index|id)?\s*[#:=]?\s*(?P<index>\d+)\b", flags=re.I),
    re.compile(r"\bI(?P<index>\d+)\b", flags=re.I),
)


@dataclass(frozen=True)
class SpatialHint:
    """A format-neutral spatial reference extracted only from the user query."""

    bbox: tuple[float, float, float, float]
    coordinate_mode: str
    declared_width: int | None = None
    declared_height: int | None = None
    source_index: int | None = None
    hint_format: str = "query_xyxy"


def _parse_declared_size(question: str) -> tuple[int, int] | None:
    for pattern in _SIZE_PATTERNS:
        match = pattern.search(question)
        if match:
            width, height = int(match.group("width")), int(match.group("height"))
            if width > 0 and height > 0:
                return width, height
    return None


def _parse_source_index(question: str, box_start: int) -> int | None:
    # A source reference must be near the spatial expression. This avoids
    # treating unrelated numbers elsewhere in a long question as image IDs.
    context = question[max(0, box_start - 160) : box_start]
    candidates: list[tuple[int, int]] = []
    for pattern in _SOURCE_PATTERNS:
        for match in pattern.finditer(context):
            candidates.append((match.start(), int(match.group("index")) - 1))
    if not candidates:
        return None
    return max(candidates)[1]


def parse_spatial_hint(question: str) -> SpatialHint | None:
    """Extract a generic XYXY spatial hint from question text.

    Supported forms include resolution/size/dimensions, bbox/bounding box/ROI/
    target coordinates, either order, absolute or normalized coordinates, and
    optional image/source indices. A label is required, so arbitrary numeric
    lists in counting or route-planning questions are not interpreted as boxes.
    """

    text = str(question or "")
    box_match = _BOX_PATTERN.search(text)
    if not box_match:
        return None
    bbox = tuple(float(box_match.group(name)) for name in ("x1", "y1", "x2", "y2"))
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    normalized = all(0.0 <= value <= 1.0 for value in bbox)
    declared_size = _parse_declared_size(text)
    if not normalized and declared_size is None:
        # Absolute coordinates can still be interpreted against the actual
        # source dimensions, but only after the image is opened.
        coordinate_mode = "absolute_source_pixels"
    else:
        coordinate_mode = "normalized" if normalized else "absolute_declared_pixels"
    return SpatialHint(
        bbox=bbox,
        coordinate_mode=coordinate_mode,
        declared_width=declared_size[0] if declared_size else None,
        declared_height=declared_size[1] if declared_size else None,
        source_index=_parse_source_index(text, box_match.start()),
        hint_format=f"query_{box_match.group('label').casefold().replace(' ', '_')}_xyxy",
    )

def expand_roi_square(box, size):
    """Expand a source-frame ROI to a contextual square within the image.

    Use integer half-open XYXY coordinates and round ties to even.
    """
    x1, y1, x2, y2 = box
    width, height = size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('invalid mapped box')
    d, m = (max(x2 - x1, y2 - y1), max(size))
    u = max(d, round(0.04 * m))
    v = max(u, round(0.3 * m))
    side = max(1, min(int(max(u, min(round(4.0 * d), v))), width, height))
    left = max(0, min(round((x1 + x2) / 2 - side / 2), width - side))
    top = max(0, min(round((y1 + y2) / 2 - side / 2), height - side))
    return [left, top, left + side, top + side]


def route(question, sources):
    """Resolve ROI routes from question text and source geometry.

    For equal dimensions: top-left x-right/y-down half-open operational frame.
    A one-pixel dimension difference uses the documented full-frame
    operational normalization. Larger mismatches fall back to retrieval.
    """
    if not sources or any((len(s['width_height']) != 2 or min(s['width_height']) <= 0 for s in sources)):
        raise ValueError('invalid source geometry')
    if [s['ordinal'] for s in sources] != list(range(1,len(sources)+1)):
        raise ValueError('source ordinals must be contiguous and ordered')
    decisions = [dict(source_ordinal=s['ordinal'], source_sha256=s['sha256'], route='EMEF_V1', reason='NO_TEXTUAL_ROI', operational_valid=False, coordinate_provenance='NOT_APPLICABLE', localization_verified=False) for s in sources]
    matches = list(_BOX_PATTERN.finditer(question))
    if not matches:
        if re.search('\\b(?:bbox|bounding\\s*box|roi)\\s*[:=]?\\s*[\\[(]', question, re.I):
            for d in decisions:
                d['reason'] = 'MALFORMED_OR_NONFINITE_BOX'
        return decisions
    if len(matches) != 1:
        for d in decisions:
            d['reason'] = 'MULTIPLE_BOXES_AMBIGUOUS'
        return decisions
    hint = parse_spatial_hint(question)
    if hint is None or not all((math.isfinite(v) for v in hint.bbox)):
        for d in decisions:
            d['reason'] = 'INVALID_BOX'
        return decisions
    index = hint.source_index if hint.source_index is not None else 0 if len(sources) == 1 else None
    if index is None or not 0 <= index < len(sources):
        for d in decisions:
            d['reason'] = 'SOURCE_ASSOCIATION_AMBIGUOUS'
        return decisions
    decision = decisions[index]
    width, height = actual = sources[index]['width_height']
    declared = [hint.declared_width, hint.declared_height] if hint.declared_width else None
    box = list(hint.bbox)
    policy_name = None
    # Documented full-frame operational convention, based only on canonical
    # geometry. Reproduces the ten reviewed one-pixel cases without ID tables.
    if declared and sum(abs(a-b) for a,b in zip(declared,actual)) == 1:
        policy_name = 'ONE_PIXEL_FULL_FRAME_OPERATIONAL'
    decision.update(original_box=box, coordinate_expression=matches[0].group(0), declared_size=declared, actual_size=actual, coordinate_mode=hint.coordinate_mode, coordinate_provenance='PUBLISHER_REGISTRATION_UNVERIFIED', endpoint_policy='OPERATIONAL_HALF_OPEN_XYXY_TOP_LEFT_X_RIGHT_Y_DOWN')
    if hint.coordinate_mode == 'normalized':
        if 'normalized' not in question.casefold():
            decision['reason'] = 'NORMALIZED_OR_TINY_ABSOLUTE_AMBIGUOUS'
            return decisions
        sx, sy = actual
        bounds = [1, 1]
    else:
        bounds = declared or actual
        sx, sy = (width / bounds[0], height / bounds[1])
        if declared and declared != actual:
            if policy_name != 'ONE_PIXEL_FULL_FRAME_OPERATIONAL':
                decision['reason'] = 'MISMATCH_TRANSFORM_UNRESOLVED'
                return decisions
            if sum((abs(a - b) for a, b in zip(declared, actual))) != 1:
                raise ValueError('one-pixel recovery policy applied to unsupported discrepancy')
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= bounds[0] and 0 <= y1 < y2 <= bounds[1]):
        decision['reason'] = 'BOX_OUTSIDE_DECLARED_FRAME'
        return decisions
    rounded = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
    if rounded[0] >= rounded[2] or rounded[1] >= rounded[3]:
        decision['reason'] = 'ROUNDING_COLLAPSE'
        return decisions
    mapped = [max(0, min(width - 1, round(x1 * sx))), max(0, min(height - 1, round(y1 * sy))), max(1, min(width, round(x2 * sx))), max(1, min(height, round(y2 * sy)))]
    if mapped[0] >= mapped[2] or mapped[1] >= mapped[3]:
        decision['reason'] = 'ROUNDING_COLLAPSE'
        return decisions
    expanded = expand_roi_square(mapped, actual)
    decision.update(route='DIRECT_QUESTION_ROI', operational_valid=True, reason=policy_name or 'DECLARED_ACTUAL_OPERATIONAL_FRAME', scale_xy=[sx, sy], mapped_box=mapped, expanded_box=expanded, expansion_contains_mapped=expanded[0] <= mapped[0] and expanded[1] <= mapped[1] and (expanded[2] >= mapped[2]) and (expanded[3] >= mapped[3]), publisher_transform_verified=False)
    return decisions
