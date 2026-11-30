"""Dataset records and shared evaluation helpers."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .lrs_vqa import evaluate_free_answer, normalize_free_answer

@dataclass(frozen=True)
class Sample:
    question_id: str
    question: str
    sources: tuple[dict, ...]
    ground_truth: Any
    category: str = ""
    subset: str = ""
    task: str = ""
    metadata: dict = field(default_factory=dict)


NAMES = ("MME-RealWorld-RS", "LRS-VQA", "LRS-GRO", "XLRS-Bench-Lite")


VQA_CATEGORIES = {"reasoning", "object shape", "rural or urban", "object category",
                  "object status", "count", "object color", "object background"}


VQA_CATEGORY_COUNTS = {"reasoning": 1000, "object shape": 885, "rural or urban": 1252,
                       "object category": 987, "object status": 1000, "count": 1199,
                       "object color": 765, "object background": 245}


def _relative(root: Path, value: str) -> Path:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value:
        raise ValueError(f"expected a safe dataset-relative path: {value!r}")
    return root.joinpath(*p.parts)


def _records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("annotations must be a JSON list or JSONL records")
    return value


def _source(path: Path, dimensions=None) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"missing dataset image: {path}")
    if dimensions is None:
        from PIL import Image
        with Image.open(path) as image:
            dimensions = image.size
    width, height = map(int, dimensions)
    if min(width, height) <= 0:
        raise ValueError("invalid source dimensions")
    return {"path": str(path), "width": width, "height": height}


def _lrs(benchmark: str, root: Path, annotations: Path) -> list[Sample]:
    output = []
    for row in _records(annotations):
        if benchmark == "LRS-VQA":
            qid = str(row["question_id"])
            subset = qid.split("_", 1)[0]
            image = PurePosixPath(str(row["image"])).name
            source = _source(_relative(root, image), row.get("image_size"))
            output.append(Sample(qid, row["text"], (source,), row["ground_truth"],
                                 row["category"], subset))
        else:
            source = _source(_relative(root, row["image_name"]))
            output.append(Sample(str(row["question_id"]), row["question"], (source,),
                                 row["ground_truth"], row["category"], row["type"],
                                 metadata={"split": row.get("split", "test")}))
    return output


def validate_population(samples: list[Sample], benchmark: str, strict: bool = True) -> None:
    ids = [s.question_id for s in samples]
    if not ids or any(not isinstance(q, str) or not q for q in ids) or len(set(ids)) != len(ids):
        raise ValueError("empty population, empty ID or duplicate question IDs")
    if any(not isinstance(s.question, str) or not s.question.strip() for s in samples):
        raise ValueError("questions must be nonempty strings")
    if not strict:
        return
    if benchmark == "LRS-VQA":
        if len(samples) != 7333 or Counter(s.subset for s in samples) != {"FAIR": 2272, "GLH-Bridge": 1062, "STAR": 3999} or Counter(s.category for s in samples) != VQA_CATEGORY_COUNTS:
            raise ValueError("LRS-VQA canonical population/subsets/categories mismatch")
    elif benchmark == "LRS-GRO":
        if len(samples) != 9734 or Counter(s.subset for s in samples) != {"global": 2328, "object": 5110, "region": 2296} or any(s.metadata.get("split") != "test" for s in samples):
            raise ValueError("LRS-GRO canonical Test population/levels mismatch")
    elif benchmark == "XLRS-Bench-Lite":
        from .xlrs_bench_lite import TASK_COUNTS
        if len(samples) != 3080 or Counter(s.task for s in samples) != TASK_COUNTS or sum(len(s.sources) == 2 for s in samples) != 60:
            raise ValueError("XLRS canonical population/tasks/temporal composition mismatch")
        for task, count in TASK_COUNTS.items():
            if {s.question_id for s in samples if s.task == task} != {f"{task}::{i}" for i in range(count)}:
                raise ValueError(f"XLRS native ID population mismatch for {task}")


def load_samples(benchmark: str, root: str, annotations: str, strict: bool = True) -> list[Sample]:
    if benchmark not in NAMES:
        raise ValueError(f"unknown benchmark: {benchmark!r}; expected one of {NAMES}")
    data_root, annotation_path = Path(root).expanduser().absolute(), Path(annotations).expanduser()
    if benchmark == NAMES[0]:
        from .mme_dataset import load_mme_dataset
        samples = [Sample(s.question_id, s.question, ({"path": str(s.image_path)},), s.ground_truth,
                          s.category, metadata={"options": list(s.answer_choices), "annotation_index": s.annotation_index})
                   for s in load_mme_dataset(data_root, annotation_path, strict_population=strict)]
    elif benchmark in ("LRS-VQA", "LRS-GRO"):
        samples = _lrs(benchmark, data_root, annotation_path)
    else:
        from .xlrs_bench_lite import _xlrs_export, _xlrs_arrow
        samples = (_xlrs_export if annotation_path.suffix in (".jsonl", ".json") else _xlrs_arrow)(data_root, annotation_path)
    validate_population(samples, benchmark, strict)
    return samples


def extract_answer(raw_response: str) -> tuple[str,str]:
    if not isinstance(raw_response,str):raise TypeError("raw_response must be str")
    text=raw_response.strip();match=re.search(r"<answer>(.*?)</answer>",text,re.I|re.S)
    if match:return match.group(1).strip(),"answer_tag"
    for candidate in (text,raw_response):
        match=re.search(r"\{[\s\S]*?\}",candidate)
        if not match:continue
        try:
            obj=json.loads(match.group(0))
            for key in ("response","answer","final_answer","prediction"):
                if key in obj:return str(obj[key]).strip(),"json"
        except Exception:pass
    lines=[x.strip() for x in text.splitlines() if x.strip()]
    return (lines[0],"first_line") if lines else ("","empty")


def prompt_identity(sample: Sample, benchmark: str) -> str:
    if benchmark == "MME-RealWorld-RS":
        from .prompt import PROMPT_PROTOCOL
        return PROMPT_PROTOCOL
    if benchmark == "LRS-VQA":
        return "LRS_VQA_DIRECT_ANSWER_V1"
    if benchmark == "LRS-GRO":
        return "LRS_GRO_DIRECT_ANSWER_V1"
    if benchmark == "XLRS-Bench-Lite":
        from .xlrs_bench_lite import MULTI_TASK, TEMPORAL_TASK
        if sample.task == MULTI_TASK:
            return "XLRS_MULTIPLE_OPTIONS"
        if sample.task == TEMPORAL_TASK:
            return "XLRS_TEMPORAL_ABCD"
        return "XLRS_SINGLE_AB" if len(sample.metadata["options"]) == 2 else "XLRS_SINGLE_ABCD"
    raise ValueError(f"unknown benchmark: {benchmark!r}")


def build_prompt(sample: Sample, benchmark: str) -> str:
    if benchmark == "MME-RealWorld-RS":
        from .prompt import build_mme_prompt
        return build_mme_prompt(sample.question, sample.metadata["options"])
    if benchmark in ("LRS-VQA", "LRS-GRO"):
        from .lrs_vqa import LRS_VQA_TEMPLATE
        from .lrs_gro import LRS_GRO_TEMPLATE
        return (LRS_VQA_TEMPLATE if benchmark == "LRS-VQA" else LRS_GRO_TEMPLATE).replace("{question}", sample.question)
    if benchmark != "XLRS-Bench-Lite":
        raise ValueError(f"unknown benchmark: {benchmark!r}")
    from .xlrs_bench_lite import MULTI_TASK, TEMPORAL_TASK, SINGLE_PREFIX, TEMPORAL_PREFIX, SINGLE_SUFFIX
    options = sample.metadata["options"]
    if sample.task == MULTI_TASK:
        return ("Answer the following question based on the provided remote-sensing image(s).\n\n"
                + "Question: " + sample.question + "\n\nOptions:\n" + "\n".join(options)
                + "\n\nSelect all correct options.\nOutput only their letters in alphabetical order, separated by spaces.\n"
                + "Do not provide an explanation.")
    if sample.task == TEMPORAL_TASK and [s.get("year") for s in sample.sources] != [2006, 2012]:
        raise ValueError("temporal prompt requires source order 2006 then 2012")
    prefix = TEMPORAL_PREFIX if sample.task == TEMPORAL_TASK else SINGLE_PREFIX
    letters = ", ".join(chr(65+i) for i in range(len(options)))
    return prefix + sample.question + "The choices are listed below:\n" + "\n".join(options) + "\n" + SINGLE_SUFFIX.format(letters=letters)


def score_response(sample: Sample, raw: str, benchmark: str) -> dict:
    if not isinstance(raw, str):
        raise TypeError("raw response must be the original decoded string")
    if benchmark == "MME-RealWorld-RS":
        from .mme_metrics import score_response as mme_score, PARSER_PROTOCOL
        result = mme_score(raw, sample.ground_truth)
        return {**result, "extracted_answer": result["answer"], "evaluation_profile": PARSER_PROTOCOL}
    if benchmark == "XLRS-Bench-Lite":
        from .xlrs_bench_lite import parse as parse_xlrs, correct as correct_xlrs, VERSION as XLRS_PROTOCOL
        options, multiple = sample.metadata["options"], sample.metadata["multiple"]
        parsed, status = parse_xlrs(raw, options, multiple)
        ok, _ = correct_xlrs(raw, sample.ground_truth, options, multiple)
        return {"correct": bool(ok), "valid": status == "valid", "extracted_answer": sorted(parsed) if parsed is not None else None,
                "extraction_method": status, "error": None if status == "valid" else status,
                "evaluation_profile": XLRS_PROTOCOL}
    candidate, method = extract_answer(raw)
    if benchmark == "LRS-VQA":
        ok, match = evaluate_free_answer(candidate, sample.ground_truth)
        profile = "FOCUSEARTH_LRS_VQA_FREE_ANSWER_V1"
        normalized = normalize_free_answer(candidate)
    elif benchmark == "LRS-GRO":
        from .lrs_gro import wordnet_match, WORDNET_PROTOCOL
        ok, match = wordnet_match(candidate, sample.ground_truth)
        profile, normalized = WORDNET_PROTOCOL, candidate.lower().strip()
    else:
        raise ValueError(f"unknown benchmark: {benchmark!r}")
    valid = bool(normalized)
    return {"correct": bool(ok), "valid": valid, "extracted_answer": candidate,
            "normalized_answer": normalized, "extraction_method": method, "match_method": match,
            "error": None if valid else "empty_answer", "evaluation_profile": profile}


def _aggregate(records: list[dict]) -> dict:
    n = len(records)
    correct = sum(r["correct"] for r in records)
    return {"total": n, "correct": correct, "invalid": sum(not r["valid"] for r in records),
            "failed": sum(r["failed"] for r in records),
            "accuracy": correct / n if n else None,
            "accuracy_percent": 100 * correct / n if n else None}


def compute_metrics(samples: list[Sample], predictions, benchmark: str) -> dict:
    if benchmark not in NAMES:
        raise ValueError(f"unknown benchmark: {benchmark!r}")
    expected = {s.question_id: s for s in samples}
    if not samples or len(expected) != len(samples):
        raise ValueError("metric samples must have unique IDs and nonempty population")
    indexed = {}
    for row in predictions:
        qid = row["question_id"]
        if not isinstance(qid, str) or qid in indexed:
            raise ValueError(f"invalid or duplicate prediction ID: {qid!r}")
        indexed[qid] = row
    missing, extra = expected.keys() - indexed.keys(), indexed.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"prediction population mismatch: {len(missing)} missing, {len(extra)} extra; missing sample={sorted(missing)[:3]}, extra sample={sorted(extra)[:3]}")
    if benchmark == "MME-RealWorld-RS":
        from .mme_metrics import compute_metrics as mme_metrics
        rows = [{"question_id": s.question_id, "category": s.category, "ground_truth": s.ground_truth,
                 "raw_response": indexed[s.question_id]["raw_response"],
                 "status": indexed[s.question_id].get("status")} for s in samples]
        return {**mme_metrics(rows, expected_rows=len(samples)), "unique": len(samples), "missing": 0, "duplicates": 0}
    evaluated = []
    categories, subsets, tasks = defaultdict(list), defaultdict(list), defaultdict(list)
    subset_categories = defaultdict(lambda: defaultdict(list))
    for s in samples:
        row = indexed[s.question_id]
        result = score_response(s, row["raw_response"], benchmark)
        failed = row.get("status") in {"ERROR", "FAILED", "FAILURE"}
        result = {**result, "correct": result["correct"] and not failed, "failed": failed}
        evaluated.append(result)
        categories[s.category].append(result)
        subsets[s.subset].append(result)
        tasks[s.task or s.category].append(result)
        subset_categories[s.subset][s.category].append(result)
    output = {**_aggregate(evaluated), "unique": len(samples), "missing": 0, "duplicates": 0,
              "evaluation_profile": evaluated[0]["evaluation_profile"],
              "categories": {k: _aggregate(v) for k, v in sorted(categories.items())},
              "subsets": {k: _aggregate(v) for k, v in sorted(subsets.items())},
              "tasks": {k: _aggregate(v) for k, v in sorted(tasks.items())},
              "subset_categories": {k: {c: _aggregate(v) for c, v in sorted(cs.items())} for k, cs in sorted(subset_categories.items())}}
    for subset, cs in output["subset_categories"].items():
        output["subsets"][subset]["average_accuracy_percent"] = sum(v["accuracy_percent"] for v in cs.values()) / len(cs)
    output["category_macro_accuracy_percent"] = sum(v["accuracy_percent"] for v in output["categories"].values()) / len(categories)
    output["task_macro_accuracy_percent"] = sum(v["accuracy_percent"] for v in output["tasks"].values()) / len(tasks)
    return output
