"""LRS-VQA question processing, answering prompts and free-answer evaluation."""
from __future__ import annotations

from collections import Counter
import re, string


def normalize_free_answer(value) -> str:
    text = str(value).strip().lower().replace("\n", " ").replace("\t", " ")
    text = re.split(r"(?:\bbecause\b|\btherefore\b|\bso\b|\.|;)", text)[0]
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    text = {
        "y": "yes", "yeah": "yes", "true": "yes", "1": "yes",
        "n": "no", "false": "no", "0": "no",
    }.get(text, text)
    return {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    }.get(text, text)


def token_f1(pred, truth):
    p, g = pred.split(), truth.split()
    if not p or not g:
        return 0.0
    counts = Counter(g)
    overlap = 0
    for token in p:
        if counts[token] > 0:
            counts[token] -= 1
            overlap += 1
    precision, recall = overlap / len(p), overlap / len(g)
    return 0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def evaluate_free_answer(candidate, ground_truth):
    p, g = normalize_free_answer(candidate), normalize_free_answer(ground_truth)
    if not p or not g:
        return False, "empty"
    if p == g:
        return True, "exact"
    if p.isdigit() and g.isdigit() and int(p) == int(g):
        return True, "integer"
    if len(p) >= 3 and len(g) >= 3 and (p in g or g in p):
        return True, "substring"
    score = token_f1(p, g)
    return (score >= 0.8, "token_f1" if score >= 0.8 else "mismatch")


LRS_VQA_TEMPLATE = """You are an intelligent remote sensing analyst.
Image 1 is one source-aligned full-detail image. The entire scene is a direct bilinear resize from the full-resolution source. Outlined regions mark selected evidence locations at their original positions. Outlines identify locations only and do not encode the answer.
Question: {question}
Return only the final answer as a single word or short phrase.
Do not include reasoning, labels, tags, or any other text.
"""

# Question-role extraction
VERSION = "LRS_QUESTION_ROLES_V1"
SUFFIX = re.compile(r"\s*answer the question using a single word or phrase\.?\s*$", re.I)

# Match longest aliases first; canonical values are retrieval descriptions.
ALIASES = {
    "ground-track-field": "ground track field", "ground track field": "ground track field",
    "cement-concrete-pavement": "cement concrete pavement",
    "cement concrete pavement": "cement concrete pavement",
    "basketball-court": "basketball court", "basketball court": "basketball court",
    "football-field": "football field", "football field": "football field",
    "tennis-court": "tennis court", "tennis court": "tennis court",
    "containment vessel": "containment vessel", "boarding bridge": "boarding bridge",
    "terminal building": "terminal building", "unfinished building": "unfinished building",
    "storage tank": "storage tank", "lattice-tower": "lattice tower",
    "lattice tower": "lattice tower", "tower crane": "tower crane",
    "engineering vehicle": "engineering vehicle", "service vehicle": "service vehicle",
    "ground vehicle": "ground vehicle", "shipping container": "shipping container",
    "truck parking": "truck parking", "car parking": "car parking",
    "parking lot": "parking lot", "parking area": "parking area",
    "goods yard": "goods yard", "coal yard": "coal yard", "gas station": "gas station",
    "power station": "power station", "water treatment plant": "water treatment plant",
    "wind mill": "wind mill", "windmill": "wind mill", "ship lock": "ship lock",
    "foundation pit": "foundation pit", "foundation-pit": "foundation pit",
    "cooling tower": "cooling tower", "cooling-tower": "cooling tower",
    "toll gate": "toll gate", "toll-gate": "toll gate", "soccer ball field": "soccer field",
    "soccer-ball-field": "soccer field", "swimming pool": "swimming pool",
    "airbus plane": "airbus plane", "boeing plane": "boeing plane",
    "airbus airplane": "airbus plane", "boeing airplane": "boeing plane",
    "railway track": "railway track", "railroad track": "railway track",
    "roadway": "road", "water body": "water body", "waterbody": "water body",
    "baseball diamond": "baseball diamond", "baseball field": "baseball field",
    "runway marking": "runway marking", "taxiway line": "taxiway line",
    "apron marking": "apron marking", "breakwater": "breakwater",
    "roundabout": "roundabout", "storehouse": "storehouse", "warehouse": "warehouse",
    "substation": "substation", "chimney": "chimney", "genset": "genset",
    "gravity dam": "gravity dam", "flood dam": "flood dam", "arch dam": "arch dam",
    "airport": "airport", "aircraft": "aircraft", "airplane": "airplane", "plane": "plane",
    "bridge": "bridge", "intersection": "intersection", "building": "building",
    "terminal": "terminal", "runway": "runway", "taxiway": "taxiway",
    "apron": "apron", "ramp": "ramp", "gate": "gate", "hangar": "hangar",
    "ship": "ship", "boat": "boat", "dock": "dock", "harbor": "harbor",
    "port": "port", "river": "river", "lake": "lake", "water": "water",
    "road": "road", "railway": "railway", "track": "track", "path": "path",
    "field": "field", "plot": "plot", "court": "court", "park": "park",
    "tank": "tank", "crane": "crane", "vehicle": "vehicle", "truck": "truck",
    "car": "car", "container": "container", "house": "house", "roof": "roof",
    "rooftop": "roof", "tree": "tree", "vegetation": "vegetation",
    "forest": "forest", "terrain": "terrain", "tarmac": "tarmac",
    "pavement": "pavement", "surface": "surface", "marking": "marking",
    "shadow": "shadow", "tower": "tower", "stadium": "stadium",
    "farm": "farm", "industrial area": "industrial area", "residential area": "residential area",
    "smoke": "smoke", "vapor": "vapor", "grass": "grass", "seat": "seat",
    "pool": "pool", "facility": "facility", "airfield": "airfield",
}

GENERIC_PLACEHOLDERS = {
    "structure", "object", "feature", "area", "environment", "setting", "type",
    "kind", "surface", "terrain", "transportation mode", "natural element",
    "natural feature", "space", "infrastructure",
}

EXTREMAL_PATTERNS = {
    "top-most": r"\b(?:top[- ]?most|upper[- ]?most)\b",
    "bottom-most": r"\b(?:bottom[- ]?most|lower[- ]?most)\b",
    "left-most": r"\b(?:left[- ]?most)\b",
    "right-most": r"\b(?:right[- ]?most)\b",
    "largest": r"\b(?:largest|larger|biggest)\b",
    "smallest": r"\b(?:smallest|smaller)\b",
    "middle": r"\bmiddle\b",
}

RELATIVE_RELATIONS = [
    "immediate left of", "immediate right of", "directly left of", "directly right of",
    "to the left of", "to the right of", "left of", "right of", "north of", "south of",
    "east of", "west of", "northwest of", "northeast of", "southwest of", "southeast of",
    "beside", "between", "parallel to", "parallel", "adjacent to", "adjacent",
    "closest to", "near", "nearby", "beneath", "underneath", "below", "above",
    "surrounding", "surrounds", "around", "crossing", "crosses", "connected to",
    "next to", "bordering", "borders", "parked on", "located at", "located in",
]

REGION_SYNONYMS = {
    "top-left": "top_left", "upper-left": "top_left", "upper left": "top_left",
    "top left": "top_left", "northwest": "top_left",
    "top-middle": "top_center", "top middle": "top_center", "top-center": "top_center", "upper middle": "top_center",
    "top-right": "top_right", "upper-right": "top_right", "upper right": "top_right",
    "top right": "top_right", "northeast": "top_right",
    "middle-left": "middle_left", "middle left": "middle_left", "center-left": "middle_left",
    "center left": "middle_left",
    "center": "center", "centre": "center", "middle": "center",
    "middle-right": "middle_right", "middle right": "middle_right", "center-right": "middle_right",
    "center right": "middle_right",
    "bottom-left": "bottom_left", "lower-left": "bottom_left", "lower left": "bottom_left",
    "bottom left": "bottom_left", "southwest": "bottom_left",
    "bottom-middle": "bottom_center", "bottom middle": "bottom_center", "bottom-center": "bottom_center", "lower middle": "bottom_center",
    "bottom-right": "bottom_right", "lower-right": "bottom_right", "lower right": "bottom_right",
    "bottom right": "bottom_right", "southeast": "bottom_right",
    "top": "top", "upper": "top", "bottom": "bottom", "lower": "bottom",
    "left": "left", "right": "right",
}

ATTRIBUTE_BY_CATEGORY = {
    "object color": "color", "object shape": "shape", "object status": "status_action_function",
    "object category": "category_identity", "object background": "relation_context",
    "rural or urban": "rural_urban", "count": "count", "reasoning": "reasoning_relation",
}


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", SUFFIX.sub("", text.replace("\\'", "'")).strip())


def _plural_pattern(alias: str) -> str:
    escaped = re.escape(alias).replace(r"\ ", r"[\s_-]+")
    return rf"(?<![a-z]){escaped}(?:e?s)?(?![a-z])"


def find_entities(question: str) -> list[dict]:
    low = question.lower()
    candidates = []
    for alias, canonical in sorted(ALIASES.items(), key=lambda x: (-len(x[0]), x[0])):
        for m in re.finditer(_plural_pattern(alias), low):
            candidates.append({"start": m.start(), "end": m.end(), "surface": question[m.start():m.end()],
                               "canonical": canonical, "alias": alias})
    chosen = []
    for item in sorted(candidates, key=lambda x: (x["start"], -(x["end"] - x["start"]))):
        if any(not (item["end"] <= old["start"] or item["start"] >= old["end"]) for old in chosen):
            continue
        chosen.append(item)
    chosen.sort(key=lambda x: x["start"])
    for item in chosen:
        prefix = low[max(0, item["start"] - 70):item["start"]]
        suffix = low[item["end"]:min(len(low), item["end"] + 80)]
        # LRS frequently coordinates selectors ("bottom-most and largest
        # bridge"). Restrict the search to the final 48 characters before the
        # noun so selectors in an earlier entity phrase cannot leak forward.
        selector_context = prefix[-48:]
        selectors = [name for name, pat in EXTREMAL_PATTERNS.items() if re.search(pat, selector_context)]
        # Literal image-region phrases can occur after the noun.
        region = find_absolute_region(question[max(0, item["start"] - 80):min(len(question), item["end"] + 120)])
        item["selectors"] = selectors
        item["absolute_region_nearby"] = region["family"] if region else None
        item["anchored"] = bool(selectors or region)
        item["is_generic_placeholder"] = _is_placeholder(low, item)
        item["context_after"] = suffix.strip()
    return chosen


def _is_placeholder(low: str, item: dict) -> bool:
    if item["canonical"] not in GENERIC_PLACEHOLDERS:
        return False
    prefix = low[max(0, item["start"] - 12):item["start"]]
    return bool(re.search(r"\b(?:what|which)\s+(?:kind\s+of\s+|type\s+of\s+)?$", prefix))


def find_absolute_region(question: str) -> dict | None:
    low = question.lower().replace("_", "-")
    # Requiring image/picture prevents relative directions from becoming masks.
    for surface, family in sorted(REGION_SYNONYMS.items(), key=lambda x: -len(x[0])):
        s = re.escape(surface).replace(r"\ ", r"\s+")
        patterns = [
            rf"\b{s}\s+(?:part|section|region|corner|side)\s+of\s+(?:the\s+)?(?:image|picture)\b",
            rf"\b(?:part|section|region|corner|side)\s+of\s+(?:the\s+)?(?:image|picture)\s+(?:at|on|in)\s+(?:the\s+)?{s}\b",
        ]
        for pat in patterns:
            m = re.search(pat, low)
            if m:
                return {"family": family, "surface": question[m.start():m.end()], "start": m.start(), "end": m.end()}
    return None


def find_relations(question: str) -> list[str]:
    low = question.lower()
    hits = []
    for phrase in sorted(RELATIVE_RELATIONS, key=lambda x: (-len(x), x)):
        if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", low):
            if not any(phrase in old or old in phrase for old in hits):
                hits.append(phrase)
    return hits


def parse_question(text: str, category: str) -> dict:
    question = normalize_question(text)
    mentions = find_entities(question)
    concrete = [x for x in mentions if not x["is_generic_placeholder"]]
    anchored = [x for x in concrete if x["anchored"]]
    absolute = find_absolute_region(question)
    relations = find_relations(question)
    scene_global = bool(re.search(r"\b(?:scene|image|picture|this area)\b", question, re.I)) and not concrete

    target = None
    status = "AMBIGUOUS_REFERENT"
    trace = []
    if scene_global:
        status = "SCENE_GLOBAL_NO_OBJECT_TARGET"
        trace.append("no concrete entity in explicit scene/global question")
    elif len(anchored) == 1:
        target = anchored[0]
        status = "CONFIDENT_REFERENT"
        trace.append("unique entity with explicit selector or image-region modifier")
    elif len(anchored) > 1:
        # Multiple lexical mentions may denote the same canonical anchor.
        canon = {x["canonical"] for x in anchored}
        if len(canon) == 1:
            target = anchored[-1]
            status = "CONFIDENT_REFERENT"
            trace.append("multiple anchored mentions share one canonical entity")
        else:
            trace.append("multiple differently typed anchored entities")
    elif len(concrete) == 1:
        target = concrete[0]
        status = "CONFIDENT_REFERENT"
        trace.append("single concrete entity")
    elif not concrete:
        trace.append("no concrete entity detected")
    else:
        trace.append("multiple concrete entities without unique anchor")

    supports = [x for x in concrete if target is None or x is not target]
    if status == "CONFIDENT_REFERENT" and len(concrete) == 1:
        structure = "SINGLE_EXPLICIT_REFERENT"
    elif status == "CONFIDENT_REFERENT" and len(concrete) > 1 and relations:
        structure = "EXPLICIT_MULTI_ENTITY_RELATIONAL"
    elif status == "CONFIDENT_REFERENT" and len(concrete) > 1:
        structure = "REFERENT_PLUS_NAMED_SUPPORT"
    elif status == "SCENE_GLOBAL_NO_OBJECT_TARGET":
        structure = "SCENE_GLOBAL"
    else:
        structure = "AMBIGUOUS"

    return {
        "parser_version": VERSION,
        "normalized_question": question,
        "category": category,
        "status": status,
        "structure_class": structure,
        "target_entity": target["canonical"] if target else None,
        "target_surface": target["surface"] if target else None,
        "target_selectors": target["selectors"] if target else [],
        "supporting_entities": [{"canonical": x["canonical"], "surface": x["surface"],
                                  "selectors": x["selectors"]} for x in supports],
        "asked_attribute": ATTRIBUTE_BY_CATEGORY.get(category),
        "absolute_image_region": absolute,
        "extremal_selectors": sorted({s for x in mentions for s in x["selectors"]}),
        "relative_relations": relations,
        "all_entity_mentions": mentions,
        "decision_trace": trace,
    }
