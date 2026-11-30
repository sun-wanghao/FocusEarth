"""CPU-only tests for benchmark scientific contracts and population integrity."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from focusearth.evaluation.benchmarks import Sample, load_samples, build_prompt, prompt_identity, score_response, compute_metrics
from focusearth.evaluation.xlrs_bench_lite import MULTI_TASK, TEMPORAL_TASK, declared_dimensions
from focusearth.evaluation.lrs_vqa import LRS_VQA_TEMPLATE
from focusearth.evaluation.lrs_gro import LRS_GRO_TEMPLATE


def sample(qid="q1", truth="yes", category="count", subset="FAIR", task="", **metadata):
    return Sample(qid, "How many bridges?", ({"path": "synthetic.png"},), truth, category, subset, task, metadata)


class PromptContracts(unittest.TestCase):
    def test_lrs_exact_templates_and_original_question(self):
        self.assertEqual(hashlib.sha256(LRS_VQA_TEMPLATE.encode()).hexdigest(), "82bc1cb1938a45629d24d3916c227d4c055ee041de00cc265d6ebdbb3f082c6d")
        self.assertEqual(hashlib.sha256(LRS_GRO_TEMPLATE.encode()).hexdigest(), "3d6a64f97a1ff714fb20705885bc6830551a33179a6214e2e7ffd6c9e188ba13")
        s = sample()
        self.assertIn("Question: How many bridges?\n", build_prompt(s, "LRS-VQA"))
        self.assertTrue(build_prompt(s, "LRS-GRO").endswith("\n"))

    def test_xlrs_prompt_layout_and_branches(self):
        task = "Object properties/Object motion state"
        s = sample(task=task, options=["(A) Yes", "(B) No"], multiple=False)
        p = build_prompt(s, "XLRS-Bench-Lite")
        self.assertIn("bridges?The choices are listed below:\n(A) Yes\n(B) No\n\nSelect", p)
        self.assertTrue(p.endswith("The answer is:"))
        self.assertFalse(p.endswith("\n"))
        self.assertEqual(prompt_identity(s, "XLRS-Bench-Lite"), "XLRS_SINGLE_AB")
        temporal = Sample("time", "Changes?", ({"year": 2012}, {"year": 2006}), "A", task=TEMPORAL_TASK, metadata={"options": ["(A) 1", "(B) 2", "(C) 3", "(D) 4"]})
        with self.assertRaises(ValueError):
            build_prompt(temporal, "XLRS-Bench-Lite")
        temporal = Sample("time", "Changes?", tuple(reversed(temporal.sources)), "A", task=TEMPORAL_TASK, metadata=temporal.metadata)
        self.assertIn("chronological order", build_prompt(temporal, "XLRS-Bench-Lite"))
        self.assertEqual(prompt_identity(temporal, "XLRS-Bench-Lite"), "XLRS_TEMPORAL_ABCD")

    def test_xlrs_multiple_prompt_is_task_routed(self):
        s = sample(task=MULTI_TASK, options=["(A) Field", "(B) Road", "(C) Water", "(D) House"], multiple=True)
        p = build_prompt(s, "XLRS-Bench-Lite")
        self.assertIn("Select all correct options.\nOutput only their letters in alphabetical order", p)
        self.assertNotIn("The answer is:", p)
        self.assertEqual(prompt_identity(s, "XLRS-Bench-Lite"), "XLRS_MULTIPLE_OPTIONS")

    def test_mme_prompt_reuses_current_public_implementation(self):
        from focusearth.evaluation.prompt import build_mme_prompt
        options = [f"({c}) value" for c in "ABCDE"]
        s = sample(options=options)
        self.assertEqual(build_prompt(s, "MME-RealWorld-RS"), build_mme_prompt(s.question, options))


class EvaluationContracts(unittest.TestCase):
    def test_vqa_extraction_matcher_and_number_order(self):
        self.assertTrue(score_response(sample(truth="storage tank"), "tank", "LRS-VQA")["correct"])
        self.assertEqual(score_response(sample(), '{"answer":"yes"}', "LRS-VQA")["extraction_method"], "json")
        # Literal 1 means yes;
        # the word one maps to 1 after the yes/no pass.
        self.assertFalse(score_response(sample(truth="one"), "1", "LRS-VQA")["correct"])
        self.assertFalse(score_response(sample(), "", "LRS-VQA")["valid"])

    def test_gro_uses_exact_or_noun_wordnet_without_substring(self):
        from focusearth.evaluation import lrs_gro as g
        class Lemma:
            def lemmatize(self, value):
                self.seen = value
                return value
        class Synset:
            def path_similarity(self, other): return 0.8
        class WordNet:
            def synsets(self, value): return [Synset()]
        g.wordnet_match.cache_clear()
        with patch.object(g, "_wordnet_resources", return_value=(WordNet(), Lemma())):
            scored = score_response(sample(truth="automobile"), "car", "LRS-GRO")
        self.assertTrue(scored["correct"])
        self.assertEqual(scored["match_method"], "wordnet")
        self.assertNotIn("adjudication", scored["evaluation_profile"])
        self.assertTrue(score_response(sample(truth="YES"), " yes ", "LRS-GRO")["correct"])
        self.assertFalse(score_response(sample(truth=""), "anything", "LRS-GRO")["correct"])
        g.wordnet_match.cache_clear()

    def test_xlrs_complete_option_set_and_duplicate_rejection(self):
        s = sample(truth="AC", task=MULTI_TASK, options=["(A) Field", "(B) Road", "(C) Water", "(D) House"], multiple=True)
        self.assertTrue(score_response(s, "C and A", "XLRS-Bench-Lite")["correct"])
        self.assertFalse(score_response(s, "A", "XLRS-Bench-Lite")["correct"])
        for bad in ("A A C", "I choose A and C", "E", ""):
            self.assertFalse(score_response(s, bad, "XLRS-Bench-Lite")["valid"], bad)
        s = sample(truth="A", options=s.metadata["options"], multiple=False)
        self.assertTrue(score_response(s, "Field.", "XLRS-Bench-Lite")["correct"])
        self.assertFalse(score_response(s, "A C", "XLRS-Bench-Lite")["valid"])

    def test_metrics_ignore_saved_correctness_keep_errors_and_validate_ids(self):
        ss = [sample("a", category="count"), sample("b", category="reasoning"), sample("c", category="count")]
        predictions = [{"question_id": "a", "raw_response": "no", "correct": True},
                       {"question_id": "b", "raw_response": "yes", "status": "ERROR"},
                       {"question_id": "c", "raw_response": "", "status": "OK"}]
        result = compute_metrics(ss, predictions, "LRS-VQA")
        self.assertEqual((result["total"], result["correct"], result["invalid"], result["failed"]), (3, 0, 1, 1))
        with self.assertRaises(ValueError): compute_metrics(ss, predictions[:2], "LRS-VQA")
        with self.assertRaises(ValueError): compute_metrics(ss, predictions + predictions[:1], "LRS-VQA")
        with self.assertRaises(ValueError): compute_metrics(ss, predictions + [{"question_id": "x", "raw_response": "yes"}], "LRS-VQA")


class DatasetContracts(unittest.TestCase):
    def test_vqa_basename_resolution_and_strict_population(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); Image.new("RGB", (8, 6)).save(root / "image.png")
            row = {"question_id": "FAIR_1", "image": "LRS_VQA/image/image.png", "image_size": [8, 6],
                   "text": "Original question", "ground_truth": "yes", "category": "count"}
            ann = root / "annotations.jsonl"; ann.write_text(json.dumps(row) + "\n")
            s = load_samples("LRS-VQA", str(root), str(ann), strict=False)[0]
            self.assertEqual((s.question, s.sources[0]["width"], s.subset), ("Original question", 8, "FAIR"))
            self.assertNotIn("ground_truth", s.sources[0])
            with self.assertRaises(ValueError): load_samples("LRS-VQA", str(root), str(ann))
            ann.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError): load_samples("LRS-VQA", str(root), str(ann), strict=False)

    def test_declared_dimensions_are_not_inferred_from_answer(self):
        self.assertEqual(declared_dimensions("Image resolution: 10000 x 10000. Bounding box: [1,2,3,4]."), [10000, 10000])
        self.assertIsNone(declared_dimensions("How many buildings?"))

    def test_xlrs_export_chronology_and_safe_source_paths(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("early.png", "late.png"):
                Image.new("RGB", (8, 6)).save(root / name)
            row = {"question_id": TEMPORAL_TASK + "::0", "task": TEMPORAL_TASK,
                   "question": "How many changes?", "ground_truth": "B",
                   "options": ["(A) 0", "(B) 1", "(C) 2", "(D) 3"],
                   "sources": [{"path": "late.png", "year": 2012}, {"path": "early.png", "year": 2006}]}
            ann = root / "export.jsonl"; ann.write_text(json.dumps(row) + "\n")
            loaded = load_samples("XLRS-Bench-Lite", str(root), str(ann), strict=False)[0]
            self.assertEqual([s["year"] for s in loaded.sources], [2006, 2012])
            self.assertEqual(loaded.subset, "Spatiotemporal Reasoning")
            row["sources"][0]["path"] = "../late.png"
            ann.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError): load_samples("XLRS-Bench-Lite", str(root), str(ann), strict=False)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "optional Arrow dependency unavailable")
    def test_native_arrow_image_refs_and_headers(self):
        import pyarrow as pa
        import pyarrow.ipc as ipc
        from PIL import Image
        encoded = io.BytesIO(); Image.new("RGB", (12, 8)).save(encoded, format="JPEG")
        row = {"path": "sample.png", "index": 0, "question": "Is it moving?",
               "multi-choice options": ["(A) Yes", "(B) No"], "answer": "B",
               "category": "Object properties/Object motion state", "l2-category": "default",
               "image": [{"path": "sample.jpg", "bytes": encoded.getvalue()}]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / "data-00000-of-00001.arrow"; table = pa.Table.from_pylist([row])
            with pa.OSFile(str(path), "wb") as stream, ipc.new_stream(stream, table.schema) as writer:
                writer.write_table(table)
            loaded = load_samples("XLRS-Bench-Lite", str(root), str(root), strict=False)[0]
            self.assertEqual(loaded.question_id, row["category"] + "::0")
            source = loaded.sources[0]
            self.assertEqual((source["width"], source["height"], source["row"], source["image_ordinal"]), (12, 8, 0, 0))
            self.assertEqual(source["shard_path"], str(path))


if __name__ == "__main__":
    unittest.main()
