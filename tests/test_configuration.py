"""Tests for configuration, resource validation, and benchmark commands."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from focusearth.configuration import configuration_for_manifest, load_configuration
from focusearth.models.image_text_encoders import MODEL_ORDER
from focusearth.io_utils import check_output_path, check_qwen_files, prediction_status
from focusearth.pipeline import visual_placements, visual_plan, placements_and_plan
from focusearth.visual_representation.feature_mapping import protected_cell_indices
from focusearth.visual_representation.region_protected_compression import (
    unprotected_components,
    build_mapping_plan,
)
from focusearth.visual_representation.token_budget import compute_budget
from focusearth.evaluation.benchmarks import Sample


ROOT = Path(__file__).resolve().parents[1]


def fixture_configuration() -> dict:
    configuration = yaml.safe_load((ROOT / "configs/mme_realworld_rs.yaml").read_text())
    configuration["dataset"].update(root="dataset", annotations="annotations.json")
    configuration["answer_model"]["checkpoint"] = "models/qwen"
    configuration["output"]["directory"] = "outputs/mme"
    configuration["scoring_encoders"]["checkpoints"] = {
        name: f"models/{name}.pt" for name in MODEL_ORDER
    }
    return configuration


def load_entry_point():
    spec = importlib.util.spec_from_file_location(
        "mme_command", ROOT / "scripts/eval_mme_realworld_rs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ConfigurationTests(unittest.TestCase):
    def test_external_paths_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "configuration.yaml"
            path.write_text(yaml.safe_dump(fixture_configuration()))
            loaded = load_configuration(
                path, data_root="other_dataset", output_dir="other_output"
            )
            self.assertEqual(loaded["dataset"]["root"], "other_dataset")
            self.assertEqual(loaded["output"]["directory"], "other_output")
            recorded = configuration_for_manifest(loaded)
            self.assertEqual(recorded["answer_model"]["checkpoint"], "qwen")
            self.assertEqual(
                recorded["scoring_encoders"]["checkpoints"]["CLIP"], "CLIP.pt"
            )
            self.assertEqual(loaded["answer_model"]["checkpoint"], "models/qwen")

    def test_method_settings_and_unknown_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "configuration.yaml"
            for group, key, value in (
                ("visual_representation", "rho", 0.6),
                ("generation", "max_new_tokens", 65),
                ("region_selection", "unused_setting", True),
            ):
                configuration = deepcopy(fixture_configuration())
                configuration[group][key] = value
                path.write_text(yaml.safe_dump(configuration))
                with self.subTest(group=group, key=key), self.assertRaises(ValueError):
                    load_configuration(path)

    def test_documented_cli_and_output_artifacts(self):
        command = load_entry_point()
        parser = command.build_argument_parser()
        arguments = parser.parse_args(
            [
                "--config",
                "configuration.yaml",
                "--data-root",
                "dataset",
                "--output-dir",
                "outputs/mme",
            ]
        )
        self.assertEqual(arguments.data_root, "dataset")
        sample = SimpleNamespace(
            question_id="synthetic",
            category="color",
            question="Which color?",
            ground_truth="B",
        )

        class EncoderStub:
            def __init__(self, *args, **kwargs):
                self.checkpoint_hashes = {
                    name: "synthetic_hash" for name in MODEL_ORDER
                }

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            configuration = fixture_configuration()
            configuration["output"]["directory"] = str(output)
            path = Path(directory) / "configuration.yaml"
            path.write_text(yaml.safe_dump(configuration))
            raw = "Evidence: A blue roof.\nFinal answer: B"
            prediction = {
                "question_id": sample.question_id,
                "category": sample.category,
                "question": sample.question,
                "ground_truth": "B",
                "raw_response": raw,
            }
            with patch.object(
                command, "load_mme_dataset", return_value=[sample]
            ), patch.object(command, "check_inference_resources"), patch.object(command, "ImageTextEncoders", EncoderStub), patch.object(
                command, "file_sha256", return_value="synthetic_hash"
            ), patch.object(
                command, "prioritize_sample", return_value={}
            ), patch.object(
                command, "load_qwen3_vl", return_value=(object(), object())
            ), patch.object(
                command,
                "answer_prioritized_sample",
                return_value=(prediction, {"question_id": "synthetic"}),
            ), patch.dict(
                sys.modules,
                {
                    "torch": SimpleNamespace(
                        cuda=SimpleNamespace(is_available=lambda: False)
                    )
                },
            ):
                self.assertEqual(command.main(["--config", str(path)]), 0)
            self.assertEqual(
                {p.name for p in output.iterdir()},
                {
                    "predictions.jsonl",
                    "traces.jsonl",
                    "results.json",
                    "run_manifest.json",
                },
            )
            manifest = json.loads((output / "run_manifest.json").read_text())
            self.assertEqual(
                manifest["scoring_models"]["CLIP"]["sha256"], "synthetic_hash"
            )
            self.assertEqual(manifest["generation"]["max_new_tokens"], 64)
            self.assertEqual(manifest["question_count"], 1)
            from focusearth.evaluation.mme_metrics import PARSER_PROTOCOL
            self.assertEqual(manifest["evaluator_identity"], PARSER_PROTOCOL)
            result = json.loads((output / "results.json").read_text())
            self.assertEqual(result["parser_protocol"], PARSER_PROTOCOL)
            self.assertEqual(result["correct"], 1)
            with self.assertRaises(FileExistsError):
                command.main(["--config", str(path)])


class ResourceTests(unittest.TestCase):

    def test_qwen_missing_and_complete_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                check_qwen_files(root)
            for name in (
                'config.json',
                'tokenizer.json',
                'tokenizer_config.json',
                'preprocessor_config.json',
            ):
                (root / name).write_text('{}')
            index = root / 'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map': {'w': 'part.safetensors'}}))
            with self.assertRaises(FileNotFoundError):
                check_qwen_files(root)
            (root / 'part.safetensors').write_bytes(b'fixture')
            check_qwen_files(root)
            index.write_text(json.dumps({'weight_map': {'w': '../part.safetensors'}}))
            with self.assertRaises(ValueError):
                check_qwen_files(root)

    def test_output_precheck_has_no_side_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'new' / 'run'
            check_output_path(path)
            self.assertFalse(path.parent.exists())
            path.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                check_output_path(path)

    def test_execution_status_not_accuracy(self):
        self.assertEqual(
            prediction_status([{'status': 'OK', 'correct': False}], 1)['state'],
            'COMPLETE',
        )
        self.assertEqual(
            prediction_status([{'status': 'OK'}, {'status': 'ERROR'}], 2)['state'],
            'PARTIAL',
        )
        self.assertEqual(prediction_status([{'status': 'ERROR'}], 1)['state'], 'FAILED')
        with self.assertRaises(RuntimeError):
            prediction_status([], 1)

    def test_shared_plan_matches_original_operations(self):
        grid = [1, 38, 38]
        size = [608, 608]
        box = [208, 208, 400, 400]
        prepared = {
            'source_size': size,
            'regions': [dict(id='R1', row=0, col=0, bbox=box)],
            'geometry': {
                'reference_canvas': size,
                'spatially_aligned_canvas': size,
                'spatially_aligned_region_boxes': [box],
                'canvas_processor_geometry': {'image_grid_thw': grid},
            },
        }
        expected = [dict(support_id='R1', source_box=box, canvas_box=box, row=0, col=0)]
        protected, audit = protected_cell_indices(expected, size, grid)
        budget = compute_budget(
            source_size=size,
            base_canvas_size=size,
            canvas_size=size,
            image_grid_thw=grid,
            protected_indices=protected,
            outside_component_count=len(unprotected_components(19, 19, set(protected))),
        )
        self.assertTrue(budget['valid'])
        plan = build_mapping_plan(19, 19, protected, budget['retained_token_budget'])
        self.assertEqual(visual_placements(prepared), expected)
        self.assertEqual(visual_plan(prepared, expected, grid), (protected, audit, budget, plan))
        placements, actual, trace = placements_and_plan(prepared, grid)
        self.assertEqual((placements, actual), (expected, plan))
        self.assertEqual(trace['token_budget'], budget)
        with self.assertRaises(ValueError):
            placements_and_plan(prepared, [1, 36, 38])

    def test_inference_precheck_does_not_create_output(self):
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            'preflight_cli',
            root / 'focusearth/evaluation/runner.py',
        )
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'new' / 'run'
            with (
                patch.object(cli, 'check_inference_resources',
                             side_effect=FileNotFoundError('missing Qwen')),
                patch.object(cli, 'load_samples') as loader,
            ):
                with self.assertRaises(FileNotFoundError):
                    cli.main([
                        '--config',
                        str(root / 'configs/mme_realworld_rs.yaml'),
                        '--output-dir',
                        str(output),
                    ])
            loader.assert_not_called()
            self.assertFalse(output.parent.exists())


spec = importlib.util.spec_from_file_location(
    'unified_cli', ROOT / 'focusearth/evaluation/runner.py'
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class UnifiedCLITests(unittest.TestCase):

    def test_score_only_recomputes_and_never_imports_inference(self):
        sample = Sample('q', 'Is it there?', (), 'yes', 'reasoning', 'FAIR')
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            pred = base / 'raw.jsonl'
            pred.write_text(json.dumps({'question_id': 'q', 'raw_response': 'no', 'status': 'OK', 'correct': True}) + '\n')
            with (
                patch.object(cli, 'load_samples', return_value=[sample]),
                patch('focusearth.models.qwen3_vl.load_qwen3_vl',
                      side_effect=AssertionError('no model loading')),
            ):
                rc = cli.main([
                    '--config',
                    str(ROOT / 'configs/lrs_vqa.yaml'),
                    '--mode',
                    'score',
                    '--predictions',
                    str(pred),
                    '--output-dir',
                    str(base / 'score'),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads((base / 'score/results.json').read_text())['correct'], 0)
            manifest = json.loads((base / 'score/run_manifest.json').read_text())
            self.assertEqual(manifest['physical_model_forward'], 'NOT_RUN')
            self.assertFalse((base / 'score/predictions.jsonl').exists())
            self.assertEqual(json.loads(pred.read_text())['correct'], True)

    def test_mme_score_only_uses_structured_priority_and_records_protocol(self):
        from focusearth.evaluation.mme_metrics import PARSER_PROTOCOL
        samples = [Sample('q', 'Which color?', (), 'A', 'color', '', metadata={'options': ['(A) Red', '(B) Blue', '(C) White', '(D) Black', '(E) Green']})]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            pred = base / 'raw.jsonl'
            pred.write_text(json.dumps({'question_id': 'q', 'raw_response': '<answer>A</answer>\nFinal answer: B', 'status': 'OK'}) + '\n')
            with patch.object(cli, 'load_samples', return_value=samples):
                rc = cli.main([
                    '--config',
                    str(ROOT / 'configs/mme_realworld_rs.yaml'),
                    '--mode',
                    'score',
                    '--predictions',
                    str(pred),
                    '--output-dir',
                    str(base / 'score'),
                ])
            self.assertEqual(rc, 0)
            result = json.loads((base / 'score/results.json').read_text())
            self.assertEqual(result['correct'], 1)
            self.assertEqual(result['parser_protocol'], PARSER_PROTOCOL)
            manifest = json.loads((base / 'score/run_manifest.json').read_text())
            self.assertEqual(manifest['evaluator_identity'], PARSER_PROTOCOL)

    def test_roi_declared_coordinate_and_route_failure(self):
        from focusearth.evaluation.xlrs_bench_lite import route
        source = {'ordinal': 1, 'sha256': 'a' * 64, 'width_height': [1000, 800]}
        valid = route('Image resolution: 1000x800. Bounding box: [100,100,200,200]', [source])[0]
        self.assertEqual(valid['route'], 'DIRECT_QUESTION_ROI')
        self.assertEqual(valid['mapped_box'], [100, 100, 200, 200])
        mismatch = route('Image resolution: 1200x900. Bounding box: [100,100,200,200]', [source])[0]
        self.assertEqual(mismatch['reason'], 'MISMATCH_TRANSFORM_UNRESOLVED')
        with self.assertRaises(ValueError):
            route('Question?', [{**source, 'ordinal': 2}])


class DedicatedCommandTests(unittest.TestCase):

    def test_dedicated_commands_use_default_config_and_score_saved_predictions(self):
        from focusearth.evaluation import runner
        from focusearth.evaluation import lrs_gro
        cases = [
            ('mme_realworld_rs', Sample('q', 'Color?', (), 'A', 'color', metadata={'options': [f'({c}) value' for c in 'ABCDE']}), 'A'),
            ('lrs_vqa', Sample('q', 'Question?', (), 'yes', 'count', 'FAIR'), 'yes'),
            ('lrs_gro', Sample('q', 'Question?', (), 'bridge', 'count', 'global'), 'bridge'),
            ('xlrs_bench_lite', Sample('q', 'Question?', (), 'A', 'Counting', task='Counting/Overall counting', metadata={'options': ['(A) 1', '(B) 2', '(C) 3', '(D) 4'], 'multiple': False}), 'A'),
        ]
        for key, sample, raw in cases:
            with self.subTest(benchmark=key), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                pred = root / 'raw.jsonl'
                pred.write_text(json.dumps({'question_id': 'q', 'raw_response': raw, 'status': 'OK'}) + '\n')
                spec = importlib.util.spec_from_file_location(key, ROOT / f'scripts/eval_{key}.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                with (
                    patch.object(runner, 'load_samples', return_value=[sample]),
                    patch.object(lrs_gro, '_wordnet_resources',
                                 return_value=(SimpleNamespace(get_version=lambda: '3.0'), None)),
                    patch('focusearth.models.qwen3_vl.load_qwen3_vl',
                          side_effect=AssertionError('no model loading')),
                ):
                    self.assertEqual(
                        module.main(['--mode', 'score', '--predictions', str(pred), '--output-dir', str(root / 'score')]),
                        0,
                    )
                self.assertEqual(
                    json.loads((root / 'score/results.json').read_text())['correct'],
                    1,
                )

    def test_named_entry_rejects_wrong_benchmark_config(self):
        from focusearth.evaluation import runner
        spec = importlib.util.spec_from_file_location('lrs_vqa', ROOT / 'scripts/eval_lrs_vqa.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(runner, 'check_inference_resources') as check, self.assertRaises(SystemExit) as error:
            module.main(['--config', str(ROOT / 'configs/lrs_gro.yaml')])
        self.assertEqual(error.exception.code, 2)
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
