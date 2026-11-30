"""Model interfaces and single-/multi-image integration tests."""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
import yaml

from focusearth import pipeline
from focusearth.configuration import load_configuration_multi
from focusearth.evaluation.benchmarks import Sample
from focusearth.models import qwen3_vl_multi_image as multi
from focusearth.models.qwen3_vl import build_processor_batch, generate_answer
from focusearth.region_prioritization.encoder_scoring import cosine_scores
from focusearth.visual_representation.region_protected_compression import (
    build_mapping_plan,
)



class FakeProcessor:
    image_token = "<|image_pad|>"

    class Tokenizer:
        @staticmethod
        def convert_tokens_to_ids(token):
            return 77

    tokenizer = Tokenizer()

    def apply_chat_template(self, message, **kwargs):
        assert message[0]["content"][0]["type"] == "image"
        assert message[0]["content"][1]["type"] == "text"
        return "rendered user image and prompt"

    def __call__(self, **kwargs):
        import torch

        return {
            "input_ids": torch.tensor([[1] + [77] * 16 + [2]]),
            "attention_mask": torch.ones((1, 18), dtype=torch.long),
            "pixel_values": torch.zeros((1, 3, 256, 256)),
            "image_grid_thw": torch.tensor([[1, 8, 8]]),
        }

    def batch_decode(self, outputs, **kwargs):
        assert kwargs == {
            "skip_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        }
        return ["A"]


class FakeModel:
    def __init__(self):
        import torch

        self.model = SimpleNamespace(
            get_image_features=lambda *a, **k: None,
            get_rope_index=lambda *a, **k: None,
            rope_deltas=None,
        )
        self._parameter = torch.zeros(1)

    def parameters(self):
        return iter([self._parameter])

    def generate(self, input_ids, **kwargs):
        import torch

        generation = {
            key: kwargs.pop(key)
            for key in ("do_sample", "temperature", "max_new_tokens", "use_cache")
        }
        assert generation == {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": 64,
            "use_cache": True,
        }
        assert (
            "attention_mask" in kwargs
            and "pixel_values" in kwargs
            and "image_grid_thw" in kwargs
        )
        return torch.cat(
            (input_ids, torch.tensor([[3]], device=input_ids.device)), dim=1
        )


class ModelInterfaceTests(unittest.TestCase):
    def test_encoder_einsum_shape_and_values(self):
        image = np.ones((36, 5, 512), dtype=np.float32)
        text = np.ones((2, 512), dtype=np.float32)
        scores = cosine_scores(image, text)
        self.assertEqual(scores.shape, (2, 5, 36))
        np.testing.assert_array_equal(
            scores, np.full((2, 5, 36), 512, dtype=np.float32)
        )

    def test_processor_grid_and_generation_placeholder_contract(self):
        import torch

        processor = FakeProcessor()
        image = Image.new("RGB", (256, 256), "white")
        batch, grid = build_processor_batch(processor, image, "choose A")
        self.assertEqual(grid, [1, 8, 8])
        plan = build_mapping_plan(4, 4, [5], 8)
        self.assertTrue(plan["valid"], plan.get("failure"))
        answer, trace = generate_answer(FakeModel(), processor, batch, plan)
        self.assertEqual(answer, "A")
        self.assertEqual(trace["rendered_input_length"], 10)
        self.assertEqual(trace["generated_sequence_length"], 11)


ROOT = Path(__file__).resolve().parents[1]


def temporal_fixture():
    plans = (build_mapping_plan(2, 3, [0, 5], 4), build_mapping_plan(3, 4, [1, 10], 6))
    assert all((p['valid'] for p in plans))
    sample = Sample('temporal', 'How many changes?', ({'year': 2006}, {'year': 2012}), 'A')
    prepared = [
        {
            'source_route': 'EMEF_V1',
            'source_identity': {'sha256': c * 64},
            'carrier_sha256': c * 64,
        }
        for c in ('a', 'b')
    ]
    bindings, request = pipeline.temporal_bindings(sample, prepared, plans)
    ids = torch.tensor([[10, 90] + [77] * 6 + [91, 11, 90] + [77] * 12 + [91, 12]])
    batch = {
        'input_ids': ids,
        'attention_mask': torch.ones_like(ids),
        'pixel_values': torch.arange(72 * 2, dtype=torch.float32).reshape(72, 2),
        'image_grid_thw': torch.tensor([[1, 4, 6], [1, 6, 8]]),
    }
    return (sample, plans, bindings, request, batch)


class ConfigurationAndPipelineTests(unittest.TestCase):

    def test_four_configs_preserve_core_and_benchmark_generation(self):
        specs = [
            ('mme_realworld_rs', 'MME-RealWorld-RS', 3738),
            ('lrs_vqa', 'LRS-VQA', 7333),
            ('lrs_gro', 'LRS-GRO', 9734),
            ('xlrs_bench_lite', 'XLRS-Bench-Lite', 3080),
        ]
        for filename, name, count in specs:
            with self.subTest(benchmark=name):
                path = ROOT / 'configs' / (filename + '.yaml')
                config = load_configuration_multi(path)
                self.assertEqual(
                    (config['dataset']['name'], config['dataset']['question_count']),
                    (name, count),
                )
                self.assertEqual(
                    config['generation'],
                    {
                        'do_sample': False,
                        'temperature': 0.0,
                        'max_new_tokens': 64,
                        'use_cache': True,
                    },
                )
                self.assertEqual(config['region_selection']['region_count'], 6)
                altered = yaml.safe_load(path.read_text())
                altered['generation']['max_new_tokens'] = 128
                with tempfile.TemporaryDirectory() as temp:
                    changed = Path(temp) / 'bad.yaml'
                    changed.write_text(yaml.safe_dump(altered))
                    with self.assertRaises(ValueError):
                        load_configuration_multi(changed)

    def test_load_source_rgb_and_declared_dimension_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'rgba.png'
            Image.new('RGBA', (12, 8), (10, 20, 30, 90)).save(path)
            with pipeline.load_source({'path': str(path), 'width': 12, 'height': 8}) as loaded:
                self.assertEqual(
                    (loaded.mode, loaded.size, loaded.getpixel((0, 0))),
                    ('RGB', (12, 8), (10, 20, 30)),
                )
            with self.assertRaises(ValueError):
                pipeline.load_source({'path': str(path), 'width': 11, 'height': 8})

    def test_direct_roi_bypasses_queries_and_all_scorer_work(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'source.png'
            Image.new('RGB', (20, 12), 'red').save(path)
            sample = Sample('roi', 'Bounding box: [1, 2, 5, 6]', ({'path': str(path)},), 'SECRET')
            scorer = Mock()
            decision = {'route': 'DIRECT_QUESTION_ROI', 'expanded_box': [0, 0, 12, 12]}
            with (
                patch.object(Image, 'MAX_IMAGE_PIXELS', Image.MAX_IMAGE_PIXELS),
                patch.object(pipeline, 'route', return_value=[decision]) as router,
                patch.object(pipeline, 'construct_roles') as queries,
                patch.object(pipeline, 'prioritize_sample') as retrieve,
                patch.object(pipeline, 'spatially_aligned_canvas_geometry', return_value={'synthetic': True}),
            ):
                prepared = pipeline.prepare_sample(sample, 'XLRS-Bench-Lite', scorer)
            queries.assert_not_called()
            retrieve.assert_not_called()
            scorer.score.assert_not_called()
            self.assertEqual(router.call_args.args[0], sample.question)
            self.assertNotIn('SECRET', repr(router.call_args))
            self.assertEqual(prepared[0]['regions'][0]['bbox'], decision['expanded_box'])
            self.assertEqual(prepared[0]['source_route'], 'DIRECT_QUESTION_ROI')

    def test_question_guided_temporal_retrieval_uses_each_source_and_shared_queries(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / 'early.png', Path(temp) / 'late.png']
            for p, size in zip(paths, [(12, 8), (8, 16)]):
                Image.new('RGB', size, 'green').save(p)
            sample = Sample(
                'time',
                'How many changes?',
                tuple(({'path': str(p), 'year': y} for p, y in zip(paths, [2006, 2012]))),
                'A',
            )
            roles = {'roles': [{'text': 'building'}], 'context_trace': {}}
            with (
                patch.object(Image, 'MAX_IMAGE_PIXELS', Image.MAX_IMAGE_PIXELS),
                patch.object(pipeline, 'route', return_value=[{'route': 'EMEF_V1'}, {'route': 'EMEF_V1'}]),
                patch.object(pipeline, 'construct_roles', return_value=roles) as queries,
                patch.object(pipeline, 'prioritize_sample', side_effect=lambda *a, **kw: {'observed_size': kw['source_image'].size}) as retrieval,
            ):
                result = pipeline.prepare_sample(sample, 'XLRS-Bench-Lite', object())
            queries.assert_called_once()
            self.assertEqual(retrieval.call_count, 2)
            self.assertEqual([p['observed_size'] for p in result], [(12, 8), (8, 16)])
            self.assertEqual([p['source_identity']['ordinal'] for p in result], [1, 2])

    def test_answer_generation_does_not_score_or_store_reference_answer(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'source.png'
            Image.new('RGB', (12, 8), 'white').save(path)
            sample = Sample('q', 'Question?', ({'path': str(path)},), 'DO_NOT_LEAK')
            prepared = [{
                'source_identity': {
                    'sha256': hashlib.sha256(bytes([255, 255, 255]) * 12 * 8).hexdigest(),
                },
                'geometry': {
                    'canvas_processor_geometry': {'image_grid_thw': [1, 4, 4]},
                    'spatially_aligned_canvas': [12, 8],
                },
            }]
            with (
                patch.object(pipeline, 'placements_and_plan', return_value=([], {'valid': True}, {})),
                patch.object(pipeline, 'construct_spatially_aligned_image', side_effect=lambda image, size, placements: (image.copy(), {})),
                patch.object(pipeline, 'build_processor_batch', return_value=({}, [1, 4, 4])),
                patch.object(pipeline, 'generate_answer', return_value=('raw invalid response', {})),
                patch('focusearth.evaluation.benchmarks.score_response', side_effect=AssertionError('inference must not score')),
            ):
                prediction, trace = pipeline.answer_sample(
                    sample,
                    'LRS-VQA',
                    prepared,
                    object(),
                    object(),
                )
            self.assertEqual(prediction['raw_response'], 'raw invalid response')
            self.assertNotIn('ground_truth', prediction)
            self.assertNotIn('correct', prediction)
            self.assertNotIn('DO_NOT_LEAK', repr((prediction, trace)))


class TwoImageIntegrationTests(unittest.TestCase):

    def test_ordered_request_has_two_images_and_text_with_distinct_grids(self):
        captured = {}

        class Processor:

            def apply_chat_template(self, messages, **kwargs):
                captured['content'] = messages[0]['content']
                self_colors = [item['image'].getpixel((0, 0)) for item in messages[0]['content'][:2]]
                captured['colors'] = self_colors
                return 'rendered'

            def __call__(self, **kwargs):
                captured['images'] = len(kwargs['images'])
                return {'image_grid_thw': torch.tensor([[1, 4, 6], [1, 6, 8]])}
        with Image.new('RGB', (96, 64), 'red') as early, Image.new('RGB', (64, 128), 'blue') as late:
            _, grids = pipeline.build_processor_batch_multi(
                Processor(),
                [early, late],
                'Temporal question',
            )
        self.assertEqual([v['type'] for v in captured['content']], ['image', 'image', 'text'])
        self.assertEqual(captured['colors'], [(255, 0, 0), (0, 0, 255)])
        self.assertEqual(grids, [[1, 4, 6], [1, 6, 8]])

    def test_rewrite_keeps_pixels_grids_nonvisual_tokens_and_validates_bindings(self):
        _, plans, bindings, request, batch = temporal_fixture()
        original = batch['input_ids'].clone()
        with patch.object(multi, 'check_transformers_version'):
            rewritten, audit = multi.rewrite_processor_batch_two_images(
                batch,
                bindings,
                request,
                image_token_id=77,
                vision_start_token_id=90,
                vision_end_token_id=91,
                video_token_id=78,
            )
            wrong = deepcopy(request)
            wrong['source_image_sha256s'].reverse()
            with self.assertRaises(ValueError):
                multi.rewrite_processor_batch_two_images(
                    batch,
                    bindings,
                    wrong,
                    image_token_id=77,
                    vision_start_token_id=90,
                    vision_end_token_id=91,
                )
        self.assertIs(rewritten['pixel_values'], batch['pixel_values'])
        self.assertIs(rewritten['image_grid_thw'], batch['image_grid_thw'])
        self.assertTrue(torch.equal(batch['input_ids'], original))
        self.assertEqual(
            [x for x in rewritten['input_ids'][0].tolist() if x != 77],
            [x for x in original[0].tolist() if x != 77],
        )
        self.assertEqual(audit['per_image_original_tokens'], [6, 12])
        self.assertEqual(audit['per_image_retained_tokens'], [4, 6])
        self.assertEqual(audit['combined_retained_tokens'], 10)

    def test_sparse_rope_exact_positions_and_generation_delta(self):
        _, plans, bindings, request, batch = temporal_fixture()
        with patch.object(multi, 'check_transformers_version'):
            rewritten, _ = multi.rewrite_processor_batch_two_images(
                batch,
                bindings,
                request,
                image_token_id=77,
                vision_start_token_id=90,
                vision_end_token_id=91,
            )
        positions, delta = multi.build_two_image_rope_index(
            rewritten['input_ids'],
            rewritten['attention_mask'],
            batch['image_grid_thw'],
            plans,
            image_token_id=77,
            vision_start_token_id=90,
            vision_end_token_id=91,
        )
        expected = [[0, 0, 0], [1, 1, 1]]
        cursor = 2
        for ordinal, plan in enumerate(plans):
            start = cursor
            local = [
                [start, start + i // plan['grid'][1], start + i % plan['grid'][1]]
                for i in plan['representative_indices']
            ]
            expected += local
            cursor = max((max(t) for t in local)) + 1
            trailing_text_count = 3 if ordinal == 0 else 2
            expected += [[cursor + j] * 3 for j in range(trailing_text_count)]
            cursor += trailing_text_count
        self.assertTrue(torch.equal(positions, torch.tensor(expected).T.unsqueeze(1)))
        self.assertEqual(delta.item(), max((max(t) for t in expected)) + 1 - len(expected))

    def test_image_local_final_deepstack_protection_and_exception_restoration(self):
        _, plans, bindings, request, batch = temporal_fixture()
        full = torch.cat([
            torch.arange(6 * 4).reshape(6, 4).float(),
            1000 + torch.arange(12 * 4).reshape(12, 4).float(),
        ])
        deep = [full + 10000 * (i + 1) for i in range(3)]

        class Visual:
            dtype = torch.float32

            def __call__(self, pixels, grid_thw):
                return (full, deep)
        old_features = lambda *a, **k: 'old_features'
        old_rope = lambda *a, **k: 'old_rope'
        old_delta = torch.tensor([[9]])
        core = SimpleNamespace(
            config=SimpleNamespace(
                vision_config=SimpleNamespace(spatial_merge_size=2),
                image_token_id=77,
                vision_start_token_id=90,
                vision_end_token_id=91,
                video_token_id=78,
            ),
            visual=Visual(),
            get_image_features=old_features,
            get_rope_index=old_rope,
            rope_deltas=old_delta,
        )
        with patch.object(multi, 'check_transformers_version'):
            with self.assertRaisesRegex(RuntimeError, 'intentional'):
                with multi.TwoImageFocusEarthModelPatch(SimpleNamespace(model=core), bindings, request) as hook:
                    self.assertIsNone(core.rope_deltas)
                    finals, deep_joined = core.get_image_features(
                        batch['pixel_values'],
                        batch['image_grid_thw'],
                    )
                    self.assertEqual([t.shape[0] for t in finals], [4, 6])
                    self.assertEqual([t.shape[0] for t in deep_joined], [10, 10, 10])
                    self.assertLess(finals[0].max().item(), 1000)
                    self.assertGreaterEqual(finals[1].min().item(), 1000)
                    for image_index, plan in enumerate(plans):
                        offset = 0 if image_index == 0 else 6
                        retained_offset = 0 if image_index == 0 else 4
                        for output_index, group in enumerate(plan['output_groups']):
                            reference = full[[offset + i for i in group['members']]].mean(0)
                            self.assertTrue(torch.equal(
                                finals[image_index][output_index],
                                reference,
                            ))
                            if group['kind'] == 'protected_identity':
                                source_index = offset + group['representative']
                                self.assertTrue(torch.equal(
                                    finals[image_index][output_index],
                                    full[source_index],
                                ))
                                for layer in range(3):
                                    self.assertTrue(torch.equal(
                                        deep_joined[layer][retained_offset + output_index],
                                        deep[layer][source_index],
                                    ))
                    self.assertEqual(hook.runtime_evidence['DeepStack_stream_count'], 3)
                    raise RuntimeError('intentional')
        self.assertIs(core.get_image_features, old_features)
        self.assertIs(core.get_rope_index, old_rope)
        self.assertIs(core.rope_deltas, old_delta)


if __name__ == "__main__":
    unittest.main()
