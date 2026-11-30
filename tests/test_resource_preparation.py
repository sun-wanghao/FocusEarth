"""Model and dataset preparation tests."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
from scripts import download_models as dm
import json
import tarfile
from scripts import prepare_data as prep


class Response(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(content))}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_http_range_resume(self):
        path = self.root / "model.part"
        path.write_bytes(b"abc")
        response = Response(b"def", 206, {"Content-Length": "3", "Content-Range": "bytes 3-5/6"})
        with patch.object(dm.urllib.request, "urlopen", return_value=response) as call:
            dm.download("https://example.org/model", path)
        self.assertEqual(call.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(path.read_bytes(), b"abcdef")

    def test_http_range_ignored_restarts(self):
        path = self.root / "model.part"
        path.write_bytes(b"abc")
        with patch.object(dm.urllib.request, "urlopen", return_value=Response(b"abcdef")):
            dm.download("https://example.org/model", path)
        self.assertEqual(path.read_bytes(), b"abcdef")

    def test_wrong_range_preserves_partial(self):
        path = self.root / "model.part"
        path.write_bytes(b"abc")
        response = Response(b"ef", 206, {"Content-Range": "bytes 4-5/6"})
        with patch.object(dm.urllib.request, "urlopen", return_value=response):
            with self.assertRaises(OSError):
                dm.download("https://example.org/model", path)
        self.assertEqual(path.read_bytes(), b"abc")

    def test_short_download_preserves_partial(self):
        path = self.root / "model.part"
        with patch.object(dm.urllib.request, "urlopen", return_value=Response(b"abc", headers={"Content-Length": "6"})):
            with self.assertRaises(OSError):
                dm.download("https://example.org/model", path)
        self.assertEqual(path.read_bytes(), b"abc")

    def test_encoder_publish_and_skip(self):
        path = self.root / "clip.pt"
        content = b"checkpoint"
        with patch.dict(dm.CHECKPOINT_HASHES, {"CLIP": hashlib.sha256(content).hexdigest()}):
            with patch.object(dm.urllib.request, "urlopen", return_value=Response(content)) as call:
                dm.prepare_encoder("CLIP", path)
                dm.prepare_encoder("CLIP", path)
                dm.prepare_encoder("CLIP", path, check_only=True)
                self.assertEqual(call.call_count, 1)
        self.assertEqual(path.read_bytes(), content)
        self.assertFalse(path.with_name("clip.pt.part").exists())

    def test_bad_encoder_not_published_or_overwritten(self):
        path = self.root / "clip.pt"
        with patch.object(dm.urllib.request, "urlopen", return_value=Response(b"bad")):
            with self.assertRaises(ValueError):
                dm.prepare_encoder("CLIP", path)
        self.assertFalse(path.exists())
        path.write_bytes(b"existing")
        with patch.object(dm.urllib.request, "urlopen") as call:
            with self.assertRaises(ValueError):
                dm.prepare_encoder("CLIP", path)
            call.assert_not_called()
        self.assertEqual(path.read_bytes(), b"existing")

    def test_skyclip_stream_only_target(self):
        archive = self.root / "SkyCLIP_ViT_B32_top50pct.zip"
        path = self.root / "epoch_20.pt"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("checkpoints/epoch_20.pt", b"target")
            z.writestr("../../unexpected", b"other")
        with patch.dict(dm.CHECKPOINT_HASHES, {"SkyCLIP-50": hashlib.sha256(b"target").hexdigest()}):
            dm.prepare_encoder("SkyCLIP-50", path)
        self.assertEqual(path.read_bytes(), b"target")
        self.assertEqual(set(p.name for p in self.root.iterdir()), {archive.name, path.name})

    def test_skyclip_ambiguous_epoch_rejected(self):
        archive = self.root / "sky.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("a/epoch_20.pt", b"a")
            z.writestr("b/epoch_20.pt", b"b")
        with self.assertRaises(ValueError):
            dm.extract_skyclip(archive, self.root / "partial")

    def fake_hub(self):
        names = ["config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                 "model.safetensors.index.json", "model-00001-of-00001.safetensors"]
        content = {name: name.encode() for name in names}
        siblings = []
        for name, data in content.items():
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".safetensors") else None
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            siblings.append(SimpleNamespace(rfilename=name, size=len(data), lfs=lfs, blob_id=blob))
        info = SimpleNamespace(sha=dm.MODEL_REVISION, siblings=siblings)
        calls = []
        def snapshot_download(**kwargs):
            calls.append(kwargs)
            for name in kwargs["allow_patterns"]:
                (Path(kwargs["local_dir"]) / name).write_bytes(content[name])
        module = SimpleNamespace(HfApi=lambda: SimpleNamespace(model_info=lambda *a, **k: info),
                                 snapshot_download=snapshot_download)
        return module, calls, content, info

    def test_qwen_pinned_download_resume_and_verify(self):
        module, calls, content, _ = self.fake_hub()
        (self.root / "config.json").write_bytes(content["config.json"])
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            dm.prepare_qwen(self.root)
            dm.prepare_qwen(self.root, check_only=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["revision"], dm.MODEL_REVISION)
        self.assertNotIn("config.json", calls[0]["allow_patterns"])

    def test_qwen_rejects_bad_version_and_bad_content(self):
        module, calls, content, info = self.fake_hub()
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            info.sha = "wrong"
            with self.assertRaises(ValueError):
                dm.prepare_qwen(self.root)
            info.sha = dm.MODEL_REVISION
            (self.root / "config.json").write_bytes(b"x" * len(content["config.json"]))
            with self.assertRaises(ValueError):
                dm.prepare_qwen(self.root)
        self.assertFalse(calls)

    def test_qwen_rejects_extra_files_and_missing_check_only(self):
        module, calls, _, _ = self.fake_hub()
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            with self.assertRaises(ValueError):
                dm.prepare_qwen(self.root, check_only=True)
            (self.root / "pytorch_model.bin").write_bytes(b"unexpected")
            with self.assertRaises(ValueError):
                dm.prepare_qwen(self.root)
        self.assertFalse(calls)


class PrepareDataTests(unittest.TestCase):
    def test_pinned_file_selection(self):
        for key, annotation, parts in (
            ('mme_realworld_rs', 'MME_RealWorld.json', [f'remote_sensing.tar.gz.part_a{c}' for c in 'abcdefghijkl']),
            ('lrs_vqa', 'LRS_VQA_merged.jsonl', [f'LRS_VQA.7z.{i:03d}' for i in range(1,14)]),
            ('lrs_gro', 'data/test-00000-of-00001.jsonl.jsonl', [f'images.tar.part-a{c}' for c in 'abcdefghijklmn']),
            ('xlrs_bench_lite', None, [f'train/data-{i:05d}-of-00074.arrow' for i in range(74)]),
        ):
            with self.subTest(key=key):
                names = ([annotation] if annotation else []) + parts + ['README.md']
                self.assertEqual(prep.selected_files(key, names), (annotation, parts))
                with self.assertRaises(ValueError):
                    prep.selected_files(key, [n for n in names if n != parts[-1]])
        with self.assertRaises(ValueError):
            prep.selected_files('lrs_gro', ['data/test.jsonl','data/test-00000.jsonl'])

    def test_file_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'blob'
            p.write_bytes(b'abc')
            for lfs, blob in ((SimpleNamespace(sha256=hashlib.sha256(b'abc').hexdigest()), None),
                              (None, hashlib.sha1(b'blob 3\0abc').hexdigest())):
                meta = SimpleNamespace(size=3, lfs=lfs, blob_id=blob)
                prep.verify_file(p, meta)
                p.write_bytes(b'abd')
                with self.assertRaises(ValueError): prep.verify_file(p, meta)
                p.write_bytes(b'abc')

    def test_split_tar_and_gzip(self):
        for mode in ('w', 'w:gz'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); data = io.BytesIO()
                with tarfile.open(fileobj=data, mode=mode) as archive:
                    info = tarfile.TarInfo('remote_sensing/a.png'); info.size = 3
                    archive.addfile(info, io.BytesIO(b'abc'))
                raw = data.getvalue(); parts = []
                for i, block in enumerate((raw[:17], raw[17:80], raw[80:])):
                    p = root / str(i); p.write_bytes(block); parts.append(p)
                out = root / 'out'; out.mkdir()
                prep.extract_tar(parts, out)
                self.assertEqual((out/'remote_sensing/a.png').read_bytes(), b'abc')

    def test_tar_rejects_traversal_links_and_duplicate(self):
        for name, type_, repeat in (('../escape', tarfile.REGTYPE, False), ('link', tarfile.SYMTYPE, False), ('a', tarfile.REGTYPE, True)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); p=root/'a.tar'; out=root/'out'; out.mkdir()
                with tarfile.open(p, 'w') as archive:
                    item=tarfile.TarInfo(name); item.type=type_; item.linkname='../escape'
                    archive.addfile(item, io.BytesIO(b''))
                    if repeat: archive.addfile(item, io.BytesIO(b''))
                with self.assertRaises((ValueError, FileExistsError)): prep.extract_tar([p], out)
                self.assertFalse((root/'escape').exists())

    def test_unique_image_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); refs={Path('nested/a.tif'),Path('b.tif')}
            for r in refs:
                p=root/'images'/r; p.parent.mkdir(parents=True,exist_ok=True); p.touch()
            self.assertEqual(prep.find_image_root(root,refs),root/'images')
            for r in refs:
                p=root/'copy'/r; p.parent.mkdir(parents=True,exist_ok=True); p.touch()
            with self.assertRaises(ValueError): prep.find_image_root(root,refs)

    def test_7z_listing_validation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(prep,'seven_zip',return_value='7z'), patch.object(prep.subprocess,'run') as run:
            root=Path(tmp); run.return_value.stdout='Path = ../outside\nSize = 3\n'
            with self.assertRaises(ValueError): prep.extract_7z([root/'part.001'],root)
            self.assertEqual(run.call_count,1)
            run.reset_mock(); run.return_value.stdout='Path = image/a.tif\nSize = 3\nAttributes = A\n'
            prep.extract_7z([root/'part.001'],root)
            self.assertEqual(run.call_count,2)

    def test_prepare_transaction_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'original.json'; source.write_text(json.dumps([{'Subtask':'Remote Sensing','Image':'remote_sensing/a.png'}]))
            archive=root/'split.tar'
            with tarfile.open(archive,'w') as tar:
                info=tarfile.TarInfo('wrapper/remote_sensing/a.png'); info.size=3
                tar.addfile(info,io.BytesIO(b'abc'))
            data=root/'data'; target=data/'MME-RealWorld-RS'
            with patch.object(prep,'download_resources',return_value=(source,[archive])) as download, patch.object(prep,'validate',side_effect=ValueError('wrong population')):
                with self.assertRaises(ValueError): prep.prepare('mme_realworld_rs',data)
                self.assertFalse(target.exists())
                self.assertEqual(download.call_count,1)
            with patch.object(prep,'download_resources',return_value=(source,[archive])) as download, patch.object(prep,'validate'):
                prep.prepare('mme_realworld_rs',data)
                self.assertEqual((target/'remote_sensing/a.png').read_bytes(),b'abc')
                self.assertEqual((target/'MME_RealWorld.json').read_bytes(),source.read_bytes())
                prep.prepare('mme_realworld_rs',data)
                self.assertEqual(download.call_count,1)

    def test_offline_check_missing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(prep,'download_resources') as download:
            with self.assertRaises(FileNotFoundError): prep.prepare('xlrs_bench_lite',Path(tmp),True)
            download.assert_not_called()

    def test_hub_download_selection_and_reuse(self):
        import huggingface_hub as hub
        key='xlrs_bench_lite'; names=[f'train/data-{i:05d}-of-00074.arrow' for i in range(74)]
        meta=[SimpleNamespace(rfilename=n,size=3,lfs=SimpleNamespace(sha256=hashlib.sha256(b'abc').hexdigest()),blob_id=None) for n in names]
        info=SimpleNamespace(sha=prep.SOURCES[key][2],siblings=meta)
        with tempfile.TemporaryDirectory() as tmp, patch.object(hub,'HfApi') as api, patch.object(hub,'hf_hub_download') as download:
            cache=Path(tmp); api.return_value.dataset_info.return_value=info
            def fetch(repo,filename,**kwargs):
                p=cache/filename; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b'abc'); return str(p)
            download.side_effect=fetch
            _,parts=prep.download_resources(key,cache)
            self.assertEqual(len(parts),74); self.assertEqual(download.call_count,74)
            prep.download_resources(key,cache); self.assertEqual(download.call_count,74)
            parts[0].write_bytes(b'abd')
            with self.assertRaises(ValueError): prep.download_resources(key,cache)
            self.assertEqual(download.call_count,74)


if __name__ == "__main__":
    unittest.main()
