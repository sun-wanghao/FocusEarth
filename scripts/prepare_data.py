#!/usr/bin/env python3
"""Download a pinned official benchmark and validate its native input layout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from focusearth.evaluation.benchmarks import load_samples

# Official dataset repositories and pinned download revisions.
SOURCES = {
    'mme_realworld_rs': ('MME-RealWorld-RS', 'yifanzhang114/MME-RealWorld', 'fe3602f7ddbd4dbf038ebb00eefa1cb5b6327c81'),
    'lrs_vqa': ('LRS-VQA', 'll-13/LRS-VQA', 'f7c0f5f5a28666dddaad5ca2a09b1cec39984d79'),
    'lrs_gro': ('LRS-GRO', 'HappyBug/LRS-GRO', '869acdcdd13eb9b6687871c96101fe431d202dec'),
    'xlrs_bench_lite': ('XLRS-Bench-Lite', 'initiacms/XLRS-Bench-lite', 'e540ee2aa745ce9a83784ae76541ddb7f79f03ac'),
}
LAYOUT = {
    'mme_realworld_rs': ('.', 'MME_RealWorld.json'),
    'lrs_vqa': ('image', 'LRS_VQA_merged.jsonl'),
    'lrs_gro': ('images', 'test.jsonl'),
    'xlrs_bench_lite': ('.', 'train'),
}


def safe_relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe relative path: {name!r}')
    return Path(*path.parts)


def selected_files(key, filenames):
    """Select only the native evaluation resources; reject missing/extra parts."""
    names = set(filenames)
    if key == 'mme_realworld_rs':
        annotation = 'MME_RealWorld.json'
        parts = [f'remote_sensing.tar.gz.part_a{c}' for c in 'abcdefghijkl']
        prefix = 'remote_sensing.tar.gz.part_'
    elif key == 'lrs_vqa':
        annotation = 'LRS_VQA_merged.jsonl'
        parts = [f'LRS_VQA.7z.{i:03d}' for i in range(1, 14)]
        prefix = 'LRS_VQA.7z.'
    elif key == 'lrs_gro':
        # Resolve the sole native test JSONL from the pinned file inventory.
        candidates = sorted(n for n in names if re.fullmatch(r'data/test(?:[-_][^/]*)?\.jsonl(?:\.jsonl)?', n))
        if len(candidates) != 1:
            raise ValueError(f'Expected exactly one LRS-GRO test JSONL; found {candidates}')
        annotation = candidates[0]
        parts = [f'images.tar.part-a{c}' for c in 'abcdefghijklmn']
        prefix = 'images.tar.part-'
    elif key == 'xlrs_bench_lite':
        annotation = None
        parts = [f'train/data-{i:05d}-of-00074.arrow' for i in range(74)]
        prefix = 'train/data-'
    else:
        raise ValueError(key)
    actual = {n for n in names if n.startswith(prefix)}
    if actual != set(parts) or (annotation is not None and annotation not in names):
        raise ValueError(f'Pinned resource inventory mismatch: missing={sorted(set(parts)-actual)}, extra={sorted(actual-set(parts))}, annotation={annotation}')
    return annotation, parts


def verify_file(path, entry):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != entry.size:
        raise ValueError(f'Invalid downloaded file size or type: {path}')
    lfs = entry.lfs
    digest = hashlib.sha256() if lfs is not None else hashlib.sha1(f'blob {entry.size}\0'.encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    expected = lfs.sha256 if lfs is not None else entry.blob_id
    if not expected or digest.hexdigest() != expected:
        raise ValueError(f'Hub content identity mismatch: {path}; move the invalid file aside and retry')


def download_resources(key, cache):
    from huggingface_hub import HfApi, hf_hub_download
    _, repo, revision = SOURCES[key]
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    if info.sha != revision or not info.siblings:
        raise ValueError(f'Cannot establish pinned dataset revision: {repo}@{revision}')
    entries = {e.rfilename: e for e in info.siblings}
    annotation, parts = selected_files(key, entries)
    names = ([annotation] if annotation else []) + parts
    cache.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in names:
        target = cache / safe_relative(name)
        entry = entries[name]
        if entry.size is None or entry.size <= 0:
            raise ValueError(f'Missing or invalid file size metadata: {name}')
        if target.exists() or target.is_symlink():
            verify_file(target, entry)
        else:
            missing.append(name)
    size = sum(entries[n].size for n in missing)
    print(f'{repo}@{revision}: {size:,} bytes to download; extra extraction space is required.', flush=True)
    if shutil.disk_usage(cache).free < size:
        raise OSError(f'Insufficient free space for downloads: {cache}')
    for name in missing:
        print(f'Downloading {name}', flush=True)
        path = Path(hf_hub_download(repo, filename=name, repo_type='dataset', revision=revision, local_dir=cache))
        verify_file(path, entries[name])
        if path.resolve() != (cache / name).resolve():
            raise ValueError(f'Unexpected download path: {path}')
    return (cache / annotation if annotation else None), [cache / n for n in parts]


class JoinedParts:
    """Read split archives sequentially without writing another merged archive."""
    def __init__(self, parts):
        self.parts = iter(parts)
        self.handle = None

    def read(self, size):
        result = bytearray()
        while len(result) < size:
            if self.handle is None:
                path = next(self.parts, None)
                if path is None:
                    break
                self.handle = path.open('rb')
            block = self.handle.read(size - len(result))
            if block:
                result.extend(block)
            else:
                self.close()
        return bytes(result)

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def extract_tar(parts, dest):
    stream = JoinedParts(parts)
    try:
        with tarfile.open(fileobj=stream, mode='r|*') as archive:
            for member in archive:
                target = dest / safe_relative(member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    if shutil.disk_usage(dest).free < member.size:
                        raise OSError('Insufficient extraction space')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, target.open('xb') as output:
                        shutil.copyfileobj(source, output, 8 << 20)
                else:
                    raise ValueError(f'Unsupported tar entry: {member.name}')
    finally:
        stream.close()


def seven_zip():
    binary = next((p for name in ('7zz', '7z', '7za') if (p := shutil.which(name))), None)
    if binary is None:
        raise RuntimeError('LRS-VQA requires 7-Zip (7zz, 7z or 7za); install it before downloading.')
    return binary


def extract_7z(parts, dest):
    binary = seven_zip()
    # Technical listing without archive-header records. Fail closed on links,
    # unsafe paths and duplicate file entries before invoking extraction.
    listing = subprocess.run([binary, 'l', '-slt', '-ba', str(parts[0])], check=True,
                             capture_output=True, text=True).stdout
    total = 0
    seen = set()
    for entry in re.split(r'\r?\n\s*\r?\n', listing.strip()):
        fields = dict(line.split(' = ', 1) for line in entry.splitlines() if ' = ' in line)
        name = fields.get('Path')
        if not name:
            continue
        path = safe_relative(name)
        if path in seen or any(fields.get(k) for k in ('Symbolic Link', 'Hard Link')) or re.search(r'(?:^|\s)l[rwx-]{9}', fields.get('Attributes', '')):
            raise ValueError(f'Duplicate or link archive entry: {name}')
        seen.add(path)
        total += int(fields.get('Size', '0'))
    if not seen:
        raise ValueError('Could not read 7z member inventory')
    if shutil.disk_usage(dest).free < total:
        raise OSError(f'Insufficient 7z extraction space: {total:,} bytes required')
    subprocess.run([binary, 'x', '-y', f'-o{dest}', str(parts[0])], check=True)
    if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in dest.rglob('*')):
        raise ValueError('Unexpected link or special file in extracted archive')


def image_references(key, annotation):
    if key == 'mme_realworld_rs':
        rows = json.loads(annotation.read_text(encoding='utf-8'))
        return {safe_relative(row['Image']) for row in rows if row['Subtask'] == 'Remote Sensing'}
    rows = [json.loads(line) for line in annotation.read_text(encoding='utf-8').splitlines() if line.strip()]
    if key == 'lrs_vqa':
        return {safe_relative(PurePosixPath(row['image']).name) for row in rows}
    return {safe_relative(row['image_name']) for row in rows}


def find_image_root(extracted, references):
    """Locate a unique original directory layout; never guess ambiguous basenames."""
    if not references:
        raise ValueError('No referenced images in annotations')
    anchor = min(references, key=lambda p: p.as_posix())
    candidates = set()
    for match in extracted.rglob(anchor.name):
        if not match.is_file() or tuple(match.parts[-len(anchor.parts):]) != anchor.parts:
            continue
        root = match.parents[len(anchor.parts)-1]
        if all((root / ref).is_file() for ref in references):
            candidates.add(root)
    if len(candidates) != 1:
        raise ValueError(f'Expected one complete original image directory; found {len(candidates)}')
    return candidates.pop()


def validate(key, directory):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    image_root, annotations = LAYOUT[key]
    if key == 'xlrs_bench_lite':
        names = {p.name for p in (directory / annotations).glob('*.arrow')}
        selected_files(key, ['train/' + name for name in names])
    samples = load_samples(SOURCES[key][0], str(directory / image_root), str(directory / annotations))
    print(f'[OK] {SOURCES[key][0]}: {len(samples):,} questions; {sum(len(s.sources) for s in samples):,} image occurrences (schema/path/header checks, not full decode)', flush=True)


def prepare(key, data_dir, check_only=False):
    name, repo, revision = SOURCES[key]
    target = data_dir / name
    if target.exists() or target.is_symlink():
        if not target.is_dir() or target.is_symlink():
            raise ValueError(f'Not a regular dataset directory: {target}')
        validate(key, target)
        print('Existing local dataset reused after loader checks; remote byte identity not rechecked.')
        return
    if check_only:
        raise FileNotFoundError(target)
    if key == 'lrs_vqa':
        seven_zip()
    if key == 'xlrs_bench_lite':
        try:
            import pyarrow  # noqa: F401
        except ImportError as exc:
            raise RuntimeError('Install the pinned PyArrow dependency before downloading XLRS.') from exc
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / '.downloads' / key / revision
    annotation, parts = download_resources(key, cache)
    with tempfile.TemporaryDirectory(prefix=f'.{key}-', dir=data_dir) as tmp:
        stage = Path(tmp)
        prepared = stage / 'prepared'
        prepared.mkdir()
        image_root, annotation_name = LAYOUT[key]
        if key == 'xlrs_bench_lite':
            (prepared / 'train').mkdir()
            # Hardlink verified local shards where possible, otherwise copy.
            for part in parts:
                dst = prepared / 'train' / part.name
                try:
                    dst.hardlink_to(part)
                except OSError:
                    if shutil.disk_usage(prepared).free < part.stat().st_size:
                        raise OSError('Insufficient space to copy XLRS shard')
                    shutil.copyfile(part, dst)
        else:
            extracted = stage / 'extracted'
            extracted.mkdir()
            if key == 'lrs_vqa':
                extract_7z(parts, extracted)
            else:
                extract_tar(parts, extracted)
            source = find_image_root(extracted, image_references(key, annotation))
            if image_root == '.':
                # Move just the native referenced top-level directories/files.
                for first in sorted({p.parts[0] for p in image_references(key, annotation)}):
                    (source / first).rename(prepared / first)
            else:
                source.rename(prepared / image_root)
            shutil.copyfile(annotation, prepared / annotation_name)
        validate(key, prepared)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        prepared.rename(target)
    print(f'Prepared {target}. Verified download cache retained in {cache}.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', required=True, choices=tuple(SOURCES))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--check-only', action='store_true', help='Run local loader checks without downloading')
    args = parser.parse_args(argv)
    try:
        prepare(args.benchmark, args.data_dir, args.check_only)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'Data preparation failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
