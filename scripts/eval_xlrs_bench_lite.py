#!/usr/bin/env python3
"""Run FocusEarth inference and evaluation on XLRS-Bench-Lite."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from focusearth.evaluation.runner import main as run


def main(argv=None):
    return run(argv, benchmark_name='XLRS-Bench-Lite', default_config=str(ROOT / 'configs/xlrs_bench_lite.yaml'))


if __name__ == '__main__':
    raise SystemExit(main())
