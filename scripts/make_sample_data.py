#!/usr/bin/env python3
"""Generate synthetic sample JSONs under docs/data/ for local site preview."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = REPO_ROOT / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import build_eda  # noqa: E402
import synthetic  # noqa: E402


def main() -> int:
    docs_data = REPO_ROOT / "docs" / "data"
    docs_data.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="casmi26_synth_") as tmp:
        info = synthetic.generate_synthetic_dataset(
            tmp,
            n_spectra=1500,
            n_test_spectra=120,
            libs=synthetic.ALL_SAMPLE_LIBS,
            seed=42,
        )
        print(
            f"Generated synthetic dataset: train={info['n_train']}, "
            f"test={info['n_test']}, structures={info['n_structures']}"
        )
        rc = build_eda.main(["--input-root", tmp, "--out", str(docs_data), "--quick"])
    print(f"Wrote sample JSONs to {docs_data}")
    print("Preview locally with: python -m http.server -d docs 8000")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
