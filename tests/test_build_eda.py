"""End-to-end and privacy tests for pipeline/build_eda.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import build_eda
import numpy as np
import pytest
import synthetic

EXPECTED_JSON_FILES = [
    "meta.json",
    "overview.json",
    "overlap.json",
    "chemistry.json",
    "chemspace.json",
    "neighbors.json",
    "acquisition.json",
    "spectra.json",
    "crosslib.json",
]


def _collect_all_strings(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                out.add(k)
            _collect_all_strings(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_all_strings(item, out)


def test_build_eda_end_to_end(tmp_path: Path) -> None:
    inp_dir = tmp_path / "input"
    out_dir = tmp_path / "out"
    info = synthetic.generate_synthetic_dataset(inp_dir, n_spectra=200, n_test_spectra=30, seed=42)

    rc = build_eda.main(["--input-root", str(inp_dir), "--out", str(out_dir), "--quick"])
    assert rc == 0

    for fname in EXPECTED_JSON_FILES:
        assert (out_dir / fname).is_file(), f"Missing expected output: {fname}"

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["errors"] == []
    assert meta["quick_mode"] is True
    assert meta["embedding_method"] in {"umap", "tsne"}
    assert set(meta["libs"]) == set(synthetic.DEFAULT_TEST_LIBS)
    assert "test(example)" in meta["all_libs"]

    # Check total JSON size is small (well below 8 MB limit)
    total_bytes = sum((out_dir / f).stat().st_size for f in EXPECTED_JSON_FILES)
    assert total_bytes < 2 * 1024 * 1024

    # Privacy check: no SMILES, inchikey14, or metric_key anywhere in output JSONs
    forbidden = set(info["smiles"]) | set(info["inchikey14"]) | set(info["metric_key"])
    for fname in EXPECTED_JSON_FILES:
        data = json.loads((out_dir / fname).read_text(encoding="utf-8"))
        strings: set[str] = set()
        _collect_all_strings(data, strings)
        assert not (strings & forbidden), f"Leaked identifier found in {fname}"

    # Structural sanity checks across sections
    overview = json.loads((out_dir / "overview.json").read_text(encoding="utf-8"))
    assert len(overview["by_lib"]) == 4
    assert overview["test_example"]["n_spectra"] == 30

    overlap = json.loads((out_dir / "overlap.json").read_text(encoding="utf-8"))
    assert len(overlap["shared_counts"]) == 4
    assert overlap["npex_coverage"]["npex_total"] > 0

    chem = json.loads((out_dir / "chemistry.json").read_text(encoding="utf-8"))
    assert "exact_mol_wt" in chem["descriptors"]
    assert len(chem["smarts"]) == 23

    chemspace = json.loads((out_dir / "chemspace.json").read_text(encoding="utf-8"))
    assert chemspace["n_points"] > 0
    assert len(chemspace["points"]["x"]) == chemspace["n_points"]

    neighbors = json.loads((out_dir / "neighbors.json").read_text(encoding="utf-8"))
    assert set(neighbors["ref_sets"]) == {"enveda_180", "public", "all_train"}

    acq = json.loads((out_dir / "acquisition.json").read_text(encoding="utf-8"))
    assert "test(example)" in acq["adduct_hidden_by_lib"]

    spectra = json.loads((out_dir / "spectra.json").read_text(encoding="utf-8"))
    assert "positive" in spectra["by_mode"]

    crosslib = json.loads((out_dir / "crosslib.json").read_text(encoding="utf-8"))
    assert crosslib["npex_composition"]["n_keys"] > 0


def test_build_eda_tsne_fallback_without_umap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inp_dir = tmp_path / "input"
    out_dir = tmp_path / "out_tsne"
    synthetic.generate_synthetic_dataset(inp_dir, n_spectra=200, n_test_spectra=20, seed=42)

    # Block umap import so build_eda falls back to PCA/SVD + TSNE
    monkeypatch.setitem(sys.modules, "umap", None)

    rc = build_eda.main(["--input-root", str(inp_dir), "--out", str(out_dir), "--quick"])
    assert rc == 0

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    chemspace = json.loads((out_dir / "chemspace.json").read_text(encoding="utf-8"))
    assert meta["errors"] == []
    assert meta["embedding_method"] == "tsne"
    assert chemspace["method"] == "tsne"
    assert chemspace["n_points"] > 0


def test_public_safety_check_deletes_outputs_on_leak(tmp_path: Path) -> None:
    safe_file = tmp_path / "safe.json"
    leaked_file = tmp_path / "leaked.json"
    safe_file.write_text(json.dumps({"ok": 1}), encoding="utf-8")
    leaked_file.write_text(json.dumps({"bad": "RYYVLZVUVIJVGH"}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Public safety check FAILED"):
        build_eda.verify_public_safety(
            [safe_file, leaked_file],
            forbidden_smiles={"Cn1c(=O)c2c(ncn2C)n(C)c1=O"},
            forbidden_ik14={"RYYVLZVUVIJVGH"},
            forbidden_mkeys={"RYYVLZVUVIJVGH"},
        )

    assert not safe_file.exists()
    assert not leaked_file.exists()


def test_neutral_loss_does_not_split_across_bins() -> None:
    """HCOOH losses at 46.0049 and 46.0061 must merge into one known row, not 46.00 & 46.01."""
    pmz = 300.0
    # Two spectra per lib: 46.0049 (rounds to 46.00) and 46.0061 (rounds to 46.01)
    # Plus nearby unknown losses (100.004 / 100.014) and diagnostic ions (120.004 / 120.014)
    sampled = {
        "enveda-np-examples": [
            (
                "positive",
                pmz,
                20.0,
                np.array([120.004, pmz - 100.004, pmz - 46.0049, pmz], dtype=np.float64),
                np.array([0.4, 0.5, 0.8, 1.0], dtype=np.float32),
            ),
            (
                "positive",
                pmz,
                30.0,
                np.array([120.004, 120.014, pmz - 100.014, pmz - 46.0061, pmz], dtype=np.float64),
                np.array([0.4, 0.3, 0.5, 0.8, 1.0], dtype=np.float32),
            ),
        ],
        "gnps": [
            (
                "positive",
                pmz,
                20.0,
                np.array([120.014, pmz - 100.004, pmz - 46.0049, pmz], dtype=np.float64),
                np.array([0.4, 0.5, 0.8, 1.0], dtype=np.float32),
            ),
            (
                "positive",
                pmz,
                30.0,
                np.array([120.004, pmz - 100.004, pmz - 46.0061, pmz], dtype=np.float64),
                np.array([0.4, 0.5, 0.8, 1.0], dtype=np.float32),
            ),
        ],
    }

    res = build_eda.run_stage_spectra(["enveda-np-examples", "gnps"], sampled)
    pos = res["by_mode"]["positive"]
    nl_union = pos["neutral_loss_union"]
    items = nl_union["items"]

    # HCOOH appears exactly once (not split into 46.00 and 46.01), with 100% rate in both libs
    hcooh_indices = [i for i, it in enumerate(items) if it.get("name") == "HCOOH"]
    assert len(hcooh_indices) == 1
    h_idx = hcooh_indices[0]
    assert nl_union["rates_by_lib"]["enveda-np-examples"][h_idx] == pytest.approx(1.0)
    assert nl_union["rates_by_lib"]["gnps"][h_idx] == pytest.approx(1.0)

    # No duplicate unknown bin within +/- 0.02 Da of HCOOH (46.0055)
    near_hcooh = [it for it in items if abs(it["mz"] - 46.0055) <= 0.02]
    assert len(near_hcooh) == 1

    # Known rows come before unknown rows
    known_flags = [bool(it.get("known")) for it in items]
    first_unknown = known_flags.index(False) if False in known_flags else len(known_flags)
    assert all(known_flags[:first_unknown])
    assert not any(known_flags[first_unknown:])

    # Unknown loss at 100.00 / 100.01 suppressed to a single row (+/- 0.02 Da NMS)
    near_100 = [it for it in items if abs(it["mz"] - 100.005) <= 0.02]
    assert len(near_100) == 1

    # Diagnostic ions at 120.00 / 120.01 suppressed to a single row (+/- 0.02 Da NMS)
    diag_items = pos["diag_ion_union"]["items"]
    near_120 = [it for it in diag_items if abs(it["mz"] - 120.005) <= 0.02]
    assert len(near_120) == 1
