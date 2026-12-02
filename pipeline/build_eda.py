#!/usr/bin/env python3
"""Self-contained EDA aggregation pipeline for CASMI 2026 LC-MS/MS competition data.

Runs as a single-file Kaggle CPU script kernel (no intra-repo imports).
Reads train.parquet, test.parquet, and structures.parquet, writes public-safe
aggregated JSON files, and runs a final leak-verification check.
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import inspect
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

# ---------------------------------------------------------------------------
# Constants, palettes, sample budgets, bins, and chemistry definitions
# ---------------------------------------------------------------------------

SEED = 42
BATCH_SIZE = 65536
TEST_LIB_NAME = "test(example)"
NPEX_LIB = "enveda-np-examples"
ENVEDA180_LIB = "enveda-180"

LIB_ORDER = [
    "enveda-np-examples",
    "enveda-180",
    "pluskal_ms2",
    "riken",
    "gnps",
    "massbank",
    "mona",
    "spectraverse",
    "msdial",
    "drug_plus",
    "masaryk",
    TEST_LIB_NAME,
]

LIB_COLORS: dict[str, str] = {
    "enveda-np-examples": "#E63946",
    "enveda-180": "#2563EB",
    "pluskal_ms2": "#0EA5E9",
    "riken": "#10B981",
    "gnps": "#F59E0B",
    "massbank": "#8B5CF6",
    "mona": "#EC4899",
    "spectraverse": "#14B8A6",
    "msdial": "#F97316",
    "drug_plus": "#84CC16",
    "masaryk": "#A855F7",
    TEST_LIB_NAME: "#6B7280",
}
FALLBACK_COLORS = ["#06B6D4", "#D946EF", "#EAB308", "#64748B", "#FB7185", "#22C55E"]
DEFAULT_VISIBLE_LIBS = [
    "enveda-np-examples",
    "enveda-180",
    "gnps",
    "riken",
    "pluskal_ms2",
    "massbank",
    TEST_LIB_NAME,
]

HIDDEN_TEST_ADDUCTS = [
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
]
HIDDEN_TEST_CONSTANTS: dict[str, Any] = {
    "n_molecules_approx": 400,
    "n_spectra_approx": 1500,
    "spectra_per_mol_min": 1,
    "spectra_per_mol_max": 16,
    "spectra_per_mol_median": 3,
    "instrument": "Bruker timsTOF",
    "monoisotopic_mass_min": 157.0,
    "monoisotopic_mass_max": 1159.0,
    "monoisotopic_mass_median": 348.0,
    "adducts": HIDDEN_TEST_ADDUCTS,
}

# Sample size budgets (normal vs --quick)
FULL_CHEMSPACE_PER_LIB, QUICK_CHEMSPACE_PER_LIB = 2500, 150
FULL_SAMPLE_ALL_CHEMSPACE_LIBS = {"enveda-np-examples", "masaryk", "drug_plus"}
FULL_NEIGHBOR_PER_LIB, QUICK_NEIGHBOR_PER_LIB = 400, 50
FULL_SPECTRA_PER_LIB, QUICK_SPECTRA_PER_LIB = 15000, 500
FULL_E180_BASELINE_KEYS, QUICK_E180_BASELINE_KEYS = 1500, 150
FULL_E180_BASELINE_PAIRS, QUICK_E180_BASELINE_PAIRS = 3000, 300
# Cross-library cosine: npex compounds are common, so other libraries can hold thousands of
# spectra per structure. Cap partners per (npex spectrum, partner lib): same adduct first.
CROSSLIB_MAX_SAME_ADDUCT, CROSSLIB_MAX_OTHER_ADDUCT = 30, 10
CROSSLIB_TIME_BUDGET_S = 2400.0
COSINE_MAX_PEAKS = 100  # top peaks by intensity kept for greedy cosine
PROGRESS_CHUNK = 20000
# A stage that runs longer than this dumps every thread's traceback and exits the process
# (a deadlock in native code cannot be interrupted from Python).
STAGE_TIMEOUT_S = 3600

# Category & histogram bin definitions
SPECTRA_PER_KEY_BINS = ["1", "2", "3", "4-5", "6-10", "11-20", "21-50", "51+"]
NPEX_SPECTRA_PER_KEY_BINS = ["1", "2", "3", "4", "5", "6-10", "11-16", "17+"]
MULTIPLICITY_BINS = ["1", "2", "3", "4", "5", "6+"]
CE_COUNT_BINS = ["0 (empty/null)", "1 (single)", "2-3", "4+"]
CE_BANDS = ["<20", "20-40", "40-60", ">=60"]
DELTA_CE_BANDS = ["0-5", "5-15", "15-30", "30+"]
ION_MODES = ["positive", "negative"]

TANIMOTO_EDGES = np.linspace(0.0, 1.0, 21)
COSINE_EDGES = np.linspace(0.0, 1.0, 21)
SINGLE_CE_EDGES = np.arange(0.0, 155.0, 5.0)
LOG_PEAKS_EDGES = np.linspace(0.0, 4.0, 41)
LOG_BPI_EDGES = np.linspace(0.0, 10.0, 41)
PRECURSOR_MZ_EDGES = np.arange(50.0, 1525.0, 25.0)
PPM_ERROR_EDGES = np.linspace(-20.0, 20.0, 81)
DELTA_M_MZ_EDGES = np.arange(50.0, 1250.0, 50.0)
ENTROPY_EDGES = np.linspace(0.0, 7.0, 36)
PEAKS_GE001_EDGES = np.arange(0.0, 205.0, 5.0)
PEAKS_CUM90_EDGES = np.arange(0.0, 155.0, 5.0)
PRECURSOR_REL_INT_EDGES = np.linspace(0.0, 1.0, 21)
MAX_FRAG_RATIO_EDGES = np.linspace(0.0, 1.5, 31)
MASS_DEFECT_MZ_EDGES = np.linspace(0.0, 1200.0, 61)
MASS_DEFECT_Y_EDGES = np.linspace(-0.5, 0.5, 51)
VK_OC_EDGES = np.linspace(0.0, 1.5, 61)
VK_HC_EDGES = np.linspace(0.0, 3.0, 61)

ELEMENTS_LIST = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Other"]
ELEMENT_ATOMIC_NUMS = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8}

DESCRIPTOR_SPECS: list[tuple[str, str, str, np.ndarray]] = [
    ("exact_mol_wt", "単同位体質量 (ExactMolWt)", "Da", np.arange(0.0, 1525.0, 25.0)),
    ("heavy_atoms", "重原子数", "atoms", np.arange(0.0, 102.0, 2.0)),
    ("h_to_c", "H/C 比", "ratio", np.linspace(0.0, 3.0, 51)),
    ("o_to_c", "O/C 比", "ratio", np.linspace(0.0, 1.5, 51)),
    ("n_to_c", "N/C 比", "ratio", np.linspace(0.0, 1.0, 51)),
    ("dbe", "不飽和度 (DBE)", "DBE", np.arange(-1.0, 41.0, 1.0)),
    ("num_rings", "環の数", "rings", np.arange(0.0, 16.0, 1.0)),
    ("num_aromatic_rings", "芳香環の数", "rings", np.arange(0.0, 11.0, 1.0)),
    ("fsp3", "Fsp3 (sp3 炭素割合)", "fraction", np.linspace(0.0, 1.0, 41)),
    ("num_chiral_centers", "立体中心の数", "centers", np.arange(0.0, 26.0, 1.0)),
    ("num_rotatable_bonds", "回転可能結合数", "bonds", np.arange(0.0, 31.0, 1.0)),
    ("tpsa", "TPSA (極性表面積)", "Å²", np.arange(0.0, 410.0, 10.0)),
    ("logp", "Crippen logP", "logP", np.linspace(-6.0, 12.0, 46)),
    ("np_score", "NP-likeness score", "score", np.linspace(-4.0, 4.4, 43)),
]

SMARTS_DEFS: list[tuple[str, str, str]] = [
    (
        "o_glycoside",
        "O-グリコシド (ピラノース/フラノース糖)",
        "[$([C;R]1([O;!R][#6])[O;R][C;R][C;R]([O])[C;R]([O])[C;R]1),"
        "$([C;R]1([O;!R][#6])[O;R][C;R][C;R]([O])[C;R]1([O]))]",
    ),
    (
        "c_glycoside",
        "C-グリコシド",
        "[$([C;R]1([c])[O;R][C;R][C;R]([O])[C;R]([O])[C;R]1),"
        "$([C;R]1([c])[O;R][C;R][C;R]([O])[C;R]1([O]))]",
    ),
    (
        "flavonoid",
        "フラボノイド骨格",
        "[$(c1ccc2c(c1)[#8,#8+]~[#6](-c3ccccc3)~[#6]~[#6]~2),"
        "$(c1ccc2c(c1)[#8,#8+]~[#6]~[#6](-c3ccccc3)~[#6]~2)]",
    ),
    ("coumarin", "クマリン", "O=[#6]1~[#6]:,=[#6]~c2ccccc2~[#8]~1"),
    (
        "steroid",
        "ステロイド骨格",
        "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]3"
        "~[#6]~2~[#6]~[#6]~[#6]4~[#6]~3~[#6]~[#6]~[#6]~4",
    ),
    ("indole", "インドール", "c1ccc2c(c1)cc[nX3]2"),
    (
        "quinoline_isoquinoline",
        "キノリン / イソキノリン",
        "[$(c1ccc2ncccc2c1),$(c1ccc2cnccc2c1)]",
    ),
    ("purine", "プリン", "[#7]1~[#6]~[#7]~[#6]2~[#6]~1~[#6]~[#7]~[#6]~[#7]~2"),
    ("carboxylic_acid", "カルボン酸", "[CX3](=O)[OX2H1,OX1-]"),
    ("phenol", "フェノール", "[OX2H][cX3]:[c]"),
    ("ester", "エステル", "[#6][CX3](=O)[OX2H0][#6]"),
    ("lactone", "ラクトン", "[#6;R][#6;R](=O)[#8X2;R][#6;R]"),
    ("amide", "アミド", "[NX3][CX3](=[OX1])[#6]"),
    (
        "primary_aliphatic_amine",
        "1級脂肪族アミン",
        "[NX3;H2;!$(NC=[O,S,N]);!$(NS=O);!$(Nc)][CX4]",
    ),
    (
        "secondary_aliphatic_amine",
        "2級脂肪族アミン",
        "[NX3;H1;!$(NC=[O,S,N]);!$(NS=O);!$(Nc)]([CX4])[CX4]",
    ),
    (
        "tertiary_aliphatic_amine",
        "3級脂肪族アミン",
        "[NX3;H0;!$(NC=[O,S,N]);!$(NS=O);!$(Nc)]([CX4])([CX4])[CX4]",
    ),
    ("quaternary_ammonium", "4級アンモニウム", "[NX4+;H0]([#6])([#6])([#6])[#6]"),
    ("sulfate_ester", "硫酸エステル", "[#6][OX2][SX4](=[OX1])(=[OX1])[OX2,OX1-]"),
    ("phosphate_ester", "リン酸エステル", "[#6][OX2][PX4](=[OX1])([OX2,OX1-])[OX2,OX1-]"),
    ("halogen", "ハロゲン", "[#9,#17,#35,#53]"),
    ("nitro", "ニトロ", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("sulfonamide", "スルホンアミド", "[SX4](=[OX1])(=[OX1])([NX3])[#6]"),
    ("macrocycle", "大環状 (12員環以上)", "[r{12-}]"),
]

KNOWN_NEUTRAL_LOSSES: list[tuple[str, float]] = [
    ("H2O", 18.0106),
    ("NH3", 17.0265),
    ("CO", 27.9949),
    ("CO2", 43.9898),
    ("HCOOH", 46.0055),
    ("C2H4O2", 60.0211),
    ("CH3•", 15.0235),
    ("C2H2O", 42.0106),
    ("CH3OH", 32.0262),
    ("HCN", 27.0109),
    ("C4H8", 56.0626),
    ("C3H9N", 59.0735),
    ("SO3", 79.9568),
    ("H3PO4", 97.9769),
    ("HCl", 35.9767),
    ("malonyl (C3H2O3)", 86.0004),
    ("pentose (C5H8O4)", 132.0423),
    ("deoxyhexose (C6H10O4)", 146.0579),
    ("coumaroyl (C9H6O2)", 146.0368),
    ("galloyl (C7H4O4)", 152.0110),
    ("hexose (C6H10O5)", 162.0528),
    ("caffeoyl (C9H6O3)", 162.0317),
    ("glucuronic acid (C6H8O6)", 176.0321),
    ("feruloyl (C10H8O3)", 176.0473),
]

# Static labels that can coincide with 1-2 char SMILES (e.g. "C", "O", "CO")
STATIC_CHEMICAL_LABELS: set[str] = (
    set(ELEMENTS_LIST)
    | {name for name, _ in KNOWN_NEUTRAL_LOSSES}
    | {smarts for _, _, smarts in SMARTS_DEFS}
)
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

# Multiprocessing worker globals (populated before fork on Linux)
_WORKER_SMARTS: list[tuple[str, Any]] | None = None
_WORKER_NP_MODEL: Any = None
_WORKER_NP_INITIALIZED: bool = False
_WORKER_FP_GEN: Any = None
_WORKER_REF_FPS: list[Any] | None = None
_WORKER_REF_KEY_TO_IDX: dict[str, int] | None = None
_WORKER_MASK_E180: np.ndarray | None = None
_WORKER_MASK_PUBLIC: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Environment & utility helpers
# ---------------------------------------------------------------------------


def ensure_rdkit(root: Path) -> None:
    """Import rdkit or install a compatible 2026.3.3 wheel from input_root."""
    try:
        import rdkit  # noqa: F401

        return
    except ImportError:
        pass
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    tags = set(sys_tags())
    wheels = [
        p
        for p in root.rglob("rdkit-2026.3.3-*.whl")
        if tags.intersection(parse_wheel_filename(p.name)[3])
    ]
    if not wheels:
        raise RuntimeError("compatible RDKit 2026.3.3 wheel missing")
    target = Path(tempfile.mkdtemp(prefix="pylib_"))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--target",
            str(target),
            str(sorted(wheels)[0]),
        ],
        check=True,
        timeout=300,
    )
    sys.path.insert(0, str(target))


def get_rss_mb() -> float:
    proc = Path("/proc/self/status")
    if proc.is_file():
        try:
            for line in proc.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
        except (OSError, IndexError, ValueError):
            pass
    usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0


def log_stage(msg: str, t0: float) -> None:
    print(f"[{time.perf_counter() - t0:7.1f}s | RSS {get_rss_mb():7.1f} MB] {msg}", flush=True)


def log_progress(stage: str, done: int, total: int, ts: float) -> None:
    el = time.perf_counter() - ts
    print(f"  [{stage}] {done:,}/{total:,} ({el:.0f}s, RSS {get_rss_mb():.0f} MB)", flush=True)


def find_input_file(root: Path, filename: str) -> Path | None:
    matches = sorted(
        (p for p in root.rglob(filename) if p.is_file()),
        key=lambda p: (len(p.parts), str(p)),
    )
    return matches[0] if matches else None


def round_json_obj(obj: Any, ndigits: int = 4) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        r = round(v, ndigits)
        return 0 if r == 0.0 else r
    if isinstance(obj, np.ndarray):
        return round_json_obj(obj.tolist(), ndigits)
    if isinstance(obj, dict):
        return {str(k): round_json_obj(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_json_obj(v, ndigits) for v in obj]
    return str(obj)


def write_json(path: Path, payload: Any, ndigits: int = 4) -> None:
    text = json.dumps(
        round_json_obj(payload, ndigits=ndigits),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    path.write_text(text, encoding="utf-8")


def safe_quantiles(arr: np.ndarray) -> dict[str, float | None]:
    if arr.size == 0:
        return {"p5": None, "p25": None, "p50": None, "p75": None, "p95": None}
    q = np.percentile(arr, [5, 25, 50, 75, 95])
    return {
        "p5": float(q[0]),
        "p25": float(q[1]),
        "p50": float(q[2]),
        "p75": float(q[3]),
        "p95": float(q[4]),
    }


def make_hist(values: np.ndarray, edges: np.ndarray, clamp: bool = True) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n, n_bins = int(arr.size), len(edges) - 1
    if n == 0:
        return {
            "n": 0,
            "counts": [0] * n_bins,
            "rates": [0.0] * n_bins,
            "quantiles": safe_quantiles(arr),
        }
    if clamp:
        lo, hi = float(edges[0]), float(edges[-1])
        arr_h = np.clip(arr, lo, hi - max(1e-9, (hi - lo) * 1e-9))
    else:
        arr_h = arr
    counts, _ = np.histogram(arr_h, bins=edges)
    tot = int(counts.sum())
    return {
        "n": n,
        "counts": counts.astype(int).tolist(),
        "rates": (counts / tot).tolist() if tot > 0 else [0.0] * n_bins,
        "quantiles": safe_quantiles(arr),
    }


def normalize_ion_mode(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "other"
    s = str(val).strip().lower()
    if s in {"positive", "pos", "+"} or s.startswith("pos"):
        return "positive"
    if s in {"negative", "neg", "-"} or s.startswith("neg"):
        return "negative"
    return "other"


def normalize_str(val: Any, missing: str = "(missing)") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return missing
    s = str(val).strip()
    return s if s else missing


def parse_ce_list(val: Any) -> list[float]:
    if val is None:
        return []
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        return [f] if math.isfinite(f) else []
    if isinstance(val, (list, tuple, np.ndarray)):
        out: list[float] = []
        for x in val:
            try:
                f = float(x)
                if math.isfinite(f):
                    out.append(f)
            except (TypeError, ValueError):
                pass
        return out
    if isinstance(val, str):
        return [
            float(t)
            for t in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", val)
            if math.isfinite(float(t))
        ]
    return []


def parse_peak_arrays(mzs_raw: Any, ints_raw: Any) -> tuple[np.ndarray, np.ndarray]:
    if mzs_raw is None or ints_raw is None:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    try:
        mzs = np.asarray(mzs_raw, dtype=np.float64)
        ints = np.asarray(ints_raw, dtype=np.float32)
    except (TypeError, ValueError):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    if mzs.ndim != 1 or ints.ndim != 1:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    n = min(mzs.size, ints.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)
    mzs, ints = mzs[:n], ints[:n]
    mask = np.isfinite(mzs) & np.isfinite(ints) & (mzs > 0.0) & (ints > 0.0)
    return (mzs, ints) if np.all(mask) else (mzs[mask], ints[mask])


def bin_spectra_per_key(
    counts: np.ndarray, bins_mode: str = "overview"
) -> tuple[list[int], list[float]]:
    ranges = (
        [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 16), (17, 10**9)]
        if bins_mode == "npex"
        else [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 50), (51, 10**9)]
    )
    n = int(counts.size)
    cs = [int(np.sum((counts >= lo) & (counts <= hi))) for lo, hi in ranges]
    return cs, [c / n if n > 0 else 0.0 for c in cs]


def cat_dist(vc: pd.Series, cats: list[str], total: int, add_other: bool = True) -> dict[str, Any]:
    counts = [int(vc.get(c, 0)) for c in cats]
    if add_other:
        cat_set = set(cats)
        counts.append(int(sum(int(v) for k, v in vc.items() if str(k) not in cat_set)))
    rates = [c / total if total > 0 else 0.0 for c in counts]
    return {"n": total, "counts": counts, "rates": rates}


def ce_band_of(val: float) -> str:
    return "<20" if val < 20.0 else ("20-40" if val < 40.0 else ("40-60" if val < 60.0 else ">=60"))


def delta_ce_band_of(diff: float) -> str:
    return "0-5" if diff < 5.0 else ("5-15" if diff < 15.0 else ("15-30" if diff < 30.0 else "30+"))


def format_ce_signature(ce_list: list[float]) -> str:
    if not ce_list:
        return "none"
    if len(ce_list) == 1:
        return f"{int(round(ce_list[0]))}eV"
    vals = sorted(int(round(v)) for v in ce_list)
    if len(vals) <= 4:
        return "merged(" + ",".join(str(v) for v in vals) + ")"
    return f"merged({len(vals)}x:{vals[0]}-{vals[-1]})"


def order_libs(present: set[str]) -> list[str]:
    ordered = [lib for lib in LIB_ORDER if lib in present and lib != TEST_LIB_NAME]
    return ordered + sorted(lib for lib in present if lib not in LIB_ORDER and lib != TEST_LIB_NAME)


def build_color_map(libs: list[str]) -> dict[str, str]:
    colors: dict[str, str] = {}
    fb = 0
    for lib in libs:
        if lib in LIB_COLORS:
            colors[lib] = LIB_COLORS[lib]
        else:
            colors[lib] = FALLBACK_COLORS[fb % len(FALLBACK_COLORS)]
            fb += 1
    return colors


def short_traceback(exc: Exception) -> str:
    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tail = "".join(tb_lines).strip().splitlines()[-8:]
    return " | ".join(line.strip() for line in tail)


# ---------------------------------------------------------------------------
# Metadata loading & single-pass peak streaming
# ---------------------------------------------------------------------------


def read_parquet_selected(path: Path, desired_cols: list[str]) -> pd.DataFrame:
    avail = set(pq.ParquetFile(path).schema_arrow.names)
    df = pq.read_table(path, columns=[c for c in desired_cols if c in avail]).to_pandas()
    for c in desired_cols:
        if c not in df.columns:
            df[c] = None
    return df


def load_structures(
    path: Path,
) -> tuple[dict[str, str], dict[str, list[str]], set[str], set[str], set[str]]:
    df = read_parquet_selected(path, ["normalized_smiles", "inchikey14", "metric_key", "n_spectra"])
    all_smiles = set(df["normalized_smiles"].dropna().astype(str).tolist())
    all_ik14 = set(df["inchikey14"].dropna().astype(str).tolist())
    all_mkeys = set(df["metric_key"].dropna().astype(str).tolist())

    valid = df.dropna(subset=["normalized_smiles", "metric_key"]).copy()
    valid["normalized_smiles"] = valid["normalized_smiles"].astype(str)
    valid["metric_key"] = valid["metric_key"].astype(str)
    valid["n_spectra_num"] = pd.to_numeric(valid["n_spectra"], errors="coerce").fillna(0.0)

    smiles_to_key = dict(
        zip(valid["normalized_smiles"].tolist(), valid["metric_key"].tolist(), strict=False)
    )
    valid_sorted = valid.sort_values(
        by=["metric_key", "n_spectra_num", "normalized_smiles"],
        ascending=[True, False, True],
    )
    key_to_smiles: dict[str, list[str]] = defaultdict(list)
    for k, smi in zip(
        valid_sorted["metric_key"].tolist(),
        valid_sorted["normalized_smiles"].tolist(),
        strict=False,
    ):
        key_to_smiles[k].append(smi)
    return smiles_to_key, dict(key_to_smiles), all_smiles, all_ik14, all_mkeys


def _is_arrow_list(t: pa.DataType) -> bool:
    return pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t)


def _first_ce_or_nan(raw: Any) -> float:
    parsed = parse_ce_list(raw)
    return parsed[0] if parsed else math.nan


def stream_parquet_peaks(
    parquet_path: Path,
    is_test: bool,
    smiles_to_key: dict[str, str],
    lib_sample_prob: dict[str, float],
    npex_keys: set[str],
    e180_baseline_keys: set[str],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Single streaming pass over peak & CE columns of train.parquet or test.parquet."""
    pf = pq.ParquetFile(parquet_path)
    schema = set(pf.schema_arrow.names)
    desired = [
        "ingest_lib",
        "normalized_smiles",
        "ionization_mode",
        "adduct",
        "precursor_mz",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    read_cols = [c for c in desired if c in schema]

    num_peaks_by_lib: dict[str, list[np.ndarray]] = defaultdict(list)
    ce_bins_by_lib: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    single_ce_by_lib: dict[str, list[np.ndarray]] = defaultdict(list)
    sampled_spectra: dict[str, list[tuple[str, float, float | None, np.ndarray, np.ndarray]]] = (
        defaultdict(list)
    )
    npex_related_rows: list[dict[str, Any]] = []
    e180_baseline_rows: list[dict[str, Any]] = []
    has_list_element = hasattr(pc, "list_element")

    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=read_cols):
        n_rows = batch.num_rows
        if n_rows == 0:
            continue
        if is_test:
            libs_batch = [TEST_LIB_NAME] * n_rows
        elif "ingest_lib" in read_cols:
            libs_batch = [normalize_str(x) for x in batch.column("ingest_lib").to_pylist()]
        else:
            libs_batch = ["(missing)"] * n_rows

        # Peak lengths
        mzs_col = batch.column("ms2_mzs") if "ms2_mzs" in read_cols else None
        if mzs_col is not None and _is_arrow_list(mzs_col.type):
            n_peaks_arr = (
                pc.fill_null(pc.list_value_length(mzs_col), 0)
                .to_numpy(zero_copy_only=False)
                .astype(np.int32)
            )
        elif mzs_col is not None:
            n_peaks_arr = np.array(
                [
                    len(x) if isinstance(x, (list, tuple, np.ndarray)) else 0
                    for x in mzs_col.to_pylist()
                ],
                dtype=np.int32,
            )
        else:
            n_peaks_arr = np.zeros(n_rows, dtype=np.int32)

        # Collision energy length & single CE
        single_ce_vals = np.full(n_rows, np.nan, dtype=np.float64)
        ce_lens = np.zeros(n_rows, dtype=np.int32)
        ce_col = batch.column("collision_energy_ev") if "collision_energy_ev" in read_cols else None
        if ce_col is not None and _is_arrow_list(ce_col.type):
            ce_lens = (
                pc.fill_null(pc.list_value_length(ce_col), 0)
                .to_numpy(zero_copy_only=False)
                .astype(np.int32)
            )
            one_mask = ce_lens == 1
            if np.any(one_mask):
                sub = ce_col.filter(pa.array(one_mask))
                try:
                    if not has_list_element:
                        raise AttributeError
                    vals0 = (
                        pc.cast(pc.list_element(sub, 0), pa.float64(), safe=False)
                        .to_numpy(zero_copy_only=False)
                        .astype(np.float64, copy=False)
                    )
                except Exception:
                    vals0 = np.array(
                        [_first_ce_or_nan(x) for x in sub.to_pylist()], dtype=np.float64
                    )
                one_idx = np.flatnonzero(one_mask)
                valid0 = np.isfinite(vals0)
                single_ce_vals[one_idx[valid0]] = vals0[valid0]
                ce_lens[one_idx[~valid0]] = 0
        elif ce_col is not None:
            for idx, raw in enumerate(ce_col.to_pylist()):
                parsed = parse_ce_list(raw)
                ce_lens[idx] = len(parsed)
                if len(parsed) == 1:
                    single_ce_vals[idx] = parsed[0]

        libs_arr = np.asarray(libs_batch, dtype=object)
        for lib in set(libs_batch):
            lmask = libs_arr == lib
            num_peaks_by_lib[lib].append(n_peaks_arr[lmask])
            sl = ce_lens[lmask]
            b = ce_bins_by_lib[lib]
            b[0] += int(np.sum(sl == 0))
            b[1] += int(np.sum(sl == 1))
            b[2] += int(np.sum((sl >= 2) & (sl <= 3)))
            b[3] += int(np.sum(sl >= 4))
            fin = single_ce_vals[lmask]
            fin = fin[np.isfinite(fin)]
            if fin.size > 0:
                single_ce_by_lib[lib].append(fin)

        # Row selection for Stage 7 & Stage 8
        if is_test:
            keep_sample = np.ones(n_rows, dtype=bool)
            keys_batch = [None] * n_rows
            keep_npex = np.zeros(n_rows, dtype=bool)
            keep_e180 = np.zeros(n_rows, dtype=bool)
        else:
            probs = np.fromiter(
                (lib_sample_prob.get(lib, 0.0) for lib in libs_batch),
                dtype=np.float64,
                count=n_rows,
            )
            keep_sample = rng.random(n_rows) < probs
            if "normalized_smiles" in read_cols:
                keys_batch = [
                    smiles_to_key.get(str(s)) if s is not None else None
                    for s in batch.column("normalized_smiles").to_pylist()
                ]
            else:
                keys_batch = [None] * n_rows
            keep_npex = (
                np.fromiter(
                    (k in npex_keys if k else False for k in keys_batch),
                    dtype=bool,
                    count=n_rows,
                )
                if npex_keys
                else np.zeros(n_rows, dtype=bool)
            )
            keep_e180 = (
                np.fromiter(
                    (
                        lib == ENVEDA180_LIB and (k in e180_baseline_keys)
                        for lib, k in zip(libs_batch, keys_batch, strict=False)
                    ),
                    dtype=bool,
                    count=n_rows,
                )
                if e180_baseline_keys
                else np.zeros(n_rows, dtype=bool)
            )

        keep_idx = np.flatnonzero(keep_sample | keep_npex | keep_e180)
        if keep_idx.size == 0:
            continue

        ints_col = (
            batch.column("ms2_normalized_intensities")
            if "ms2_normalized_intensities" in read_cols
            else None
        )
        mode_col = batch.column("ionization_mode") if "ionization_mode" in read_cols else None
        adduct_col = batch.column("adduct") if "adduct" in read_cols else None
        pmz_col = batch.column("precursor_mz") if "precursor_mz" in read_cols else None

        for idx_np in keep_idx:
            idx = int(idx_np)
            lib = libs_batch[idx]
            mode = normalize_ion_mode(mode_col[idx].as_py()) if mode_col is not None else "other"
            try:
                pmz_r = pmz_col[idx].as_py() if pmz_col is not None else None
                pmz = float(pmz_r) if pmz_r is not None else math.nan
            except (TypeError, ValueError):
                pmz = math.nan
            mzs, ints = parse_peak_arrays(
                mzs_col[idx].as_py() if mzs_col is not None else None,
                ints_col[idx].as_py() if ints_col is not None else None,
            )
            sc = float(single_ce_vals[idx]) if math.isfinite(single_ce_vals[idx]) else None
            if keep_sample[idx]:
                sampled_spectra[lib].append((mode, pmz, sc, mzs, ints))
            if keep_npex[idx] or keep_e180[idx]:
                ad_val = (
                    normalize_str(adduct_col[idx].as_py())
                    if adduct_col is not None
                    else "(missing)"
                )
                rec = {
                    "lib": lib,
                    "metric_key": keys_batch[idx],
                    "mode": mode,
                    "adduct": ad_val,
                    "precursor_mz": pmz,
                    "ce_list": parse_ce_list(ce_col[idx].as_py()) if ce_col is not None else [],
                    "ce_single": sc,
                    "mzs": mzs,
                    "ints": ints,
                }
                if keep_npex[idx]:
                    npex_related_rows.append(rec)
                if keep_e180[idx]:
                    e180_baseline_rows.append(rec)

    return {
        "num_peaks_by_lib": {
            lib: np.concatenate(c) if c else np.empty(0, dtype=np.int32)
            for lib, c in num_peaks_by_lib.items()
        },
        "ce_count_bins_by_lib": {lib: arr.tolist() for lib, arr in ce_bins_by_lib.items()},
        "single_ce_by_lib": {
            lib: np.concatenate(c) if c else np.empty(0, dtype=np.float64)
            for lib, c in single_ce_by_lib.items()
        },
        "sampled_spectra": dict(sampled_spectra),
        "npex_related_rows": npex_related_rows,
        "e180_baseline_rows": e180_baseline_rows,
    }


# ---------------------------------------------------------------------------
# Stage 1 (Overview) & Stage 2 (Overlap)
# ---------------------------------------------------------------------------


def compute_instrument_stats(series: pd.Series) -> tuple[list[dict[str, Any]], float]:
    n = len(series)
    if n == 0:
        return [], 0.0
    norm = series.map(normalize_str)
    top8 = [
        {"label": str(lbl), "count": int(cnt), "rate": float(cnt / n)}
        for lbl, cnt in norm.value_counts().head(8).items()
    ]
    return top8, float(norm.str.lower().str.contains("timstof", regex=False, na=False).mean())


def run_stage_overview(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    libs: list[str],
) -> dict[str, Any]:
    by_lib: dict[str, Any] = {}
    for lib in libs:
        sub = train_df[train_df["ingest_lib"] == lib]
        n_spec = int(len(sub))
        key_counts = sub["metric_key"].dropna().value_counts().to_numpy(dtype=np.int64)
        n_keys = int(key_counts.size)
        spk_c, spk_r = bin_spectra_per_key(key_counts, "overview")
        bpi_s = pd.to_numeric(sub["base_peak_intensity"], errors="coerce")
        bpi_null = float(bpi_s.isna().mean()) if n_spec else 0.0
        inst_top8, timstof_rate = compute_instrument_stats(sub["instrument_type"])
        by_lib[lib] = {
            "n_spectra": n_spec,
            "n_normalized_smiles": int(sub["normalized_smiles"].dropna().nunique()),
            "n_metric_keys": n_keys,
            "spectra_per_key_mean": float(key_counts.mean()) if n_keys else 0.0,
            "spectra_per_key_median": float(np.median(key_counts)) if n_keys else 0.0,
            "spectra_per_key_counts": spk_c,
            "spectra_per_key_rates": spk_r,
            "base_peak_intensity_null_rate": bpi_null,
            "instrument_type_top8": inst_top8,
            "timstof_rate": timstof_rate,
        }

    test_summary: dict[str, Any] | None = None
    if test_df is not None and len(test_df) > 0:
        n_t = int(len(test_df))
        mol_counts = test_df["molecule_id"].dropna().value_counts().to_numpy(dtype=np.int64)
        n_mols = int(mol_counts.size)
        spm_c, spm_r = bin_spectra_per_key(mol_counts, "overview")
        bpi_t_s = pd.to_numeric(test_df["base_peak_intensity"], errors="coerce")
        bpi_t_null = float(bpi_t_s.isna().mean())
        inst_t, timstof_t = compute_instrument_stats(test_df["instrument_type"])
        test_summary = {
            "n_spectra": n_t,
            "n_molecules": n_mols,
            "spectra_per_mol_mean": float(mol_counts.mean()) if n_mols else 0.0,
            "spectra_per_mol_median": float(np.median(mol_counts)) if n_mols else 0.0,
            "spectra_per_mol_counts": spm_c,
            "spectra_per_mol_rates": spm_r,
            "base_peak_intensity_null_rate": bpi_t_null,
            "instrument_type_top8": inst_t,
            "timstof_rate": timstof_t,
        }

    return {
        "libs": libs,
        "spectra_per_key_bins": SPECTRA_PER_KEY_BINS,
        "train_total": {
            "n_spectra": int(len(train_df)),
            "n_normalized_smiles": int(train_df["normalized_smiles"].dropna().nunique()),
            "n_metric_keys": int(train_df["metric_key"].dropna().nunique()),
        },
        "by_lib": by_lib,
        "test_example": test_summary,
    }


def run_stage_overlap(
    libs: list[str],
    lib_keys: dict[str, set[str]],
    key_to_libs: dict[str, set[str]],
) -> dict[str, Any]:
    n = len(libs)
    shared = [[0] * n for _ in range(n)]
    jaccard = [[0.0] * n for _ in range(n)]
    for i, la in enumerate(libs):
        sa = lib_keys.get(la, set())
        for j in range(i, n):
            sb = lib_keys.get(libs[j], set())
            inter, union = len(sa & sb), len(sa | sb)
            shared[i][j] = shared[j][i] = inter
            jaccard[i][j] = jaccard[j][i] = (inter / union) if union else 0.0

    unique_only: dict[str, Any] = {}
    mult_by_lib: dict[str, Any] = {}
    for lib in libs:
        s = lib_keys.get(lib, set())
        tot = len(s)
        mc = [0] * len(MULTIPLICITY_BINS)
        uniq = 0
        for k in s:
            m = len(key_to_libs.get(k, ()))
            uniq += int(m == 1)
            mc[min(max(m, 1), len(MULTIPLICITY_BINS)) - 1] += 1
        unique_only[lib] = {"count": uniq, "rate": uniq / tot if tot else 0.0, "total": tot}
        mult_by_lib[lib] = {"counts": mc, "rates": [c / tot if tot else 0.0 for c in mc]}

    npex_set = lib_keys.get(NPEX_LIB, set())
    npex_tot = len(npex_set)
    other_union: set[str] = set()
    pub_union: set[str] = set()
    npex_by_lib: dict[str, Any] = {}
    for lib in libs:
        if lib == NPEX_LIB:
            continue
        s = lib_keys.get(lib, set())
        other_union |= s
        if lib != ENVEDA180_LIB:
            pub_union |= s
        c = len(npex_set & s)
        npex_by_lib[lib] = {"count": c, "rate": c / npex_tot if npex_tot else 0.0}

    in_other, in_pub = len(npex_set & other_union), len(npex_set & pub_union)
    return {
        "libs": libs,
        "shared_counts": shared,
        "jaccard": jaccard,
        "unique_only": unique_only,
        "multiplicity_bins": MULTIPLICITY_BINS,
        "multiplicity_by_lib": mult_by_lib,
        "npex_coverage": {
            "npex_total": npex_tot,
            "in_any_other_count": in_other,
            "in_any_other_rate": in_other / npex_tot if npex_tot else 0.0,
            "in_public_any_count": in_pub,
            "in_public_any_rate": in_pub / npex_tot if npex_tot else 0.0,
            "by_lib": npex_by_lib,
        },
    }


# ---------------------------------------------------------------------------
# RDKit parallel worker & Stage 3 (Chemistry)
# ---------------------------------------------------------------------------


def _init_rdkit_chem_worker() -> None:
    global _WORKER_SMARTS, _WORKER_NP_MODEL, _WORKER_NP_INITIALIZED, _WORKER_FP_GEN
    if _WORKER_SMARTS is not None and _WORKER_NP_INITIALIZED and _WORKER_FP_GEN is not None:
        return
    from rdkit import Chem, RDConfig, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    if _WORKER_FP_GEN is None:
        _WORKER_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    if _WORKER_SMARTS is None:
        _WORKER_SMARTS = [
            (k, None if k == "macrocycle" else Chem.MolFromSmarts(sma))
            for k, _lbl, sma in SMARTS_DEFS
        ]
    if not _WORKER_NP_INITIALIZED:
        _WORKER_NP_INITIALIZED = True
        try:
            np_dir = os.path.join(RDConfig.RDContribDir, "NP_Score")
            if np_dir not in sys.path:
                sys.path.append(np_dir)
            import npscorer  # type: ignore[import-not-found]

            mp_path = os.path.join(np_dir, "publicnp.model.gz")
            _WORKER_NP_MODEL = (
                npscorer.readNPModel(mp_path) if os.path.isfile(mp_path) else npscorer.readNPModel()
            )
        except Exception:
            _WORKER_NP_MODEL = None


def _compute_chem_chunk(
    chunk: list[tuple[str, list[str]]],
) -> list[tuple[str, tuple[Any, ...] | None]]:
    _init_rdkit_chem_worker()
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

    npscorer_mod = None
    if _WORKER_NP_MODEL is not None:
        try:
            import npscorer  # type: ignore[import-not-found]

            npscorer_mod = npscorer
        except Exception:
            npscorer_mod = None

    results: list[tuple[str, tuple[Any, ...] | None]] = []
    for key, smiles_list in chunk:
        mol = None
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                break
        if mol is None:
            results.append((key, None))
            continue
        try:
            ec: dict[str, int] = defaultdict(int)
            for sym, cnt_s in _FORMULA_TOKEN_RE.findall(rdMolDescriptors.CalcMolFormula(mol)):
                ec[sym] += int(cnt_s) if cnt_s else 1
            n_c, n_h, n_n, n_o = ec.get("C", 0), ec.get("H", 0), ec.get("N", 0), ec.get("O", 0)
            n_hal = ec.get("F", 0) + ec.get("Cl", 0) + ec.get("Br", 0) + ec.get("I", 0)

            elem_mask = 0
            for atom in mol.GetAtoms():
                z = atom.GetAtomicNum()
                if z != 1:
                    elem_mask |= 1 << ELEMENT_ATOMIC_NUMS.get(z, 9)

            np_score = math.nan
            if npscorer_mod is not None and _WORKER_NP_MODEL is not None:
                try:
                    np_score = float(npscorer_mod.scoreMol(mol, _WORKER_NP_MODEL))
                except Exception:
                    np_score = math.nan

            smarts_mask = 0
            if _WORKER_SMARTS is not None:
                for b_i, (skey, pat) in enumerate(_WORKER_SMARTS):
                    if skey == "macrocycle":
                        hit = any(len(r) >= 12 for r in mol.GetRingInfo().AtomRings())
                    else:
                        hit = pat is not None and mol.HasSubstructMatch(pat)
                    if hit:
                        smarts_mask |= 1 << b_i

            desc = (
                float(Descriptors.ExactMolWt(mol)),
                float(mol.GetNumHeavyAtoms()),
                (n_h / n_c) if n_c > 0 else math.nan,
                (n_o / n_c) if n_c > 0 else math.nan,
                (n_n / n_c) if n_c > 0 else math.nan,
                float(n_c - (n_h + n_hal) / 2.0 + n_n / 2.0 + 1.0),
                float(rdMolDescriptors.CalcNumRings(mol)),
                float(rdMolDescriptors.CalcNumAromaticRings(mol)),
                float(rdMolDescriptors.CalcFractionCSP3(mol)),
                float(len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))),
                float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                float(rdMolDescriptors.CalcTPSA(mol)),
                float(Crippen.MolLogP(mol)),
                np_score,
            )
            fp = _WORKER_FP_GEN.GetFingerprint(mol)
            results.append((key, (desc, elem_mask, smarts_mask, fp)))
        except Exception:
            results.append((key, None))
    return results


def compute_all_molecules_rdkit(
    keys_ordered: list[str],
    key_to_smiles: dict[str, list[str]],
    quick: bool,
) -> tuple[dict[str, tuple[Any, ...]], int, bool]:
    # Single process on purpose: a fork Pool hangs forever if a worker dies, and forking
    # after pyarrow/BLAS threads have started is not safe.
    _init_rdkit_chem_worker()
    np_avail = _WORKER_NP_MODEL is not None
    items = [(k, key_to_smiles.get(k, [])) for k in keys_ordered]

    mol_cache: dict[str, tuple[Any, ...]] = {}
    n_failed = 0
    ts = time.perf_counter()
    for start in range(0, len(items), PROGRESS_CHUNK):
        for k, res in _compute_chem_chunk(items[start : start + PROGRESS_CHUNK]):
            if res is None:
                n_failed += 1
            else:
                mol_cache[k] = res
        log_progress("rdkit_molecules", min(start + PROGRESS_CHUNK, len(items)), len(items), ts)
    return mol_cache, n_failed, np_avail


def run_stage_chemistry(
    libs: list[str],
    lib_keys: dict[str, set[str]],
    mol_cache: dict[str, tuple[Any, ...]],
    n_failed: int,
    np_available: bool,
) -> dict[str, Any]:
    n_smarts, n_elems = len(SMARTS_DEFS), len(ELEMENTS_LIST)
    n_keys_by_lib: dict[str, int] = {}
    elem_rates: dict[str, list[float]] = {}
    elem_counts: dict[str, list[int]] = {}
    smarts_rates: dict[str, list[float]] = {}
    smarts_counts: dict[str, list[int]] = {}
    vk_by_lib: dict[str, list[list[float]]] = {}

    active_specs = [s for s in DESCRIPTOR_SPECS if s[0] != "np_score" or np_available]
    desc_out = {
        k: {"label": lbl, "unit": unit, "edges": edges.tolist(), "by_lib": {}}
        for k, lbl, unit, edges in active_specs
    }
    d_idx = {s[0]: i for i, s in enumerate(DESCRIPTOR_SPECS)}

    for lib in libs:
        keys = [k for k in lib_keys.get(lib, set()) if k in mol_cache]
        nv = len(keys)
        n_keys_by_lib[lib] = nv
        if nv == 0:
            elem_counts[lib], elem_rates[lib] = [0] * n_elems, [0.0] * n_elems
            smarts_counts[lib], smarts_rates[lib] = [0] * n_smarts, [0.0] * n_smarts
            vk_by_lib[lib] = np.zeros((len(VK_HC_EDGES) - 1, len(VK_OC_EDGES) - 1)).tolist()
            for dk, _, _, edges in active_specs:
                desc_out[dk]["by_lib"][lib] = make_hist(np.empty(0), edges)
            continue

        dmat = np.empty((nv, len(DESCRIPTOR_SPECS)), dtype=np.float64)
        ec = np.zeros(n_elems, dtype=np.int64)
        sc = np.zeros(n_smarts, dtype=np.int64)
        for i, k in enumerate(keys):
            dvals, emask, smask, _fp = mol_cache[k]
            dmat[i, :] = dvals
            for e_i in range(n_elems):
                ec[e_i] += (emask >> e_i) & 1
            for s_i in range(n_smarts):
                sc[s_i] += (smask >> s_i) & 1

        elem_counts[lib], elem_rates[lib] = ec.tolist(), (ec / nv).tolist()
        smarts_counts[lib], smarts_rates[lib] = sc.tolist(), (sc / nv).tolist()
        for dk, _, _, edges in active_specs:
            desc_out[dk]["by_lib"][lib] = make_hist(dmat[:, d_idx[dk]], edges, clamp=True)

        hc, oc = dmat[:, d_idx["h_to_c"]], dmat[:, d_idx["o_to_c"]]
        vm = (
            np.isfinite(hc)
            & np.isfinite(oc)
            & (hc >= VK_HC_EDGES[0])
            & (hc <= VK_HC_EDGES[-1])
            & (oc >= VK_OC_EDGES[0])
            & (oc <= VK_OC_EDGES[-1])
        )
        h2d, _, _ = np.histogram2d(hc[vm], oc[vm], bins=[VK_HC_EDGES, VK_OC_EDGES])
        tot_vk = float(h2d.sum())
        vk_by_lib[lib] = (h2d / tot_vk if tot_vk > 0.0 else h2d).tolist()

    return {
        "libs": libs,
        "n_keys_by_lib": n_keys_by_lib,
        "n_failed_smiles": n_failed,
        "elements": ELEMENTS_LIST,
        "element_rates_by_lib": elem_rates,
        "element_counts_by_lib": elem_counts,
        "descriptors": desc_out,
        "van_krevelen": {
            "oc_edges": VK_OC_EDGES.tolist(),
            "hc_edges": VK_HC_EDGES.tolist(),
            "by_lib": vk_by_lib,
        },
        "smarts": [{"key": k, "label": lbl, "smarts": sma} for k, lbl, sma in SMARTS_DEFS],
        "smarts_rates_by_lib": smarts_rates,
        "smarts_counts_by_lib": smarts_counts,
    }


# ---------------------------------------------------------------------------
# Stage 4 (Chemical Space) & Stage 5 (Nearest Neighbors)
# ---------------------------------------------------------------------------


def run_stage_chemspace(
    libs: list[str],
    lib_keys: dict[str, set[str]],
    key_to_libs: dict[str, set[str]],
    mol_cache: dict[str, tuple[Any, ...]],
    np_available: bool,
    quick: bool,
) -> tuple[dict[str, Any], str]:
    rng = np.random.default_rng(SEED)
    max_per_lib = QUICK_CHEMSPACE_PER_LIB if quick else FULL_CHEMSPACE_PER_LIB
    lib_to_idx = {lib: i for i, lib in enumerate(libs)}

    selected_keys: list[str] = []
    src_libs: list[int] = []
    seen: set[str] = set()
    for lib in libs:
        avail = sorted(k for k in lib_keys.get(lib, set()) if k in mol_cache)
        if not avail:
            continue
        if lib in FULL_SAMPLE_ALL_CHEMSPACE_LIBS or len(avail) <= max_per_lib:
            chosen = avail
        else:
            pick = np.sort(rng.choice(len(avail), size=max_per_lib, replace=False))
            chosen = [avail[int(i)] for i in pick]
        li = lib_to_idx[lib]
        for k in chosen:
            if k not in seen:
                seen.add(k)
                selected_keys.append(k)
                src_libs.append(li)

    n_pts = len(selected_keys)
    if n_pts == 0:
        return {
            "method": "none",
            "libs": libs,
            "n_points": 0,
            "has_np_score": np_available,
            "points": {"x": [], "y": [], "lib_idx": [], "lib_mask": [], "mass": [], "n_rings": []},
        }, "none"

    rows: list[int] = []
    cols: list[int] = []
    lib_masks: list[int] = []
    masses: list[float] = []
    np_scores: list[float | None] = []
    n_rings: list[int] = []
    for i, k in enumerate(selected_keys):
        dvals, _, _, fp = mol_cache[k]
        bits = list(fp.GetOnBits())
        rows.extend([i] * len(bits))
        cols.extend(bits)
        mask = 0
        for ln in key_to_libs.get(k, ()):
            if ln in lib_to_idx:
                mask |= 1 << lib_to_idx[ln]
        lib_masks.append(mask)
        masses.append(round(float(dvals[0]), 2))
        n_rings.append(int(round(dvals[6])))
        if np_available:
            nv = float(dvals[13])
            np_scores.append(round(nv, 3) if math.isfinite(nv) else None)

    X_fp = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_pts, 2048),
        dtype=np.float32,
    )

    if n_pts < 4:
        coords, method = np.zeros((n_pts, 2), dtype=np.float64), "tsne"
    else:
        n_svd = max(2, min(50, n_pts - 1, X_fp.shape[1] - 1))
        X_svd = (
            TruncatedSVD(n_components=n_svd, random_state=SEED)
            .fit_transform(X_fp)
            .astype(np.float32, copy=False)
        )
        print(f"  [chemspace] SVD done, t-SNE on {n_pts:,} points", flush=True)
        # t-SNE only: UMAP (numba) hung for 12 h on the Kaggle CPU image (v1 run).
        tkw: dict[str, Any] = {
            "n_components": 2,
            "perplexity": float(min(30.0, max(2.0, (n_pts - 1) / 3.0))),
            "random_state": SEED,
            "init": "pca" if n_pts > 3 else "random",
            "learning_rate": "auto",
        }
        params = inspect.signature(TSNE.__init__).parameters
        it = 250 if quick else 1000
        if "max_iter" in params:
            tkw["max_iter"] = it
        elif "n_iter" in params:
            tkw["n_iter"] = it
        coords = TSNE(**tkw).fit_transform(X_svd)
        method = "tsne"

    pts: dict[str, Any] = {
        "x": np.round(coords[:, 0], 3).tolist(),
        "y": np.round(coords[:, 1], 3).tolist(),
        "lib_idx": src_libs,
        "lib_mask": lib_masks,
        "mass": masses,
        "n_rings": n_rings,
    }
    if np_available:
        pts["np_score"] = np_scores
    return {
        "method": method,
        "libs": libs,
        "n_points": n_pts,
        "has_np_score": np_available,
        "points": pts,
    }, method


def _nn_worker_chunk(queries: list[tuple[str, Any]]) -> list[tuple[str, float, float, float]]:
    from rdkit import DataStructs

    ref_fps, ref_map = _WORKER_REF_FPS, _WORKER_REF_KEY_TO_IDX
    m_e180, m_pub = _WORKER_MASK_E180, _WORKER_MASK_PUBLIC
    assert ref_fps is not None and ref_map is not None and m_e180 is not None and m_pub is not None
    has_e180, has_pub = bool(np.any(m_e180)), bool(np.any(m_pub))

    out: list[tuple[str, float, float, float]] = []
    for qk, qfp in queries:
        if not ref_fps:
            out.append((qk, math.nan, math.nan, math.nan))
            continue
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(qfp, ref_fps), dtype=np.float32)
        si = ref_map.get(qk)
        if si is not None:
            sims[si] = -1.0
        ma = float(sims.max())
        me = float(sims[m_e180].max()) if has_e180 else -1.0
        mp_v = float(sims[m_pub].max()) if has_pub else -1.0
        out.append(
            (
                qk,
                me if me >= 0 else math.nan,
                mp_v if mp_v >= 0 else math.nan,
                ma if ma >= 0 else math.nan,
            )
        )
    return out


def run_stage_neighbors(
    libs: list[str],
    lib_keys: dict[str, set[str]],
    mol_cache: dict[str, tuple[Any, ...]],
    quick: bool,
) -> dict[str, Any]:
    global _WORKER_REF_FPS, _WORKER_REF_KEY_TO_IDX, _WORKER_MASK_E180, _WORKER_MASK_PUBLIC
    rng = np.random.default_rng(SEED)
    max_q = QUICK_NEIGHBOR_PER_LIB if quick else FULL_NEIGHBOR_PER_LIB

    e180_set = lib_keys.get(ENVEDA180_LIB, set())
    pub_set: set[str] = set()
    for lib in libs:
        if lib not in {ENVEDA180_LIB, NPEX_LIB}:
            pub_set |= lib_keys.get(lib, set())

    ref_keys = sorted(mol_cache.keys())
    ref_fps = [mol_cache[k][3] for k in ref_keys]
    ref_map = {k: i for i, k in enumerate(ref_keys)}
    m_e180 = np.fromiter((k in e180_set for k in ref_keys), dtype=bool, count=len(ref_keys))
    m_pub = np.fromiter((k in pub_set for k in ref_keys), dtype=bool, count=len(ref_keys))

    q_by_lib: dict[str, list[str]] = {}
    uniq_q: set[str] = set()
    for lib in libs:
        avail = sorted(k for k in lib_keys.get(lib, set()) if k in mol_cache)
        if lib == NPEX_LIB or len(avail) <= max_q:
            chosen = avail
        else:
            pick = np.sort(rng.choice(len(avail), size=max_q, replace=False))
            chosen = [avail[int(i)] for i in pick]
        q_by_lib[lib] = chosen
        uniq_q.update(chosen)

    q_items = [(k, mol_cache[k][3]) for k in sorted(uniq_q)]
    _WORKER_REF_FPS, _WORKER_REF_KEY_TO_IDX = ref_fps, ref_map
    _WORKER_MASK_E180, _WORKER_MASK_PUBLIC = m_e180, m_pub

    # Single process (see compute_all_molecules_rdkit); BulkTanimoto is fast enough.
    sim_res: dict[str, tuple[float, float, float]] = {}
    ts = time.perf_counter()
    step = max(1, PROGRESS_CHUNK // 20)
    try:
        for start in range(0, len(q_items), step):
            for qk, me, mp_v, ma in _nn_worker_chunk(q_items[start : start + step]):
                sim_res[qk] = (me, mp_v, ma)
            log_progress("neighbors", min(start + step, len(q_items)), len(q_items), ts)
    finally:
        _WORKER_REF_FPS = _WORKER_REF_KEY_TO_IDX = _WORKER_MASK_E180 = _WORKER_MASK_PUBLIC = None

    ref_names = ["enveda_180", "public", "all_train"]
    by_ref: dict[str, dict[str, Any]] = {r: {} for r in ref_names}
    for r_i, rname in enumerate(ref_names):
        for lib in libs:
            vals = np.array(
                [sim_res[k][r_i] for k in q_by_lib.get(lib, []) if k in sim_res],
                dtype=np.float64,
            )
            vals = vals[np.isfinite(vals)]
            h = make_hist(vals, TANIMOTO_EDGES, clamp=True)
            nv = int(vals.size)
            by_ref[rname][lib] = {
                "n_queries": nv,
                "counts": h["counts"],
                "rates": h["rates"],
                "quantiles": h["quantiles"],
                "ge_070_rate": float(np.mean(vals >= 0.7)) if nv else 0.0,
                "ge_085_rate": float(np.mean(vals >= 0.85)) if nv else 0.0,
            }

    npex_set = lib_keys.get(NPEX_LIB, set())
    nt = len(npex_set)
    ex_e180, ex_pub = len(npex_set & e180_set), len(npex_set & pub_set)
    return {
        "libs": libs,
        "ref_sets": ref_names,
        "ref_labels": {
            "enveda_180": "enveda-180 のみ",
            "public": "公開ライブラリ (enveda 以外)",
            "all_train": "train 全体",
        },
        "ref_sizes": {
            "enveda_180": int(np.sum(m_e180)),
            "public": int(np.sum(m_pub)),
            "all_train": len(ref_keys),
        },
        "edges": TANIMOTO_EDGES.tolist(),
        "npex_exact_in_enveda180": {
            "count": ex_e180,
            "rate": ex_e180 / nt if nt else 0.0,
            "total": nt,
        },
        "npex_exact_in_public": {
            "count": ex_pub,
            "rate": ex_pub / nt if nt else 0.0,
            "total": nt,
        },
        "by_ref": by_ref,
    }


# ---------------------------------------------------------------------------
# Stage 6: Acquisition Conditions
# ---------------------------------------------------------------------------


def run_stage_acquisition(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    libs: list[str],
    all_libs: list[str],
    train_stream: dict[str, Any],
    test_stream: dict[str, Any] | None,
    quick: bool,
) -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {lib: train_df[train_df["ingest_lib"] == lib] for lib in libs}
    if test_df is not None and len(test_df) > 0:
        frames[TEST_LIB_NAME] = test_df

    g_adducts: Counter[str] = Counter()
    g_units: Counter[str] = Counter()
    for lib in all_libs:
        sub = frames.get(lib)
        if sub is None or len(sub) == 0:
            continue
        for k, v in sub["adduct"].map(normalize_str).value_counts().items():
            g_adducts[str(k)] += int(v)
        for k, v in sub["collision_energy_orig_units"].map(normalize_str).value_counts().items():
            g_units[str(k)] += int(v)

    top20_ad = [k for k, _ in g_adducts.most_common(20)]
    top_units = [k for k, _ in g_units.most_common(10)]
    mode_cats = ["positive", "negative", "other"]
    min_bin_n = 1 if quick else 5

    out: dict[str, Any] = {
        "libs": all_libs,
        "train_libs": libs,
        "modes": ION_MODES,
        "adduct_hidden_categories": list(HIDDEN_TEST_ADDUCTS) + ["other"],
        "adduct_hidden_by_lib": {},
        "adduct_top20_categories": top20_ad + ["other"],
        "adduct_top20_by_lib": {},
        "ionization_mode_categories": mode_cats,
        "ionization_mode_by_lib": {},
        "ce_count_categories": CE_COUNT_BINS,
        "ce_count_by_lib": {},
        "single_ce_edges": SINGLE_CE_EDGES.tolist(),
        "single_ce_by_lib": {},
        "ce_unit_categories": top_units + ["other"],
        "ce_units_by_lib": {},
        "log_peaks_edges": LOG_PEAKS_EDGES.tolist(),
        "log_peaks_by_lib": {},
        "log_bpi_edges": LOG_BPI_EDGES.tolist(),
        "log_bpi_by_lib": {},
        "precursor_mz_edges": PRECURSOR_MZ_EDGES.tolist(),
        "precursor_mz_by_lib": {},
        "ppm_error_edges": PPM_ERROR_EDGES.tolist(),
        "ppm_error_by_mode": {m: {} for m in ION_MODES},
        "delta_m_mz_edges": DELTA_M_MZ_EDGES.tolist(),
        "delta_m_by_mode": {m: {} for m in ION_MODES},
        "electron_mass_da": 0.0005486,
    }

    for lib in all_libs:
        sub = frames.get(lib)
        n = int(len(sub)) if sub is not None else 0
        if sub is None or n == 0:
            continue
        ad_vc = sub["adduct"].map(normalize_str).value_counts()
        out["adduct_hidden_by_lib"][lib] = cat_dist(ad_vc, HIDDEN_TEST_ADDUCTS, n, add_other=True)
        out["adduct_top20_by_lib"][lib] = cat_dist(ad_vc, top20_ad, n, add_other=True)

        modes = sub["ionization_mode"].map(normalize_ion_mode)
        out["ionization_mode_by_lib"][lib] = cat_dist(
            modes.value_counts(), mode_cats, n, add_other=False
        )

        src = test_stream if lib == TEST_LIB_NAME else train_stream
        ce_b = src["ce_count_bins_by_lib"].get(lib, [0, 0, 0, 0]) if src else [0, 0, 0, 0]
        ce_t = sum(ce_b)
        out["ce_count_by_lib"][lib] = {
            "n": ce_t,
            "counts": ce_b,
            "rates": [c / ce_t if ce_t else 0.0 for c in ce_b],
        }
        sc_arr = src["single_ce_by_lib"].get(lib, np.empty(0)) if src else np.empty(0)
        out["single_ce_by_lib"][lib] = make_hist(sc_arr, SINGLE_CE_EDGES, clamp=True)

        u_vc = sub["collision_energy_orig_units"].map(normalize_str).value_counts()
        out["ce_units_by_lib"][lib] = cat_dist(u_vc, top_units, n, add_other=True)

        pk_arr = (
            src["num_peaks_by_lib"].get(lib, np.empty(0, dtype=np.int32))
            if src
            else np.empty(0, dtype=np.int32)
        )
        pk_pos = pk_arr[pk_arr > 0]
        log_pk = np.log10(pk_pos.astype(np.float64)) if pk_pos.size else np.empty(0)
        h_pk = make_hist(log_pk, LOG_PEAKS_EDGES)
        h_pk["raw_quantiles"] = safe_quantiles(pk_arr.astype(np.float64))
        h_pk["zero_peak_count"] = int(np.sum(pk_arr <= 0))
        out["log_peaks_by_lib"][lib] = h_pk

        bpi = pd.to_numeric(sub["base_peak_intensity"], errors="coerce").to_numpy(dtype=np.float64)
        bpi_pos = bpi[np.isfinite(bpi) & (bpi > 0.0)]
        h_bpi = make_hist(np.log10(bpi_pos) if bpi_pos.size else np.empty(0), LOG_BPI_EDGES)
        h_bpi["valid_rate"] = float(bpi_pos.size / n)
        out["log_bpi_by_lib"][lib] = h_bpi

        pmz = pd.to_numeric(sub["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64)
        out["precursor_mz_by_lib"][lib] = make_hist(pmz, PRECURSOR_MZ_EDGES, clamp=True)

        if lib != TEST_LIB_NAME and "precursor_error_ppm" in sub.columns:
            ppm = pd.to_numeric(sub["precursor_error_ppm"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            m_arr = modes.to_numpy(dtype=object)
            n_dbins = len(DELTA_M_MZ_EDGES) - 1
            for mode in ION_MODES:
                mm = (m_arr == mode) & np.isfinite(ppm)
                ppm_m = ppm[mm]
                h_ppm = make_hist(ppm_m, PPM_ERROR_EDGES, clamp=False)
                h_ppm["in_range_rate"] = (
                    float(np.mean((ppm_m >= -20.0) & (ppm_m <= 20.0))) if ppm_m.size else 0.0
                )
                out["ppm_error_by_mode"][mode][lib] = h_ppm

                dm_mask = mm & np.isfinite(pmz) & (pmz > 0.0)
                pmz_d, dm_d = pmz[dm_mask], ppm[dm_mask] * pmz[dm_mask] * 1e-6
                p25: list[float | None] = [None] * n_dbins
                p50: list[float | None] = [None] * n_dbins
                p75: list[float | None] = [None] * n_dbins
                cnts = [0] * n_dbins
                if pmz_d.size > 0:
                    bidx = np.searchsorted(DELTA_M_MZ_EDGES, pmz_d, side="right") - 1
                    for b in range(n_dbins):
                        vb = dm_d[bidx == b]
                        cnts[b] = int(vb.size)
                        if vb.size >= min_bin_n:
                            q25, q50, q75 = np.percentile(vb, [25, 50, 75])
                            p25[b], p50[b], p75[b] = float(q25), float(q50), float(q75)
                out["delta_m_by_mode"][mode][lib] = {
                    "n_total": int(pmz_d.size),
                    "counts": cnts,
                    "p25": p25,
                    "p50": p50,
                    "p75": p75,
                }
    return out


# ---------------------------------------------------------------------------
# Stage 7: Spectra Characteristics
# ---------------------------------------------------------------------------


def _nms_select_bins(
    scored_bins: list[tuple[float, int]],
    tol_centida: int = 2,
    exclude_masses: np.ndarray | None = None,
    exclude_tol_da: float = 0.02,
    max_keep: int | None = None,
) -> list[int]:
    """Non-maximum suppression of 0.01 Da bins within +/- tol_centida (default 0.02 Da)."""
    kept: list[int] = []
    for _score, bk in scored_bins:
        if exclude_masses is not None and exclude_masses.size > 0:
            if bool(np.any(np.abs(bk / 100.0 - exclude_masses) <= exclude_tol_da + 1e-9)):
                continue
        if any(abs(bk - prev) <= tol_centida for prev in kept):
            continue
        kept.append(bk)
        if max_keep is not None and len(kept) >= max_keep:
            break
    return kept


def _score_union_bins(
    keys_set: set[int],
    counters: dict[str, Counter[int]],
    n_spec_by_lib: dict[str, int],
    all_libs: list[str],
) -> list[tuple[float, int]]:
    scored: list[tuple[float, int]] = []
    for bk in keys_set:
        mr = max(
            (
                counters[lib].get(bk, 0) / n_spec_by_lib[lib]
                for lib in all_libs
                if n_spec_by_lib.get(lib, 0) > 0
            ),
            default=0.0,
        )
        scored.append((mr, bk))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored


def run_stage_spectra(
    all_libs: list[str],
    sampled_by_lib: dict[str, list[tuple[str, float, float | None, np.ndarray, np.ndarray]]],
) -> dict[str, Any]:
    known_masses = np.array([ms for _nm, ms in KNOWN_NEUTRAL_LOSSES], dtype=np.float64)
    n_known = len(KNOWN_NEUTRAL_LOSSES)
    by_mode: dict[str, Any] = {}

    for mode in ION_MODES:
        mode_by_lib: dict[str, Any] = {}
        known_all: dict[str, np.ndarray] = {}
        loss_all: dict[str, Counter[int]] = {}
        diag_all: dict[str, Counter[int]] = {}
        n_by_lib: dict[str, int] = {}
        u_loss: set[int] = set()
        u_diag: set[int] = set()

        for lib in all_libs:
            rows = [r for r in sampled_by_lib.get(lib, []) if r[0] == mode]
            n_spec = len(rows)
            n_by_lib[lib] = n_spec
            if n_spec == 0:
                mode_by_lib[lib] = {"n_spectra": 0}
                known_all[lib] = np.zeros(n_known, dtype=np.int64)
                loss_all[lib], diag_all[lib] = Counter(), Counter()
                continue

            entropies = np.empty(n_spec, dtype=np.float64)
            pk_ge001 = np.empty(n_spec, dtype=np.float64)
            pk_cum90 = np.empty(n_spec, dtype=np.float64)
            max_ratios: list[float] = []
            prec_ints: list[float] = []
            prec_valid = prec_present = 0
            known_ctr = np.zeros(n_known, dtype=np.int64)
            l_ctr: Counter[int] = Counter()
            d_ctr: Counter[int] = Counter()
            md_h = np.zeros(
                (len(MASS_DEFECT_Y_EDGES) - 1, len(MASS_DEFECT_MZ_EDGES) - 1),
                dtype=np.float64,
            )
            cb_ent: dict[str, list[float]] = {b: [] for b in CE_BANDS}
            cb_pk: dict[str, list[float]] = {b: [] for b in CE_BANDS}
            cb_pk001: dict[str, list[float]] = {b: [] for b in CE_BANDS}

            for i, (_m, pmz, ce_s, mzs, ints) in enumerate(rows):
                npk = mzs.size
                if npk == 0:
                    entropies[i] = pk_ge001[i] = pk_cum90[i] = 0.0
                    continue
                i64 = ints.astype(np.float64, copy=False)
                mx = float(i64.max())
                ni = (i64 / mx) if mx > 0.0 else i64
                si = float(ni.sum())
                ent = float(-np.sum((ni / si) * np.log(ni / si))) if si > 0.0 else 0.0
                entropies[i] = ent
                ng001 = int(np.sum(ni >= 0.01))
                pk_ge001[i] = float(ng001)
                csum = np.cumsum(np.sort(ni)[::-1])
                k90 = int(np.searchsorted(csum, 0.90 * si, side="left")) + 1
                pk_cum90[i] = float(min(k90, npk))

                if ce_s is not None and math.isfinite(ce_s):
                    bn = ce_band_of(ce_s)
                    cb_ent[bn].append(ent)
                    cb_pk[bn].append(float(npk))
                    cb_pk001[bn].append(float(ng001))

                if math.isfinite(pmz) and pmz > 0.0:
                    prec_valid += 1
                    pmask = np.abs(mzs - pmz) <= max(10e-6 * pmz, 0.005)
                    if np.any(pmask):
                        prec_present += 1
                        prec_ints.append(float(ni[pmask].max()))
                    max_ratios.append(float(mzs.max() / pmz))

                    nl_m = ni >= 0.02
                    if np.any(nl_m):
                        ls = pmz - mzs[nl_m]
                        rm = (ls >= 0.5) & (ls <= 300.0)
                        if np.any(rm):
                            ls_v = ls[rm]
                            # Direct match for known losses within +/- 0.005 Da
                            hits = np.any(
                                np.abs(ls_v[:, None] - known_masses[None, :]) <= 0.005,
                                axis=0,
                            )
                            known_ctr += hits.astype(np.int64)
                            # 0.01 Da bins for unknown losses (NMS applied after aggregation)
                            for bk in set(np.rint(ls_v * 100.0).astype(np.int64).tolist()):
                                l_ctr[bk] += 1

                dm = (mzs < 200.0) & (ni >= 0.01)
                if np.any(dm):
                    for db in set(np.rint(mzs[dm] * 100.0).astype(np.int64).tolist()):
                        d_ctr[db] += 1

                mdm = (mzs >= 0.0) & (mzs <= 1200.0)
                if np.any(mdm):
                    ms = mzs[mdm]
                    h2, _, _ = np.histogram2d(
                        ms - np.round(ms),
                        ms,
                        bins=[MASS_DEFECT_Y_EDGES, MASS_DEFECT_MZ_EDGES],
                        weights=ni[mdm],
                    )
                    md_h += h2

            if md_h.sum() > 0.0:
                md_h /= float(md_h.sum())
            known_all[lib] = known_ctr
            loss_all[lib], diag_all[lib] = l_ctr, d_ctr

            # Per-lib top 40 neutral losses (known direct + NMS-filtered unknown)
            lib_known_entries = [
                {
                    "mz": round(ref_m, 4),
                    "name": nm,
                    "known": True,
                    "rate": int(known_ctr[ki]) / n_spec,
                    "count": int(known_ctr[ki]),
                }
                for ki, (nm, ref_m) in enumerate(KNOWN_NEUTRAL_LOSSES)
                if known_ctr[ki] > 0
            ]
            unk_scored_lib = sorted(
                ((cnt / n_spec, bk) for bk, cnt in l_ctr.items()),
                key=lambda t: (-t[0], t[1]),
            )
            unk_kept_lib = _nms_select_bins(
                unk_scored_lib,
                tol_centida=2,
                exclude_masses=known_masses,
                exclude_tol_da=0.02,
                max_keep=40,
            )
            lib_unk_entries = [
                {
                    "mz": round(bk / 100.0, 2),
                    "name": "",
                    "known": False,
                    "rate": l_ctr[bk] / n_spec,
                    "count": int(l_ctr[bk]),
                }
                for bk in unk_kept_lib
            ]
            top40 = sorted(
                lib_known_entries + lib_unk_entries,
                key=lambda d: (-d["rate"], not d["known"], d["mz"]),
            )[:40]
            for bk, _cnt in l_ctr.most_common(80):
                u_loss.add(bk)

            # Per-lib top 30 diagnostic ions with +/- 0.02 Da NMS
            diag_scored_lib = sorted(
                ((cnt / n_spec, bk) for bk, cnt in d_ctr.items()),
                key=lambda t: (-t[0], t[1]),
            )
            diag_kept_lib = _nms_select_bins(diag_scored_lib, tol_centida=2, max_keep=30)
            top30 = [
                {"mz": round(bk / 100.0, 2), "rate": d_ctr[bk] / n_spec, "count": int(d_ctr[bk])}
                for bk in diag_kept_lib
            ]
            for bk, _cnt in d_ctr.most_common(80):
                u_diag.add(bk)

            mode_by_lib[lib] = {
                "n_spectra": n_spec,
                "entropy": make_hist(entropies, ENTROPY_EDGES),
                "n_peaks_ge001": make_hist(pk_ge001, PEAKS_GE001_EDGES),
                "n_peaks_cum90": make_hist(pk_cum90, PEAKS_CUM90_EDGES),
                "precursor_present_rate": prec_present / prec_valid if prec_valid else 0.0,
                "precursor_present_n": prec_present,
                "precursor_valid_n": prec_valid,
                "precursor_rel_int": make_hist(
                    np.asarray(prec_ints, dtype=np.float64), PRECURSOR_REL_INT_EDGES
                ),
                "max_frag_ratio": make_hist(
                    np.asarray(max_ratios, dtype=np.float64), MAX_FRAG_RATIO_EDGES
                ),
                "top_neutral_losses": top40,
                "top_diag_ions": top30,
                "mass_defect_2d": md_h.tolist(),
                "ce_band_stats": {
                    b: {
                        "n": len(cb_ent[b]),
                        "entropy_median": float(np.median(cb_ent[b])) if cb_ent[b] else None,
                        "n_peaks_median": float(np.median(cb_pk[b])) if cb_pk[b] else None,
                        "n_peaks_ge001_median": float(np.median(cb_pk001[b]))
                        if cb_pk001[b]
                        else None,
                    }
                    for b in CE_BANDS
                },
            }

        # Neutral loss heatmap union: known (>= 1% in any lib) first, then top NMS unknown
        known_rows_scored: list[tuple[float, int]] = []
        for ki in range(n_known):
            mr = max(
                (
                    int(known_all[lib][ki]) / n_by_lib[lib]
                    for lib in all_libs
                    if n_by_lib.get(lib, 0) > 0
                ),
                default=0.0,
            )
            if mr >= 0.01:
                known_rows_scored.append((mr, ki))
        known_rows_scored.sort(key=lambda t: (-t[0], KNOWN_NEUTRAL_LOSSES[t[1]][1]))

        nl_items: list[dict[str, Any]] = []
        nl_rates: dict[str, list[float]] = {lib: [] for lib in all_libs}
        for _mr, ki in known_rows_scored:
            nm, ref_m = KNOWN_NEUTRAL_LOSSES[ki]
            nl_items.append({"mz": round(ref_m, 4), "name": nm, "known": True})
            for lib in all_libs:
                ns = n_by_lib.get(lib, 0)
                nl_rates[lib].append(int(known_all[lib][ki]) / ns if ns > 0 else 0.0)

        unk_union_scored = _score_union_bins(u_loss, loss_all, n_by_lib, all_libs)
        unk_union_kept = _nms_select_bins(
            unk_union_scored,
            tol_centida=2,
            exclude_masses=known_masses,
            exclude_tol_da=0.02,
            max_keep=40,
        )
        for bk in unk_union_kept:
            nl_items.append({"mz": round(bk / 100.0, 2), "name": "", "known": False})
            for lib in all_libs:
                ns = n_by_lib.get(lib, 0)
                nl_rates[lib].append(loss_all[lib].get(bk, 0) / ns if ns > 0 else 0.0)

        # Diagnostic ions heatmap union with +/- 0.02 Da NMS
        diag_union_scored = _score_union_bins(u_diag, diag_all, n_by_lib, all_libs)
        diag_union_kept = _nms_select_bins(diag_union_scored, tol_centida=2, max_keep=60)
        diag_items = [{"mz": round(bk / 100.0, 2)} for bk in diag_union_kept]
        diag_rates = {
            lib: [
                diag_all[lib].get(bk, 0) / n_by_lib[lib] if n_by_lib.get(lib, 0) > 0 else 0.0
                for bk in diag_union_kept
            ]
            for lib in all_libs
        }

        by_mode[mode] = {
            "by_lib": mode_by_lib,
            "neutral_loss_union": {"items": nl_items, "rates_by_lib": nl_rates},
            "diag_ion_union": {"items": diag_items, "rates_by_lib": diag_rates},
        }

    return {
        "libs": all_libs,
        "modes": ION_MODES,
        "hist_edges": {
            "entropy": ENTROPY_EDGES.tolist(),
            "n_peaks_ge001": PEAKS_GE001_EDGES.tolist(),
            "n_peaks_cum90": PEAKS_CUM90_EDGES.tolist(),
            "precursor_rel_int": PRECURSOR_REL_INT_EDGES.tolist(),
            "max_frag_ratio": MAX_FRAG_RATIO_EDGES.tolist(),
        },
        "mass_defect_edges": {
            "mz": MASS_DEFECT_MZ_EDGES.tolist(),
            "defect": MASS_DEFECT_Y_EDGES.tolist(),
        },
        "ce_bands": CE_BANDS,
        "known_neutral_losses": [{"name": nm, "mass": ms} for nm, ms in KNOWN_NEUTRAL_LOSSES],
        "by_mode": by_mode,
    }


# ---------------------------------------------------------------------------
# Stage 8: Cross-Library Cosine Similarity
# ---------------------------------------------------------------------------


def prep_cosine_spectrum(
    mzs: np.ndarray, ints: np.ndarray, precursor_mz: float, excl_da: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    if mzs.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if math.isfinite(precursor_mz):
        mask = np.abs(mzs - precursor_mz) > excl_da
        mzs, ints = mzs[mask], ints[mask]
    if mzs.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if mzs.size > COSINE_MAX_PEAKS:
        top = np.argsort(ints, kind="stable")[-COSINE_MAX_PEAKS:]
        mzs, ints = mzs[top], ints[top]
    order = np.argsort(mzs)
    w = np.sqrt(ints[order].astype(np.float64))
    norm = float(np.linalg.norm(w))
    if norm <= 0.0 or not math.isfinite(norm):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return mzs[order], w / norm


def greedy_cosine(
    spec_a: tuple[np.ndarray, np.ndarray],
    spec_b: tuple[np.ndarray, np.ndarray],
    tol_da: float = 0.01,
) -> float:
    mz1, w1 = spec_a
    mz2, w2 = spec_b
    if mz1.size == 0 or mz2.size == 0:
        return 0.0
    los = np.searchsorted(mz2, mz1 - tol_da, side="left")
    his = np.searchsorted(mz2, mz1 + tol_da, side="right")
    pairs = [
        (float(w1[i]) * float(w2[j]), i, j)
        for i in range(mz1.size)
        for j in range(int(los[i]), int(his[i]))
    ]
    if not pairs:
        return 0.0
    pairs.sort(key=lambda t: t[0], reverse=True)
    used1: set[int] = set()
    used2: set[int] = set()
    score = 0.0
    for prod, i, j in pairs:
        if i not in used1 and j not in used2:
            used1.add(i)
            used2.add(j)
            score += prod
    return min(1.0, float(score))


def _summarize_dce(buckets: dict[str, list[float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b in DELTA_CE_BANDS:
        vals = buckets.get(b, [])
        if vals:
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            out[b] = {
                "n_pairs": len(vals),
                "p25": float(q25),
                "p50": float(q50),
                "p75": float(q75),
            }
        else:
            out[b] = {"n_pairs": 0, "p25": None, "p50": None, "p75": None}
    return out


def run_stage_crosslib(
    libs: list[str],
    npex_related_rows: list[dict[str, Any]],
    e180_baseline_rows: list[dict[str, Any]],
    quick: bool,
) -> dict[str, Any]:
    partner_libs = [lib for lib in libs if lib != NPEX_LIB]
    npex_specs: list[dict[str, Any]] = []
    # (metric_key, mode, partner lib) -> raw rows; spectra are prepared lazily (only if picked)
    other_raw: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    prepped: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _spec_of(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        rid = id(row)
        if rid not in prepped:
            prepped[rid] = prep_cosine_spectrum(row["mzs"], row["ints"], row["precursor_mz"])
        return prepped[rid]

    for row in npex_related_rows:
        if row["lib"] == NPEX_LIB:
            npex_specs.append(
                {
                    "lib": row["lib"],
                    "metric_key": row["metric_key"],
                    "mode": row["mode"],
                    "adduct": row["adduct"],
                    "ce_list": row["ce_list"],
                    "ce_single": row["ce_single"],
                    "spec": _spec_of(row),
                }
            )
        else:
            other_raw[(row["metric_key"], row["mode"], row["lib"])].append(row)

    cap_rng = np.random.default_rng(SEED)

    def _pick(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        if len(rows) <= cap:
            return rows
        idx = np.sort(cap_rng.choice(len(rows), size=cap, replace=False))
        return [rows[int(i)] for i in idx]

    def _candidates(ns: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for plib in partner_libs:
            rows = other_raw.get((ns["metric_key"], ns["mode"], plib))
            if not rows:
                continue
            same = [r for r in rows if r["adduct"] == ns["adduct"]]
            other = [r for r in rows if r["adduct"] != ns["adduct"]]
            for r in _pick(same, CROSSLIB_MAX_SAME_ADDUCT) + _pick(
                other, CROSSLIB_MAX_OTHER_ADDUCT
            ):
                out.append(
                    {
                        "lib": plib,
                        "adduct": r["adduct"],
                        "ce_single": r["ce_single"],
                        "spec": _spec_of(r),
                    }
                )
        return out

    modes_k = ("all_adducts", "same_adduct")
    max_cos: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in modes_k}
    matched_k: dict[str, dict[str, set[str]]] = {m: defaultdict(set) for m in modes_k}
    any_other: dict[str, list[float]] = {m: [] for m in modes_k}
    dce_ov: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in modes_k}
    dce_bl: dict[str, dict[str, dict[str, list[float]]]] = {
        m: defaultdict(lambda: defaultdict(list)) for m in modes_k
    }

    ts = time.perf_counter()
    n_pairs = 0
    n_done = 0
    truncated = False
    for ns in npex_specs:
        if time.perf_counter() - ts > CROSSLIB_TIME_BUDGET_S:
            truncated = True
            break
        n_done += 1
        if n_done % 100 == 0:
            log_progress(f"crosslib pairs={n_pairs:,}", n_done, len(npex_specs), ts)
        cands = _candidates(ns)
        n_pairs += len(cands)
        if not cands:
            continue
        best: dict[str, dict[str, float]] = {"all_adducts": {}, "same_adduct": {}}
        for cs in cands:
            sim = greedy_cosine(ns["spec"], cs["spec"])
            plib = cs["lib"]
            same = cs["adduct"] == ns["adduct"]
            if sim > best["all_adducts"].get(plib, -1.0):
                best["all_adducts"][plib] = sim
            if same and sim > best["same_adduct"].get(plib, -1.0):
                best["same_adduct"][plib] = sim
            if ns["ce_single"] is not None and cs["ce_single"] is not None:
                band = delta_ce_band_of(abs(ns["ce_single"] - cs["ce_single"]))
                dce_ov["all_adducts"][band].append(sim)
                dce_bl["all_adducts"][plib][band].append(sim)
                if same:
                    dce_ov["same_adduct"][band].append(sim)
                    dce_bl["same_adduct"][plib][band].append(sim)
        for mk in modes_k:
            if best[mk]:
                any_other[mk].append(max(best[mk].values()))
                for plib, val in best[mk].items():
                    max_cos[mk][plib].append(val)
                    matched_k[mk][plib].add(ns["metric_key"])

    npex_vs_lib: dict[str, dict[str, Any]] = {}
    for mk in modes_k:
        npex_vs_lib[mk] = {}
        for plib in partner_libs:
            h = make_hist(np.asarray(max_cos[mk].get(plib, []), dtype=np.float64), COSINE_EDGES)
            npex_vs_lib[mk][plib] = {
                "n_spectra": h["n"],
                "n_keys": len(matched_k[mk].get(plib, set())),
                "counts": h["counts"],
                "rates": h["rates"],
                "quantiles": h["quantiles"],
            }

    # Within-npex baseline
    npex_grp: dict[tuple[str, str, str], list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for ns in npex_specs:
        npex_grp[(ns["metric_key"], ns["mode"], ns["adduct"])].append(ns["spec"])
    w_npex = [
        greedy_cosine(sp[i], sp[j])
        for sp in npex_grp.values()
        for i in range(len(sp))
        for j in range(i + 1, len(sp))
    ]
    h_npex = make_hist(np.asarray(w_npex, dtype=np.float64), COSINE_EDGES)

    # Within-enveda-180 baseline
    e180_grp: dict[tuple[str, str, str], list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for row in e180_baseline_rows:
        e180_grp[(row["metric_key"], row["mode"], row["adduct"])].append(
            prep_cosine_spectrum(row["mzs"], row["ints"], row["precursor_mz"])
        )
    rng = np.random.default_rng(SEED)
    cand_p: list[tuple[tuple[str, str, str], int, int]] = []
    for gk, sp in e180_grp.items():
        if len(sp) < 2:
            continue
        gp = [(gk, i, j) for i in range(len(sp)) for j in range(i + 1, len(sp))]
        if len(gp) > 15:
            gp = [gp[int(k)] for k in rng.choice(len(gp), size=15, replace=False)]
        cand_p.extend(gp)
    max_p = QUICK_E180_BASELINE_PAIRS if quick else FULL_E180_BASELINE_PAIRS
    if len(cand_p) > max_p:
        cand_p = [cand_p[int(k)] for k in rng.choice(len(cand_p), size=max_p, replace=False)]
    e180_sims = [greedy_cosine(e180_grp[g][i], e180_grp[g][j]) for g, i, j in cand_p]
    h_e180 = make_hist(np.asarray(e180_sims, dtype=np.float64), COSINE_EDGES)

    # npex per-molecule composition
    npex_by_k: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ns in npex_specs:
        npex_by_k[ns["metric_key"]].append(ns)
    n_nk = len(npex_by_k)
    k_cnts = np.array([len(v) for v in npex_by_k.values()], dtype=np.int64)
    spk_c, spk_r = bin_spectra_per_key(k_cnts, "npex")
    ad_ctr: Counter[str] = Counter(
        " · ".join(sorted({s["adduct"] for s in v})) for v in npex_by_k.values()
    )
    ce_ctr: Counter[str] = Counter(
        " · ".join(sorted({format_ce_signature(s["ce_list"]) for s in v}))
        for v in npex_by_k.values()
    )

    return {
        "partner_libs": partner_libs,
        "sampling": {
            "max_same_adduct_per_lib": CROSSLIB_MAX_SAME_ADDUCT,
            "max_other_adduct_per_lib": CROSSLIB_MAX_OTHER_ADDUCT,
            "max_peaks": COSINE_MAX_PEAKS,
            "n_npex_processed": n_done,
            "n_npex_total": len(npex_specs),
            "n_pairs": n_pairs,
            "truncated": truncated,
        },
        "edges": COSINE_EDGES.tolist(),
        "delta_ce_bands": DELTA_CE_BANDS,
        "npex_vs_lib": npex_vs_lib,
        "npex_vs_any_other": {
            mk: make_hist(np.asarray(any_other[mk], dtype=np.float64), COSINE_EDGES)
            for mk in modes_k
        },
        "delta_ce": {
            mk: {
                "overall": _summarize_dce(dce_ov[mk]),
                "by_lib": {p: _summarize_dce(dce_bl[mk].get(p, {})) for p in partner_libs},
            }
            for mk in modes_k
        },
        "within_lib_baseline": {
            "npex_same_adduct": {
                "n_pairs": h_npex["n"],
                "counts": h_npex["counts"],
                "rates": h_npex["rates"],
                "quantiles": h_npex["quantiles"],
            },
            "enveda180_same_adduct": {
                "n_pairs": h_e180["n"],
                "counts": h_e180["counts"],
                "rates": h_e180["rates"],
                "quantiles": h_e180["quantiles"],
            },
        },
        "npex_composition": {
            "n_keys": n_nk,
            "n_spectra": len(npex_specs),
            "spectra_per_key_min": int(k_cnts.min()) if n_nk else 0,
            "spectra_per_key_max": int(k_cnts.max()) if n_nk else 0,
            "spectra_per_key_mean": float(k_cnts.mean()) if n_nk else 0.0,
            "spectra_per_key_median": float(np.median(k_cnts)) if n_nk else 0.0,
            "spectra_per_key_bins": NPEX_SPECTRA_PER_KEY_BINS,
            "spectra_per_key_counts": spk_c,
            "spectra_per_key_rates": spk_r,
            "adduct_combos_top15": [
                {"pattern": p, "count": int(c), "rate": c / n_nk if n_nk else 0.0}
                for p, c in ad_ctr.most_common(15)
            ],
            "ce_combos_top15": [
                {"pattern": p, "count": int(c), "rate": c / n_nk if n_nk else 0.0}
                for p, c in ce_ctr.most_common(15)
            ],
        },
    }


# ---------------------------------------------------------------------------
# Stage 9: Public Privacy / Leak Verification Check
# ---------------------------------------------------------------------------


def _collect_json_strings(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                out.add(k)
            _collect_json_strings(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_json_strings(item, out)


def verify_public_safety(
    written_files: list[Path],
    forbidden_smiles: set[str],
    forbidden_ik14: set[str],
    forbidden_mkeys: set[str],
) -> None:
    """Re-read all output JSON files; delete outputs and raise if any identifier leaks."""
    smiles_check = forbidden_smiles - STATIC_CHEMICAL_LABELS
    leaks: list[tuple[str, int]] = []
    for path in written_files:
        if not path.is_file():
            continue
        strings: set[str] = set()
        _collect_json_strings(json.loads(path.read_text(encoding="utf-8")), strings)
        hits = (strings & smiles_check) | (strings & forbidden_ik14) | (strings & forbidden_mkeys)
        if hits:
            leaks.append((path.name, len(hits)))
    if leaks:
        for path in written_files:
            if path.is_file():
                try:
                    path.unlink()
                except OSError:
                    pass
        detail = ", ".join(f"{fn} ({cnt} hit(s))" for fn, cnt in leaks)
        raise RuntimeError(f"Public safety check FAILED — deleted outputs. Collisions: {detail}")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def _run_stage(
    name: str,
    fn: Callable[[], Any],
    stage_seconds: dict[str, float],
    errors: list[dict[str, str]],
    t0: float,
    out_path: Path | None = None,
    written_files: list[Path] | None = None,
    ndigits: int = 4,
) -> Any:
    ts = time.perf_counter()
    log_stage(f"Stage '{name}' start", t0)
    faulthandler.dump_traceback_later(STAGE_TIMEOUT_S, exit=True)
    try:
        res = fn()
        if out_path is not None:
            write_json(out_path, res, ndigits=ndigits)
            if written_files is not None:
                written_files.append(out_path)
        stage_seconds[name] = time.perf_counter() - ts
        log_stage(f"Stage '{name}' complete ({stage_seconds[name]:.1f}s)", t0)
        return res
    except Exception as exc:
        stage_seconds[name] = time.perf_counter() - ts
        errors.append({"stage": name, "error": short_traceback(exc)})
        log_stage(f"Stage '{name}' FAILED: {exc}", t0)
        return None
    finally:
        faulthandler.cancel_dump_traceback_later()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CASMI 2026 public EDA aggregation pipeline")
    parser.add_argument("--input-root", type=str, default="/kaggle/input")
    parser.add_argument("--out", type=str, default="/kaggle/working/viz")
    parser.add_argument("--quick", action="store_true", help="Smaller samples & fewer iterations")
    args, _ = parser.parse_known_args(argv)

    t0 = time.perf_counter()
    input_root, out_dir, quick = Path(args.input_root), Path(args.out), bool(args.quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_stage(f"Starting build_eda (input={input_root}, out={out_dir}, quick={quick})", t0)

    ensure_rdkit(input_root)
    import rdkit

    rdkit_version = str(getattr(rdkit, "__version__", "unknown"))
    log_stage(f"RDKit ready: {rdkit_version}", t0)

    train_path = find_input_file(input_root, "train.parquet")
    structures_path = find_input_file(input_root, "structures.parquet")
    test_path = find_input_file(input_root, "test.parquet")
    if train_path is None:
        raise FileNotFoundError(f"train.parquet not found under {input_root}")
    if structures_path is None:
        raise FileNotFoundError(f"structures.parquet not found under {input_root}")

    t_load = time.perf_counter()
    smiles_to_key, key_to_smiles, all_smiles, all_ik14, all_mkeys = load_structures(structures_path)
    train_df = read_parquet_selected(
        train_path,
        [
            "ingest_lib",
            "normalized_smiles",
            "adduct",
            "ionization_mode",
            "instrument_type",
            "precursor_mz",
            "base_peak_intensity",
            "precursor_error_ppm",
            "collision_energy_orig_units",
        ],
    )
    train_df["ingest_lib"] = train_df["ingest_lib"].map(normalize_str)
    train_df["normalized_smiles"] = train_df["normalized_smiles"].map(
        lambda x: str(x) if x is not None and not (isinstance(x, float) and math.isnan(x)) else None
    )
    train_df["metric_key"] = train_df["normalized_smiles"].map(smiles_to_key)

    test_df = (
        read_parquet_selected(
            test_path,
            [
                "molecule_id",
                "spectrum_id",
                "adduct",
                "ionization_mode",
                "instrument_type",
                "precursor_mz",
                "base_peak_intensity",
                "collision_energy_orig_units",
            ],
        )
        if test_path is not None
        else None
    )

    libs = order_libs(set(train_df["ingest_lib"].dropna().unique().tolist()))
    all_libs = list(libs) + ([TEST_LIB_NAME] if test_df is not None and len(test_df) > 0 else [])
    lib_colors = build_color_map(all_libs)

    valid_lm = train_df.dropna(subset=["metric_key"])[
        ["ingest_lib", "metric_key"]
    ].drop_duplicates()
    lib_keys: dict[str, set[str]] = {lib: set() for lib in libs}
    key_to_libs: dict[str, set[str]] = defaultdict(set)
    for lv, mk in zip(
        valid_lm["ingest_lib"].tolist(), valid_lm["metric_key"].tolist(), strict=False
    ):
        lib_keys.setdefault(lv, set()).add(mk)
        key_to_libs[mk].add(lv)

    stage_seconds: dict[str, float] = {"load_metadata": time.perf_counter() - t_load}
    errors: list[dict[str, str]] = []
    written: list[Path] = []
    log_stage(
        f"Loaded metadata: {len(train_df):,} train rows, {len(key_to_libs):,} keys, "
        f"{len(libs)} libs",
        t0,
    )

    _run_stage(
        "overview",
        lambda: run_stage_overview(train_df, test_df, libs),
        stage_seconds,
        errors,
        t0,
        out_dir / "overview.json",
        written,
    )
    _run_stage(
        "overlap",
        lambda: run_stage_overlap(libs, lib_keys, key_to_libs),
        stage_seconds,
        errors,
        t0,
        out_dir / "overlap.json",
        written,
    )

    rd_res = _run_stage(
        "rdkit_molecules",
        lambda: compute_all_molecules_rdkit(sorted(key_to_libs.keys()), key_to_smiles, quick),
        stage_seconds,
        errors,
        t0,
    )
    mol_cache, n_failed, np_avail = rd_res if rd_res is not None else ({}, 0, False)

    _run_stage(
        "chemistry",
        lambda: run_stage_chemistry(libs, lib_keys, mol_cache, n_failed, np_avail),
        stage_seconds,
        errors,
        t0,
        out_dir / "chemistry.json",
        written,
        ndigits=5,
    )

    embedding_method: str | None = None
    chemspace_n_pts = 0
    cs_res = _run_stage(
        "chemspace",
        lambda: run_stage_chemspace(libs, lib_keys, key_to_libs, mol_cache, np_avail, quick),
        stage_seconds,
        errors,
        t0,
    )
    if cs_res is not None:
        cs_data, embedding_method = cs_res
        chemspace_n_pts = int(cs_data["n_points"])
        p_cs = out_dir / "chemspace.json"
        write_json(p_cs, cs_data, ndigits=4)
        written.append(p_cs)

    _run_stage(
        "neighbors",
        lambda: run_stage_neighbors(libs, lib_keys, mol_cache, quick),
        stage_seconds,
        errors,
        t0,
        out_dir / "neighbors.json",
        written,
    )
    mol_cache.clear()
    gc.collect()

    def _do_stream() -> tuple[dict[str, Any], dict[str, Any] | None]:
        target = QUICK_SPECTRA_PER_LIB if quick else FULL_SPECTRA_PER_LIB
        lcnt = train_df["ingest_lib"].value_counts().to_dict()
        probs = {
            lib: 1.0 if lib == NPEX_LIB else min(1.0, target / max(1, int(lcnt.get(lib, 0))))
            for lib in libs
        }
        e180_mask = (train_df["ingest_lib"] == ENVEDA180_LIB) & train_df["metric_key"].notna()
        e180_sub = train_df[e180_mask][["metric_key", "ionization_mode", "adduct"]].copy()
        e180_keys: set[str] = set()
        if len(e180_sub) > 0:
            e180_sub["m"] = e180_sub["ionization_mode"].map(normalize_ion_mode)
            e180_sub["a"] = e180_sub["adduct"].map(normalize_str)
            gc_s = e180_sub.groupby(["metric_key", "m", "a"]).size()
            mk_list = sorted(set(gc_s[gc_s >= 2].index.get_level_values(0).tolist()))
            max_k = QUICK_E180_BASELINE_KEYS if quick else FULL_E180_BASELINE_KEYS
            if len(mk_list) > max_k:
                pick = np.random.default_rng(SEED).choice(len(mk_list), size=max_k, replace=False)
                e180_keys = {mk_list[int(i)] for i in pick}
            else:
                e180_keys = set(mk_list)
        rng_s = np.random.default_rng(SEED)
        tr_s = stream_parquet_peaks(
            train_path, False, smiles_to_key, probs, lib_keys.get(NPEX_LIB, set()), e180_keys, rng_s
        )
        te_s = (
            stream_parquet_peaks(test_path, True, {}, {TEST_LIB_NAME: 1.0}, set(), set(), rng_s)
            if test_path is not None and test_df is not None and len(test_df) > 0
            else None
        )
        return tr_s, te_s

    stream_res = _run_stage("stream_peaks", _do_stream, stage_seconds, errors, t0)
    empty_stream: dict[str, Any] = {
        "num_peaks_by_lib": {},
        "ce_count_bins_by_lib": {},
        "single_ce_by_lib": {},
        "sampled_spectra": {},
        "npex_related_rows": [],
        "e180_baseline_rows": [],
    }
    train_stream, test_stream = stream_res if stream_res is not None else (empty_stream, None)

    _run_stage(
        "acquisition",
        lambda: run_stage_acquisition(
            train_df, test_df, libs, all_libs, train_stream, test_stream, quick
        ),
        stage_seconds,
        errors,
        t0,
        out_dir / "acquisition.json",
        written,
    )

    sampled_all = dict(train_stream.get("sampled_spectra", {}))
    if test_stream is not None:
        sampled_all.update(test_stream.get("sampled_spectra", {}))
    _run_stage(
        "spectra",
        lambda: run_stage_spectra(all_libs, sampled_all),
        stage_seconds,
        errors,
        t0,
        out_dir / "spectra.json",
        written,
        ndigits=5,
    )
    _run_stage(
        "crosslib",
        lambda: run_stage_crosslib(
            libs,
            train_stream.get("npex_related_rows", []),
            train_stream.get("e180_baseline_rows", []),
            quick,
        ),
        stage_seconds,
        errors,
        t0,
        out_dir / "crosslib.json",
        written,
    )

    meta_data = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "quick_mode": quick,
        "rdkit_version": rdkit_version,
        "embedding_method": embedding_method,
        "np_score_available": np_avail,
        "stage_seconds": stage_seconds,
        "total_seconds": time.perf_counter() - t0,
        "sample_counts": {
            "train_spectra": int(len(train_df)),
            "test_spectra": int(len(test_df)) if test_df is not None else 0,
            "unique_metric_keys": len(key_to_libs),
            "chemspace_points": chemspace_n_pts,
            "spectra_sampled_by_lib": {lib: len(sampled_all.get(lib, [])) for lib in all_libs},
            "npex_related_spectra": len(train_stream.get("npex_related_rows", [])),
            "enveda180_baseline_spectra": len(train_stream.get("e180_baseline_rows", [])),
        },
        "libs": libs,
        "all_libs": all_libs,
        "lib_colors": lib_colors,
        "default_visible_libs": [lib for lib in DEFAULT_VISIBLE_LIBS if lib in all_libs],
        "hidden_test": HIDDEN_TEST_CONSTANTS,
        "errors": errors,
    }
    meta_path = out_dir / "meta.json"
    write_json(meta_path, meta_data, ndigits=4)
    written.append(meta_path)

    # Stage 9: Public privacy check (fatal if any identifier leaks)
    t_priv = time.perf_counter()
    verify_public_safety(written, all_smiles, all_ik14, all_mkeys)
    total_mb = sum(p.stat().st_size for p in written if p.is_file()) / (1024 * 1024)
    log_stage(
        f"Stage 9 (public safety check) PASSED ({time.perf_counter() - t_priv:.2f}s). "
        f"Outputs: {len(written)} files, {total_mb:.2f} MB, errors={len(errors)}",
        t0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
