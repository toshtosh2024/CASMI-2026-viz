"""Synthetic LC-MS/MS dataset generator for tests and local visualization preview.

Never imported by build_eda.py. Produces competition-compatible train.parquet,
test.parquet, and structures.parquet using handwritten real molecules and
reproducible random spectra.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

DEFAULT_TEST_LIBS = ["enveda-180", "gnps", "enveda-np-examples", "riken"]

ALL_SAMPLE_LIBS = [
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
]

# 34 real, chemically diverse molecules covering all descriptor ranges & SMARTS flags
SYNTHETIC_MOLECULES: list[tuple[str, str, str]] = [
    # (name, smiles, chemical_group: "np" | "drug" | "shared")
    ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "shared"),
    ("theobromine", "Cn1cnc2c1c(=O)[nH]c(=O)n2C", "shared"),
    ("quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "np"),
    ("apigenin", "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "np"),
    ("genistein", "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12", "np"),
    ("glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "shared"),
    (
        "rutin",
        "C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)"
        "[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@H](O)[C@H]1O",
        "np",
    ),
    (
        "vitexin",
        "O=c1cc(-c2ccc(O)cc2)oc2c([C@@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)c(O)cc(O)c12",
        "np",
    ),
    ("coumarin", "O=c1ccc2ccccc2o1", "np"),
    ("scopoletin", "COc1cc2ccc(=O)oc2cc1O", "np"),
    (
        "cholesterol",
        "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",
        "np",
    ),
    ("estradiol", "C[C@]12CC[C@H]3[C@@H](CCc4cc(O)ccc43)[C@@H]1CC[C@@H]2O", "shared"),
    ("tryptophan", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O", "shared"),
    ("serotonin", "NCCc1c[nH]c2ccc(O)cc12", "shared"),
    ("quinine", "C=C[C@H]1CN2CC[C@H]1C[C@H]2[C@H](O)c1ccnc2ccc(OC)cc12", "np"),
    ("papaverine", "COc1ccc(Cc2nccc3cc(OC)c(OC)cc23)cc1OC", "np"),
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", "drug"),
    ("acetaminophen", "CC(=O)Nc1ccc(O)cc1", "drug"),
    ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C", "drug"),
    ("ephedrine", "CN[C@@H](C)[C@H](O)c1ccccc1", "shared"),
    ("choline", "C[N+](C)(C)CCO", "shared"),
    ("acetylcholine", "CC(=O)OCC[N+](C)(C)C", "shared"),
    ("sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", "drug"),
    ("chloramphenicol", "O=C(NC(CO)C(O)c1ccc([N+](=O)[O-])cc1)C(Cl)Cl", "drug"),
    ("fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", "drug"),
    ("indomethacin", "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", "drug"),
    ("amp", "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O", "shared"),
    ("indoxyl_sulfate", "O=S(=O)(O)Oc1c[nH]c2ccccc12", "shared"),
    ("tridecanolide", "O=C1CCCCCCCCCCCCO1", "np"),
    (
        "chlorogenic_acid",
        "O=C(O)[C@]1(O)C[C@@H](O)[C@@H](O)[C@H](OC(=O)/C=C/c2ccc(O)c(O)c2)C1",
        "np",
    ),
    ("resveratrol", "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1", "np"),
    ("curcumin", "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O", "np"),
    ("atropine", "CN1[C@H]2CC[C@@H]1C[C@H](OC(=O)[C@H](CO)c1ccccc1)C2", "shared"),
    ("gallic_acid", "O=C(O)c1cc(O)c(O)c(O)c1", "np"),
]

ADDUCT_MASS_SHIFTS: dict[str, tuple[float, str]] = {
    "[M+H]+": (1.007276, "positive"),
    "[M+NH4]+": (18.034374, "positive"),
    "[M-H2O+H]+": (-17.003288, "positive"),
    "[M-2H2O+H]+": (-35.013853, "positive"),
    "[M+Na]+": (22.989218, "positive"),
    "[M+K]+": (38.963158, "positive"),
    "[M-H]-": (-1.007276, "negative"),
    "[M-H2O-H]-": (-19.017841, "negative"),
    "[M+CH2O2-H]-": (44.998201, "negative"),
    "[M+Cl]-": (34.969402, "negative"),
    "[2M+H]+": (1.007276, "positive"),
}

LIB_INSTRUMENTS: dict[str, list[str | None]] = {
    "enveda-np-examples": ["Bruker timsTOF Pro"],
    "enveda-180": ["Bruker timsTOF Pro", "timsTOF HT"],
    "pluskal_ms2": ["Orbitrap Exploris 240", "Q-Exactive Orbitrap"],
    "riken": ["LC-ESI-QTOF", "TripleTOF 5600"],
    "gnps": ["Q-Exactive", "LC-ESI-QTOF", "timsTOF", None],
    "massbank": ["LC-ESI-QTOF", "LC-ESI-ITFT", "Orbitrap"],
    "mona": ["LC-ESI-QTOF", "Q-Exactive", None],
    "spectraverse": ["Orbitrap", "QTOF"],
    "msdial": ["LC-ESI-QTOF", "TripleTOF 6600"],
    "drug_plus": ["Orbitrap Fusion", "Q-Exactive"],
    "masaryk": ["Q-Exactive Plus", "LC-ESI-QTOF"],
}

COMMON_LOSSES = [18.0106, 27.9949, 43.9898, 46.0055, 17.0265, 32.0262, 162.0528, 146.0579]
DIAG_IONS = [69.03, 85.03, 91.05, 105.03, 119.05, 121.03, 137.02, 147.04, 153.02, 163.04]


def _mol_base_fragments(metric_key: str, exact_mw: float) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic characteristic fragment peaks per molecule for realistic cosine."""
    digest = hashlib.sha256(metric_key.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little") % (2**32)
    mrng = np.random.default_rng(seed_int)
    n_base = int(mrng.integers(8, 18))
    hi = max(80.0, exact_mw - 15.0)
    mzs = np.sort(mrng.uniform(55.0, hi, size=n_base))
    ints = mrng.uniform(0.15, 1.0, size=n_base)
    return mzs, ints


def _simulate_spectrum(
    metric_key: str,
    exact_mw: float,
    precursor_mz: float,
    ce_val: float,
    lib: str,
    rng: np.random.Generator,
) -> tuple[list[float], list[float]]:
    base_mzs, base_ints = _mol_base_fragments(metric_key, exact_mw)
    # Higher CE shifts intensity toward lower m/z fragments
    mz_frac = np.clip(base_mzs / max(precursor_mz, 100.0), 0.05, 1.0)
    ce_scale = np.exp(-((ce_val - 30.0) / 35.0) * (mz_frac - 0.5))
    ints = base_ints * ce_scale * rng.uniform(0.65, 1.35, size=base_mzs.size)
    mzs = base_mzs + rng.normal(0.0, 0.0018, size=base_mzs.size)

    extra_mzs: list[float] = []
    extra_ints: list[float] = []

    # Add known neutral-loss peaks
    n_nl = int(rng.integers(2, 5))
    for loss in rng.choice(COMMON_LOSSES, size=n_nl, replace=False):
        frag = precursor_mz - float(loss)
        if frag > 40.0:
            extra_mzs.append(frag + float(rng.normal(0.0, 0.0008)))
            extra_ints.append(float(rng.uniform(0.08, 0.75)))

    # Add diagnostic low-mass ions
    for dion in rng.choice(DIAG_IONS, size=int(rng.integers(1, 4)), replace=False):
        if float(dion) < precursor_mz - 5.0:
            extra_mzs.append(float(dion) + float(rng.normal(0.0, 0.001)))
            extra_ints.append(float(rng.uniform(0.04, 0.45)))

    # Precursor ion peak (stronger at low CE)
    if rng.random() < (0.85 if ce_val <= 25.0 else 0.45):
        extra_mzs.append(precursor_mz + float(rng.normal(0.0, 0.0005)))
        p_int = rng.uniform(0.2, 1.0) if ce_val <= 25.0 else rng.uniform(0.03, 0.4)
        extra_ints.append(float(p_int))

    # Small noise peaks (more noise in gnps/mona, cleaner in enveda/pluskal)
    n_noise = int(rng.integers(5, 25 if lib in {"gnps", "mona", "msdial"} else 14))
    noise_mzs = rng.uniform(50.0, max(120.0, precursor_mz + 2.0), size=n_noise)
    noise_ints = rng.uniform(0.003, 0.06, size=n_noise)

    all_mzs = np.concatenate([mzs, np.asarray(extra_mzs), noise_mzs])
    all_ints = np.concatenate([ints, np.asarray(extra_ints), noise_ints])
    valid = (all_mzs > 10.0) & (all_ints > 0.0)
    all_mzs, all_ints = all_mzs[valid], all_ints[valid]

    order = np.argsort(all_mzs)
    all_mzs = np.round(all_mzs[order], 5)
    all_ints = all_ints[order]
    mx = float(all_ints.max()) if all_ints.size > 0 else 1.0
    all_ints = np.round(all_ints / mx, 5)
    return all_mzs.tolist(), all_ints.tolist()


def generate_synthetic_dataset(
    out_dir: str | Path,
    n_spectra: int = 200,
    n_test_spectra: int = 40,
    libs: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate train.parquet, test.parquet, and structures.parquet in out_dir."""
    RDLogger.DisableLog("rdApp.*")
    rng = np.random.default_rng(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    lib_list = list(libs) if libs is not None else list(DEFAULT_TEST_LIBS)

    # Canonicalize molecules with RDKit
    mols: list[dict[str, Any]] = []
    for _name, raw_smi, group in SYNTHETIC_MOLECULES:
        mol = Chem.MolFromSmiles(raw_smi)
        assert mol is not None, f"Invalid synthetic SMILES: {raw_smi}"
        can_smi = Chem.MolToSmiles(mol)
        ik = Chem.MolToInchiKey(mol)
        ik14 = ik[:14]
        mols.append(
            {
                "normalized_smiles": can_smi,
                "inchikey": ik,
                "inchikey14": ik14,
                "metric_key": ik14,
                "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
                "exact_mw": float(Descriptors.ExactMolWt(mol)),
                "group": group,
            }
        )

    # Assign molecule pools per library with realistic overlap & chemical bias
    np_mols = [m for m in mols if m["group"] in {"np", "shared"}]
    drug_mols = [m for m in mols if m["group"] in {"drug", "shared"}]
    lib_pools: dict[str, list[dict[str, Any]]] = {}
    for lib in lib_list:
        if lib == "enveda-np-examples":
            lib_pools[lib] = np_mols[: min(14, len(np_mols))]
        elif lib == "enveda-180":
            lib_pools[lib] = drug_mols + np_mols[:6]
        elif lib in {"riken", "gnps"}:
            lib_pools[lib] = np_mols + drug_mols[:4]
        elif lib == "drug_plus":
            lib_pools[lib] = drug_mols
        else:
            lib_pools[lib] = mols

    # Allocate spectrum counts across libraries (ensure every lib has decent coverage)
    base_weights = {
        "enveda-180": 0.30,
        "enveda-np-examples": 0.18,
        "gnps": 0.16,
        "riken": 0.14,
        "pluskal_ms2": 0.12,
        "massbank": 0.08,
        "mona": 0.07,
        "spectraverse": 0.05,
        "msdial": 0.05,
        "drug_plus": 0.04,
        "masaryk": 0.03,
    }
    w = np.array([base_weights.get(lib, 0.05) for lib in lib_list], dtype=np.float64)
    w /= w.sum()
    lib_counts = np.maximum(12, np.round(w * n_spectra).astype(int))
    diff = n_spectra - int(lib_counts.sum())
    lib_counts[0] = max(12, lib_counts[0] + diff)

    adduct_names = list(ADDUCT_MASS_SHIFTS.keys())
    adduct_probs = np.array([0.42, 0.07, 0.06, 0.02, 0.09, 0.03, 0.18, 0.04, 0.04, 0.03, 0.02])
    adduct_probs /= adduct_probs.sum()

    train_rows: list[dict[str, Any]] = []
    struct_libs: dict[str, set[str]] = {m["normalized_smiles"]: set() for m in mols}
    struct_spec_cnt: dict[str, int] = {m["normalized_smiles"]: 0 for m in mols}

    for lib, cnt in zip(lib_list, lib_counts.tolist(), strict=False):
        pool = lib_pools[lib]
        inst_choices = LIB_INSTRUMENTS.get(lib, ["LC-ESI-QTOF"])
        for i in range(cnt):
            # Ensure repeated molecules with same adduct for crosslib & within-lib baselines
            m = pool[i % len(pool)] if i < len(pool) * 2 else pool[int(rng.integers(len(pool)))]
            if i < len(pool) * 2 and lib in {"enveda-np-examples", "enveda-180"}:
                adduct = "[M+H]+" if (i % len(pool)) % 3 != 0 else "[M-H]-"
            else:
                adduct = str(rng.choice(adduct_names, p=adduct_probs))
            shift, mode = ADDUCT_MASS_SHIFTS[adduct]
            pmz = max(55.0, m["exact_mw"] + shift)
            if adduct == "[2M+H]+":
                pmz = 2.0 * m["exact_mw"] + shift

            # Realistic CE patterns
            ce_roll = rng.random()
            if ce_roll < 0.70:
                ce_single = float(rng.choice([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]))
                ce_list: list[float] | None = [ce_single]
                ce_orig = f"{int(ce_single)}"
                ce_units = "eV"
            elif ce_roll < 0.90:
                ce_list = [10.0, 20.0, 40.0]
                ce_single = 25.0
                ce_orig = "10;20;40"
                ce_units = "eV"
            elif ce_roll < 0.96:
                ce_list = [10.0, 20.0, 40.0, 60.0]
                ce_single = 35.0
                ce_orig = "ramp 10-60"
                ce_units = "NCE"
            else:
                ce_list = []
                ce_single = 30.0
                ce_orig = ""
                ce_units = None

            mzs, ints = _simulate_spectrum(m["metric_key"], m["exact_mw"], pmz, ce_single, lib, rng)
            bpi = (
                None
                if (lib == "gnps" and rng.random() < 0.35)
                else float(10.0 ** rng.uniform(3.0, 7.5))
            )
            inst = inst_choices[int(rng.integers(len(inst_choices)))]

            # Add subtle mode-dependent electron-mass-like drift in some libs
            drift_da = 0.00055 if (lib == "gnps" and mode == "positive") else 0.0
            ppm_err = float(rng.normal(0.0, 3.2) + (drift_da / pmz) * 1e6)

            train_rows.append(
                {
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": ints,
                    "base_peak_intensity": bpi,
                    "adduct": adduct,
                    "ionization_mode": mode,
                    "instrument_type": inst,
                    "precursor_mz": round(pmz, 5),
                    "collision_energy_ev": ce_list,
                    "collision_energy_orig": ce_orig,
                    "collision_energy_orig_units": ce_units,
                    "normalized_smiles": m["normalized_smiles"],
                    "inchikey": m["inchikey"],
                    "inchikey14": m["inchikey14"],
                    "molecular_formula": m["molecular_formula"],
                    "ingest_lib": lib,
                    "adduct_orig": adduct,
                    "precursor_error_ppm": round(ppm_err, 4),
                    "num_peaks": len(mzs),
                }
            )
            struct_libs[m["normalized_smiles"]].add(lib)
            struct_spec_cnt[m["normalized_smiles"]] += 1

    # Synthetic test.parquet (mimicking hidden test timsTOF properties)
    test_rows: list[dict[str, Any]] = []
    test_mols = np_mols[: min(12, len(np_mols))]
    ht_adducts = [a for a in adduct_names if a != "[2M+H]+"]
    for i in range(n_test_spectra):
        mol_idx = i % len(test_mols)
        m = test_mols[mol_idx]
        adduct = str(rng.choice(ht_adducts))
        shift, mode = ADDUCT_MASS_SHIFTS[adduct]
        pmz = max(55.0, m["exact_mw"] + shift)
        ce_val = float(rng.choice([15.0, 30.0, 45.0]))
        ce_list = [ce_val] if rng.random() < 0.75 else [15.0, 30.0, 45.0]
        mzs, ints = _simulate_spectrum(
            m["metric_key"], m["exact_mw"], pmz, ce_val, "enveda-np-examples", rng
        )
        test_rows.append(
            {
                "molecule_id": f"mol_{mol_idx:04d}",
                "spectrum_id": f"spec_{i:05d}",
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": ints,
                "base_peak_intensity": float(10.0 ** rng.uniform(4.0, 7.0)),
                "adduct": adduct,
                "ionization_mode": mode,
                "instrument_type": "Bruker timsTOF Pro",
                "precursor_mz": round(pmz, 5),
                "collision_energy_ev": ce_list,
                "collision_energy_orig": str(ce_val),
                "collision_energy_orig_units": "eV",
            }
        )

    # structures.parquet (1 row per normalized_smiles)
    struct_rows = [
        {
            "normalized_smiles": m["normalized_smiles"],
            "inchikey14": m["inchikey14"],
            "metric_key": m["metric_key"],
            "metric_key_fallback": False,
            "libs": sorted(struct_libs[m["normalized_smiles"]]),
            "n_spectra": struct_spec_cnt[m["normalized_smiles"]],
        }
        for m in mols
        if struct_spec_cnt[m["normalized_smiles"]] > 0
    ]

    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(train_rows), preserve_index=False),
        out_path / "train.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(test_rows), preserve_index=False),
        out_path / "test.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(struct_rows), preserve_index=False),
        out_path / "structures.parquet",
    )

    return {
        "smiles": [r["normalized_smiles"] for r in struct_rows],
        "inchikey14": [r["inchikey14"] for r in struct_rows],
        "metric_key": [r["metric_key"] for r in struct_rows],
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_structures": len(struct_rows),
    }
