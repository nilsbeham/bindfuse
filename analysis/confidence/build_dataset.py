#!/usr/bin/env python3
"""
Assemble the per-PDB analysis table for structural-confidence vs experimental-ΔG.

Joins three sources on PDB id:
  1. logs/prediction_log_ppikb_stage1.csv  -> structural confidence metrics
     (append-only retry journal: a PDB is DONE if it has any DONE row, otherwise
      an ERROR-only entry that is excluded from correlation but kept for bias check)
  2. ppikb_stage1_input.csv                -> linear/cyclic, bond_type, lengths
  3. Affinity Dataset(branch).xlsx (ppi_research) -> experimental affinity strings,
     parsed to ΔG and median-aggregated per PDB.

ΔG parsing REUSES the exact logic in ppikb_boltzina_pipeline.py by AST-extracting
the pure functions from its source (the module's top-level imports pull in the
full torch/boltz stack, so it cannot be imported cheaply; extracting the specific
FunctionDef/Assign nodes runs the real source verbatim and cannot diverge).
"""
from __future__ import annotations
import ast, math, re, json
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl

BASE = Path("/home/nilsbeham/Desktop/ppikb_structural_confidence_vs_affinity")
PIPELINE = Path("/home/nilsbeham/boltz2_project/ppikb_boltzina_pipeline.py")
LOG = BASE / "logs" / "prediction_log_ppikb_stage1.csv"
INPUT = BASE / "ppikb_stage1_input.csv"
XLSX = BASE / "Affinity Dataset(branch).xlsx"
SHEET = "ppi_research"
OUT = BASE / "analysis"
OUT.mkdir(exist_ok=True)

CONF_METRICS = ["confidence", "ptm", "iptm", "plddt", "complex_iplddt",
                "receptor_ptm", "peptide_ptm", "receptor_plddt", "peptide_plddt"]


# ── reuse ΔG-parsing logic from the pipeline (AST extraction, no heavy import) ──
def load_parse_functions():
    src = PIPELINE.read_text()
    tree = ast.parse(src)
    want = {"_UNIT_TO_M", "_RT_LN10_KCAL", "_CONC_RE", "_PK_RE", "_KA_RE",
            "_dg_from_kd_molar", "parse_experimental_affinity"}
    picked = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want:
            picked.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & want:
                picked.append(node)
    mod = ast.Module(body=picked, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"re": re, "math": math}
    exec(compile(mod, str(PIPELINE), "exec"), ns)
    # sanity: exactly the two callables we need are present
    assert callable(ns["parse_experimental_affinity"]) and callable(ns["_dg_from_kd_molar"])
    return ns["parse_experimental_affinity"]


parse_experimental_affinity = load_parse_functions()
# self-test against the documented worked examples in the pipeline docstring
for raw, exp in [("IC50=1 nM", 1.364*math.log10(1e-9)), ("pKd=6.8", 1.364*math.log10(10**-6.8))]:
    got = float(parse_experimental_affinity(raw))
    assert abs(got - exp) < 1e-6, (raw, got, exp)
print("[ok] reused parse_experimental_affinity from pipeline (AST-extracted, self-test passed)")


# ── 1. prediction log: resolve per-PDB status ─────────────────────────────────
log = pd.read_csv(LOG, dtype=str)
log["PDB"] = log["PDB"].str.strip().str.upper()
n_rows, n_pdb = len(log), log["PDB"].nunique()

done = log[log["status"] == "DONE"].copy()
assert done["PDB"].is_unique, "expected one DONE row per PDB"
done_pdbs = set(done["PDB"])
# ERROR-only = PDBs that never reached DONE
all_pdbs = set(log["PDB"])
error_only_pdbs = {p for p in all_pdbs if p not in done_pdbs}
# each error-only PDB: keep a representative (last) error message
err_rows = log[log["PDB"].isin(error_only_pdbs) & (log["status"] == "ERROR")]
err_msg = err_rows.groupby("PDB")["error_message"].last()

for m in CONF_METRICS + ["best_bond_dist_A"]:
    done[m] = pd.to_numeric(done[m], errors="coerce")

print(f"[log] rows={n_rows} unique_pdb={n_pdb} DONE={len(done_pdbs)} ERROR_only={len(error_only_pdbs)}")
assert len(done_pdbs) == 1524 and len(error_only_pdbs) == 115, "coverage mismatch vs task spec"


# ── 2. input CSV metadata ─────────────────────────────────────────────────────
inp = pd.read_csv(INPUT, dtype=str)
inp["PDB"] = inp["PDB"].str.strip().str.upper()
inp = inp.drop_duplicates("PDB", keep="first")
inp["receptor_len"] = inp["receptor_seq"].fillna("").str.len()
inp["peptide_len"] = pd.to_numeric(inp["peptide_len_hint"], errors="coerce")   # xlsx-annotated length (appendix convention)
inp["modeled_len"] = pd.to_numeric(inp["modeled_len"], errors="coerce")
meta = inp.set_index("PDB")[["linear_cyclic", "bond_type", "cyclic_flag",
                             "peptide_len", "modeled_len", "receptor_len",
                             "length_mismatch"]]


# ── 3. xlsx experimental affinity -> median ΔG per PDB ─────────────────────────
wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
ws = wb[SHEET]
rows = ws.iter_rows(values_only=True)
header = [str(h).strip() if h is not None else "" for h in next(rows)]
hi = {h: i for i, h in enumerate(header)}
pdb_i, aff_i = hi["PDB_ID"], hi["Affinity"]
raw_by_pdb: dict[str, list[str]] = {}
for r in rows:
    if r is None:
        continue
    pdb = str(r[pdb_i]).strip().upper() if r[pdb_i] else ""
    aff = str(r[aff_i]).strip() if r[aff_i] else ""
    if not pdb:
        continue
    raw_by_pdb.setdefault(pdb, []).append(aff)
wb.close()

dg_rows = []
for pdb, raws in raw_by_pdb.items():
    dgs, kept = [], []
    for rw in raws:
        s = parse_experimental_affinity(rw)
        if s:
            dgs.append(float(s)); kept.append(rw)
    dg_rows.append({
        "PDB": pdb,
        "n_measurements": len(raws),
        "n_parsed": len(dgs),
        "experimental_dg": float(np.median(dgs)) if dgs else np.nan,
        "experimental_dg_spread": (float(np.max(dgs) - np.min(dgs)) if len(dgs) > 1 else 0.0),
        "affinity_raw_all": " | ".join(raws),
    })
aff = pd.DataFrame(dg_rows).set_index("PDB")
print(f"[xlsx] unique_pdb={len(aff)} with_parseable_dg={aff['experimental_dg'].notna().sum()} "
      f"multi_measurement={(aff['n_measurements']>1).sum()}")


# ── 4. master table (DONE entries) ────────────────────────────────────────────
master = done.set_index("PDB")[CONF_METRICS + ["best_bond_dist_A"]].join(meta, how="left").join(aff, how="left")
master = master.reset_index()
master.to_csv(OUT / "joined_data.csv", index=False)

has_dg = master["experimental_dg"].notna()
print(f"[master] DONE={len(master)} with_experimental_dg={has_dg.sum()} "
      f"without={(~has_dg).sum()}")

# ── error-only table for bias check ───────────────────────────────────────────
err = pd.DataFrame(index=sorted(error_only_pdbs))
err = err.join(meta, how="left")
err["error_message"] = err_msg
err.index.name = "PDB"
err.reset_index().to_csv(OUT / "error_only_entries.csv", index=False)
print(f"[error-only] {len(err)} entries written")

print("\nSaved joined_data.csv and error_only_entries.csv")
