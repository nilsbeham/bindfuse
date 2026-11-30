#!/usr/bin/env python3
"""Build a peptide-protein affinity dataset with sequences from ChEMBL + UniProt (+RCSB).

Start fresh: existing cache files are deleted at startup unless --resume is passed.
"""
import os
import sys
import time
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
from chembl_webresource_client.new_client import new_client

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ACT_CACHE = "_cache_activities.csv"
MOL_CACHE = "_cache_molecules.csv"
OUT_LOCAL = "./chembl_peptide_affinity_enriched.csv"
OUT_SHARED = "/mnt/user-data/outputs/chembl_peptide_affinity_enriched.csv"
UNIPROT_ERR_LOG = "uniprot_fetch_errors.log"

STD_TYPES = ["IC50", "Ki", "Kd", "EC50"]
TARGET_TYPES = ["SINGLE PROTEIN", "PROTEIN COMPLEX"]
BATCH = 500
RESUME = "--resume" in sys.argv  # spec: load checkpoints if present; default is fresh start

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("build_peptide_affinity.log")],
)
log = logging.getLogger("build")
# Silence the chembl client's per-request chatter so progress stays legible
for noisy in ("chembl_webresource_client", "requests", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "peptide-affinity-builder/1.0"})


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def http_get(url, **kw):
    """GET with one retry after 5s. Returns Response or None."""
    for attempt in (1, 2):
        try:
            return SESSION.get(url, timeout=60, **kw)
        except Exception as e:
            if attempt == 1:
                log.warning("GET failed (%s), retrying in 5s: %s", e, url)
                time.sleep(5)
            else:
                log.error("GET failed permanently: %s (%s)", url, e)
                return None


def http_post(url, payload):
    for attempt in (1, 2):
        try:
            return SESSION.post(url, json=payload, timeout=60)
        except Exception as e:
            if attempt == 1:
                log.warning("POST failed (%s), retrying in 5s: %s", e, url)
                time.sleep(5)
            else:
                log.error("POST failed permanently: %s (%s)", url, e)
                return None


# ---------------------------------------------------------------------------
# Step 1: activities (molecule-first)
# ---------------------------------------------------------------------------
def step1_activities():
    if RESUME and os.path.exists(ACT_CACHE):
        log.info("[Step 1] Loading cached activities from %s", ACT_CACHE)
        return pd.read_csv(ACT_CACHE)

    log.info("[Step 1] Querying molecules: molecule_type=Protein, mw_freebase<=5000")
    mol = new_client.molecule
    mqs = mol.filter(molecule_type="Protein", mw_freebase__lte=5000).only(["molecule_chembl_id"])
    mol_ids = []
    for rec in mqs:
        mid = rec.get("molecule_chembl_id")
        if mid:
            mol_ids.append(mid)
    mol_ids = sorted(set(mol_ids))
    log.info("[Step 1] %d peptide-sized molecules collected", len(mol_ids))

    act = new_client.activity
    rows = []
    fields = ["activity_id", "molecule_chembl_id", "target_chembl_id", "assay_chembl_id",
              "standard_type", "standard_value", "standard_units", "standard_relation",
              "pchembl_value", "document_chembl_id"]
    nb = (len(mol_ids) + BATCH - 1) // BATCH
    for bi, batch in enumerate(chunks(mol_ids, BATCH), 1):
        for attempt in (1, 2):
            try:
                aqs = act.filter(
                    molecule_chembl_id__in=batch,
                    standard_type__in=STD_TYPES,
                    standard_relation="=",
                    standard_value__isnull=False,
                ).only(fields)
                for a in aqs:
                    rows.append({f: a.get(f) for f in fields})
                break
            except Exception as e:
                if attempt == 1:
                    log.warning("[Step 1] batch %d/%d failed (%s), retry in 5s", bi, nb, e)
                    time.sleep(5)
                else:
                    log.error("[Step 1] batch %d/%d failed permanently: %s", bi, nb, e)
        if bi % 5 == 0 or bi == nb:
            log.info("[Step 1] activity batch %d/%d, rows so far: %d", bi, nb, len(rows))

    df = pd.DataFrame(rows, columns=fields)
    df.to_csv(ACT_CACHE, index=False)
    log.info("[Step 1] %d activity rows -> %s", len(df), ACT_CACHE)
    return df


# ---------------------------------------------------------------------------
# Step 2: molecule metadata
# ---------------------------------------------------------------------------
def step2_molecules(mol_ids):
    if RESUME and os.path.exists(MOL_CACHE):
        log.info("[Step 2] Loading cached molecules from %s", MOL_CACHE)
        return pd.read_csv(MOL_CACHE)

    mol = new_client.molecule
    rows = []
    nb = (len(mol_ids) + BATCH - 1) // BATCH
    for bi, batch in enumerate(chunks(mol_ids, BATCH), 1):
        for attempt in (1, 2):
            try:
                mqs = mol.filter(molecule_chembl_id__in=batch).only(
                    ["molecule_chembl_id", "molecule_structures", "molecule_properties"])
                for m in mqs:
                    struct = m.get("molecule_structures") or {}
                    props = m.get("molecule_properties") or {}
                    rows.append({
                        "molecule_chembl_id": m.get("molecule_chembl_id"),
                        "canonical_smiles": struct.get("canonical_smiles"),
                        "heavy_atoms": props.get("heavy_atoms"),
                        "mw_freebase": props.get("mw_freebase"),
                        "molecular_formula": props.get("full_molformula"),
                    })
                break
            except Exception as e:
                if attempt == 1:
                    log.warning("[Step 2] batch %d/%d failed (%s), retry in 5s", bi, nb, e)
                    time.sleep(5)
                else:
                    log.error("[Step 2] batch %d/%d failed permanently: %s", bi, nb, e)
        if bi % 5 == 0 or bi == nb:
            log.info("[Step 2] molecule batch %d/%d, rows so far: %d", bi, nb, len(rows))

    df = pd.DataFrame(rows, columns=[
        "molecule_chembl_id", "canonical_smiles", "heavy_atoms",
        "mw_freebase", "molecular_formula"])
    df.to_csv(MOL_CACHE, index=False)
    log.info("[Step 2] %d molecules -> %s", len(df), MOL_CACHE)
    return df


# ---------------------------------------------------------------------------
# Step 3: target metadata (filter + expand accessions)
# ---------------------------------------------------------------------------
def step3_targets(target_ids):
    tgt = new_client.target
    rows = []
    nb = (len(target_ids) + BATCH - 1) // BATCH
    for bi, batch in enumerate(chunks(target_ids, BATCH), 1):
        for attempt in (1, 2):
            try:
                tqs = tgt.filter(target_chembl_id__in=batch).only(
                    ["target_chembl_id", "pref_name", "target_type",
                     "organism", "target_components"])
                for t in tqs:
                    accs = [c.get("accession") for c in (t.get("target_components") or [])
                            if c.get("accession")]
                    rows.append({
                        "target_chembl_id": t.get("target_chembl_id"),
                        "pref_name": t.get("pref_name"),
                        "target_type": t.get("target_type"),
                        "organism": t.get("organism"),
                        "uniprot_accession": ";".join(accs) if accs else None,
                    })
                break
            except Exception as e:
                if attempt == 1:
                    log.warning("[Step 3] batch %d/%d failed (%s), retry in 5s", bi, nb, e)
                    time.sleep(5)
                else:
                    log.error("[Step 3] batch %d/%d failed permanently: %s", bi, nb, e)
        if bi % 5 == 0 or bi == nb:
            log.info("[Step 3] target batch %d/%d, rows so far: %d", bi, nb, len(rows))

    df = pd.DataFrame(rows, columns=[
        "target_chembl_id", "pref_name", "target_type", "organism", "uniprot_accession"])
    df = df[df["target_type"].isin(TARGET_TYPES)].copy()
    log.info("[Step 3] %d targets pass SINGLE PROTEIN / PROTEIN COMPLEX filter", len(df))
    return df


# ---------------------------------------------------------------------------
# Step 4: peptide sequences from ChEMBL biotherapeutic endpoint
# ---------------------------------------------------------------------------
import re
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
PEPTIDE_BLOCK = re.compile(r"PEPTIDE\d+\{([^}]*)\}")


def fetch_biotherapeutic(chembl_id):
    # ChEMBL exposes no `sequence` field for these small synthetic peptides; the peptide
    # identity is in `helm_notation` (e.g. PEPTIDE1{[Boc_F].A.L.V.I.[H_OMe]}).
    url = f"https://www.ebi.ac.uk/chembl/api/data/biotherapeutic/{chembl_id}?format=json"
    r = http_get(url)
    if r is None or r.status_code != 200:
        return chembl_id, None
    try:
        return chembl_id, r.json().get("helm_notation")
    except Exception:
        return chembl_id, None


def parse_helm_to_oneletter(helm):
    """Parse PEPTIDE blocks of a HELM string into a one-letter sequence.

    '.'-separated monomers: bare standard residue -> letter; '[...]' or non-standard -> 'X'.
    Multiple peptide chains joined with '/'.
    """
    if not isinstance(helm, str) or not helm:
        return None
    chains = []
    for body in PEPTIDE_BLOCK.findall(helm):
        seq = []
        for tok in body.split("."):
            tok = tok.strip()
            if not tok:
                continue
            seq.append(tok if (len(tok) == 1 and tok in STANDARD_AA) else "X")
        if seq:
            chains.append("".join(seq))
    return "/".join(chains) if chains else None


def step4_peptide_sequences(mol_ids):
    log.info("[Step 4] Fetching HELM/peptide sequences for %d molecules (8 workers)", len(mol_ids))
    out = {}
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_biotherapeutic, m): m for m in mol_ids}
        for fut in as_completed(futs):
            mid, seq = fut.result()
            out[mid] = seq
            done += 1
            if done % 1000 == 0:
                log.info("[Step 4] %d/%d done, %d HELM found",
                         done, len(mol_ids), sum(1 for v in out.values() if v))
    log.info("[Step 4] %d peptide HELM strings found", sum(1 for v in out.values() if v))
    return out


# ---------------------------------------------------------------------------
# Step 5: receptor sequences from UniProt
# ---------------------------------------------------------------------------
def step5_receptor_sequences(accessions):
    log.info("[Step 5] Fetching UniProt records for %d accessions", len(accessions))
    out = {}
    for i, acc in enumerate(accessions, 1):
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
        r = http_get(url)
        rec = {"receptor_sequence": None, "protein_name": None,
               "gene_name": None, "organism_uniprot": None}
        if r is not None and r.status_code == 200:
            try:
                j = r.json()
                rec["receptor_sequence"] = (j.get("sequence") or {}).get("value")
                rec["protein_name"] = (((j.get("proteinDescription") or {})
                                        .get("recommendedName") or {})
                                       .get("fullName") or {}).get("value")
                genes = j.get("genes") or []
                if genes:
                    rec["gene_name"] = (genes[0].get("geneName") or {}).get("value")
                rec["organism_uniprot"] = (j.get("organism") or {}).get("scientificName")
            except Exception as e:
                with open(UNIPROT_ERR_LOG, "a") as fh:
                    fh.write(f"{acc}\tparse_error\t{e}\n")
        else:
            code = r.status_code if r is not None else "no_response"
            with open(UNIPROT_ERR_LOG, "a") as fh:
                fh.write(f"{acc}\thttp_{code}\n")
        out[acc] = rec
        if i % 100 == 0:
            log.info("[Step 5] %d/%d accessions, %d with sequence",
                     i, len(accessions), sum(1 for v in out.values() if v["receptor_sequence"]))
        time.sleep(0.3)
    log.info("[Step 5] %d accessions with receptor sequence",
             sum(1 for v in out.values() if v["receptor_sequence"]))
    return out


# ---------------------------------------------------------------------------
# Step 6: optional PDB lookup via RCSB
# ---------------------------------------------------------------------------
def fetch_best_pdb(accession):
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                        "operator": "exact_match",
                        "value": accession,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": 3, "to": 50, "include_lower": True, "include_upper": True},
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": 1},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
            "results_content_type": ["experimental"],
        },
    }
    r = http_post(url, query)
    if r is None or r.status_code != 200:
        return None, None
    try:
        j = r.json()
        results = j.get("result_set") or []
        if not results:
            return None, None
        pdb_id = results[0]["identifier"]
    except Exception:
        return None, None
    # fetch resolution from entry endpoint
    er = http_get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
    resolution = None
    if er is not None and er.status_code == 200:
        try:
            rc = (er.json().get("rcsb_entry_info") or {}).get("resolution_combined")
            if rc:
                resolution = rc[0]
        except Exception:
            pass
    return pdb_id, resolution


def step6_pdb(accessions):
    log.info("[Step 6] RCSB lookup for %d accessions (with receptor sequence)", len(accessions))
    out = {}
    for i, acc in enumerate(accessions, 1):
        pdb_id, res = fetch_best_pdb(acc)
        out[acc] = {"pdb_id": pdb_id, "resolution_A": res}
        if i % 50 == 0:
            log.info("[Step 6] %d/%d, %d with pdb",
                     i, len(accessions), sum(1 for v in out.values() if v["pdb_id"]))
        time.sleep(0.2)
    log.info("[Step 6] %d accessions with a PDB hit",
             sum(1 for v in out.values() if v["pdb_id"]))
    return out


# ---------------------------------------------------------------------------
# Step 7: assemble
# ---------------------------------------------------------------------------
def main():
    if not RESUME:
        for f in (ACT_CACHE, MOL_CACHE):
            if os.path.exists(f):
                os.remove(f)
                log.info("Removed stale cache %s (fresh start)", f)
        if os.path.exists(UNIPROT_ERR_LOG):
            os.remove(UNIPROT_ERR_LOG)

    act = step1_activities()
    if act.empty:
        log.error("No activities found; aborting.")
        return

    mol_ids = sorted(act["molecule_chembl_id"].dropna().unique().tolist())
    target_ids = sorted(act["target_chembl_id"].dropna().unique().tolist())

    moldf = step2_molecules(mol_ids)
    tgtdf = step3_targets(target_ids)

    # Drop activities whose target failed the type filter
    act = act[act["target_chembl_id"].isin(set(tgtdf["target_chembl_id"]))].copy()
    log.info("[merge] %d activity rows remain after target-type filter", len(act))

    # Merge molecule + target metadata
    df = act.merge(moldf, on="molecule_chembl_id", how="left")
    df = df.merge(tgtdf, on="target_chembl_id", how="left")

    # Expand semicolon-joined UniProt accessions into separate rows
    df["uniprot_accession"] = df["uniprot_accession"].fillna("")
    df["uniprot_accession"] = df["uniprot_accession"].str.split(";")
    df = df.explode("uniprot_accession", ignore_index=True)
    df["uniprot_accession"] = df["uniprot_accession"].replace("", None)
    log.info("[merge] %d rows after expanding multi-accession targets", len(df))

    # Step 4: peptide sequences
    pep = step4_peptide_sequences(mol_ids)
    df["peptide_sequence"] = df["molecule_chembl_id"].map(pep)  # raw HELM notation
    df["peptide_seq_1letter"] = df["molecule_chembl_id"].map(
        {k: parse_helm_to_oneletter(v) for k, v in pep.items()})

    # Step 5: receptor sequences
    accs = sorted([a for a in df["uniprot_accession"].dropna().unique() if a])
    uni = step5_receptor_sequences(accs)
    df["receptor_sequence"] = df["uniprot_accession"].map(
        lambda a: uni.get(a, {}).get("receptor_sequence") if a else None)
    df["protein_name"] = df["uniprot_accession"].map(
        lambda a: uni.get(a, {}).get("protein_name") if a else None)
    df["gene_name"] = df["uniprot_accession"].map(
        lambda a: uni.get(a, {}).get("gene_name") if a else None)
    df["organism"] = df["uniprot_accession"].map(
        lambda a: uni.get(a, {}).get("organism_uniprot") if a else None)

    # Step 6: PDB only for accessions with a receptor sequence
    pdb_accs = sorted(df.loc[df["receptor_sequence"].notna(), "uniprot_accession"]
                      .dropna().unique().tolist())
    pdb = step6_pdb(pdb_accs)
    df["pdb_id"] = df["uniprot_accession"].map(
        lambda a: pdb.get(a, {}).get("pdb_id") if a else None)
    df["resolution_A"] = df["uniprot_accession"].map(
        lambda a: pdb.get(a, {}).get("resolution_A") if a else None)

    # Final column order
    cols = ["molecule_chembl_id", "target_chembl_id", "uniprot_accession",
            "standard_type", "standard_value", "standard_units", "pchembl_value",
            "canonical_smiles", "heavy_atoms", "mw_freebase", "molecular_formula",
            "peptide_sequence", "peptide_seq_1letter",
            "receptor_sequence", "protein_name", "gene_name",
            "organism", "target_type", "pdb_id", "resolution_A"]
    df = df[cols]

    df.to_csv(OUT_LOCAL, index=False)
    log.info("Saved %d rows to %s", len(df), OUT_LOCAL)
    try:
        os.makedirs(os.path.dirname(OUT_SHARED), exist_ok=True)
        df.to_csv(OUT_SHARED, index=False)
        log.info("Also saved to %s", OUT_SHARED)
    except OSError as e:
        log.warning("Could not write shared copy %s: %s (kept local copy only)", OUT_SHARED, e)

    print_summary(df)


def print_summary(df):
    n = len(df)
    def pct(x):
        return f"{100*x/n:.1f}" if n else "0.0"
    tt = df.drop_duplicates("target_chembl_id")["target_type"].value_counts()
    sp = int(tt.get("SINGLE PROTEIN", 0))
    pc = int(tt.get("PROTEIN COMPLEX", 0))
    pep_n = int(df["peptide_sequence"].notna().sum())
    pep1_n = int(df["peptide_seq_1letter"].notna().sum())
    rec_n = int(df["receptor_sequence"].notna().sum())
    both_n = int((df["peptide_sequence"].notna() & df["receptor_sequence"].notna()).sum())
    pdb_n = int(df["pdb_id"].notna().sum())
    mt = df["standard_type"].value_counts()
    ha = pd.to_numeric(df["heavy_atoms"], errors="coerce").dropna()

    print("\n=== ChEMBL Peptide-Protein Affinity Dataset ===")
    print(f"Total rows:                   {n}")
    print(f"Unique molecules:             {df['molecule_chembl_id'].nunique()}")
    print(f"Unique targets:               {df['target_chembl_id'].nunique()}  "
          f"(SINGLE PROTEIN: {sp} / PROTEIN COMPLEX: {pc})")
    print(f"Rows with peptide_sequence:   {pep_n} ({pct(pep_n)}%)  [HELM]")
    print(f"Rows with peptide_seq_1letter:{pep1_n} ({pct(pep1_n)}%)  [parsed]")
    print(f"Rows with receptor_sequence:  {rec_n} ({pct(rec_n)}%)")
    print(f"Rows with both sequences:     {both_n} ({pct(both_n)}%)  <- core usable set")
    print(f"Rows with pdb_id:             {pdb_n} ({pct(pdb_n)}%)")
    print("Measurement type breakdown:")
    print(f"  IC50: {int(mt.get('IC50',0))}  Ki: {int(mt.get('Ki',0))}  "
          f"Kd: {int(mt.get('Kd',0))}  EC50: {int(mt.get('EC50',0))}")
    if len(ha):
        print(f"Heavy atom range:             {int(ha.min())}-{int(ha.max())} "
              f"(median {int(ha.median())})")
    else:
        print("Heavy atom range:             n/a")
    print(f"Output: {OUT_LOCAL}")


if __name__ == "__main__":
    main()
