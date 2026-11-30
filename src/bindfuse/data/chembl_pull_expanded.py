#!/usr/bin/env python3
"""Expanded ChEMBL peptide-affinity pull (COPY of build_peptide_affinity.py, modified).

Differences vs. the original build_peptide_affinity.py:
  * pdb_id is NEVER a filter. RCSB lookup is informational only; rows without a PDB hit
    are kept. (In the original the RCSB hit was used downstream as a gate.)
  * Keeps assay_chembl_id + document_chembl_id in the shipped file (previously fetched
    then dropped) so within-assay grouping is possible.
  * Adds assay metadata (description, type, confidence, BAO label, organism, variant)
    and assay_parameters, plus per-activity activity_properties -> lab-condition columns
    (temperature, pH, buffer, ionic strength, incubation time, substrate conc.).
  * Adds publication PMID / DOI / journal / year.
  * Uses /molecule for helm_notation AND biotherapeutic.sequence (a real one-letter
    sequence) instead of the original's separate /biotherapeutic HELM-only pass.
  * Talks to the ChEMBL REST API directly (no chembl_webresource_client dependency).

Unchanged legitimate filters: molecule_type=Protein, mw_freebase<=5000,
standard_type in {IC50,Ki,Kd,EC50}, standard_relation "=", standard_value not null,
target_type in {SINGLE PROTEIN, PROTEIN COMPLEX}.

Stages are individually cached under CACHE_DIR; re-running resumes.
Usage:  python3 build_peptide_affinity_expanded.py [--stage N] [--no-rcsb]
"""
import os
import re
import sys
import json
import time
import random
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
CACHE_DIR = os.path.expanduser("~/boltz2_project/_expanded_cache")
OUT_CSV = os.path.expanduser("~/Desktop/Training Data/chembl_peptide_affinity_expanded.csv")
OLD_ACT_CACHE = os.path.expanduser("~/_cache_activities.csv")  # 2026-06-25, integrity check

STD_TYPES = ["IC50", "Ki", "Kd", "EC50"]
TARGET_TYPES = ["SINGLE PROTEIN", "PROTEIN COMPLEX"]
MW_MAX = 5000

ID_BATCH = 40        # ids per __in query
WORKERS = 3          # concurrent requests -- deliberately gentle on ChEMBL
PAGE = 1000

os.makedirs(CACHE_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(os.path.join(CACHE_DIR, "expanded_pull.log"))],
)
log = logging.getLogger("expanded")
for noisy in ("requests", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

_local = threading.local()


def session():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "peptide-affinity-builder/2.0 (expanded pull)",
                          "Accept": "application/json"})
        _local.s = s
    return s


def get_json(url, params=None, tries=5):
    """GET with backoff. Honours 429/503 by sleeping. Returns dict or None."""
    for attempt in range(1, tries + 1):
        try:
            r = session().get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                wait = min(60, 2 ** attempt) + random.random()
                log.warning("HTTP %s on %s -> sleeping %.1fs (attempt %d/%d)",
                            r.status_code, url, wait, attempt, tries)
                time.sleep(wait)
                continue
            log.error("HTTP %s (no retry) on %s params=%s", r.status_code, url, params)
            return None
        except Exception as e:
            wait = min(60, 2 ** attempt) + random.random()
            log.warning("GET error %s on %s -> sleeping %.1fs (attempt %d/%d)",
                        e, url, wait, attempt, tries)
            time.sleep(wait)
    log.error("GET failed permanently: %s %s", url, params)
    return None


def paged(resource, key, params, page=PAGE):
    """Yield all records of a ChEMBL list endpoint, following page_meta.next."""
    p = dict(params)
    p["limit"] = page
    p["offset"] = 0
    while True:
        j = get_json(f"{CHEMBL}/{resource}.json", p)
        if j is None:
            return
        recs = j.get(key, [])
        for r in recs:
            yield r
        meta = j.get("page_meta") or {}
        if not meta.get("next") or not recs:
            return
        p["offset"] = meta.get("offset", 0) + len(recs)


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def fan_out(items, fn, label):
    """Run fn over items with WORKERS threads, logging progress."""
    out = []
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fn, it) for it in items]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as e:
                log.error("[%s] worker error: %s", label, e)
                res = []
            if res:
                out.extend(res)
            done += 1
            if done % 25 == 0 or done == len(items):
                log.info("[%s] %d/%d batches, %d records", label, done, len(items), len(out))
    return out


def cached(name, builder):
    """CSV-cache a stage. builder() -> DataFrame."""
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path):
        log.info("[cache] loading %s", name)
        return pd.read_csv(path, low_memory=False)
    df = builder()
    df.to_csv(path, index=False)
    log.info("[cache] wrote %s (%d rows)", name, len(df))
    return df


# ---------------------------------------------------------------------------
# Stage 1: every peptide-sized Protein molecule in ChEMBL
# ---------------------------------------------------------------------------
def stage1_molecule_ids():
    path = os.path.join(CACHE_DIR, "molecule_ids.json")
    if os.path.exists(path):
        with open(path) as fh:
            ids = json.load(fh)
        log.info("[1] %d molecule ids (cached)", len(ids))
        return ids
    log.info("[1] listing molecules: molecule_type=Protein, mw_freebase<=%d", MW_MAX)
    ids = []
    for rec in paged("molecule", "molecules",
                     {"molecule_type": "Protein", "mw_freebase__lte": MW_MAX,
                      "only": "molecule_chembl_id"}):
        mid = rec.get("molecule_chembl_id")
        if mid:
            ids.append(mid)
        if len(ids) % 5000 == 0 and ids:
            log.info("[1] %d molecule ids so far", len(ids))
    ids = sorted(set(ids))
    with open(path, "w") as fh:
        json.dump(ids, fh)
    log.info("[1] %d peptide-sized Protein molecules", len(ids))
    return ids


# ---------------------------------------------------------------------------
# Stage 2: activities, ALL fields (incl. activity_properties, assay_description)
# ---------------------------------------------------------------------------
ACT_FIELDS = [
    "activity_id", "molecule_chembl_id", "parent_molecule_chembl_id", "molecule_pref_name",
    "target_chembl_id", "target_pref_name", "target_organism", "target_tax_id",
    "assay_chembl_id", "document_chembl_id", "document_journal", "document_year",
    "standard_type", "standard_value", "standard_units", "standard_relation",
    "standard_upper_value", "standard_flag", "pchembl_value",
    "type", "value", "units", "relation",
    "activity_comment", "data_validity_comment", "potential_duplicate",
    "bao_endpoint", "bao_format", "bao_label",
    "assay_type", "assay_description", "assay_variant_accession", "assay_variant_mutation",
    "action_type", "src_id",
]


def _act_batch(batch):
    rows = []
    for a in paged("activity", "activities",
                   {"molecule_chembl_id__in": ",".join(batch),
                    "standard_type__in": ",".join(STD_TYPES),
                    "standard_relation": "=",
                    "standard_value__isnull": "false"}):
        row = {f: a.get(f) for f in ACT_FIELDS}
        props = a.get("activity_properties") or []
        row["activity_properties_json"] = json.dumps(props) if props else None
        rows.append(row)
    return rows


def stage2_activities(mol_ids):
    def build():
        batches = list(chunks(mol_ids, ID_BATCH))
        log.info("[2] activities for %d molecules in %d batches", len(mol_ids), len(batches))
        rows = fan_out(batches, _act_batch, "2:activities")
        df = pd.DataFrame(rows, columns=ACT_FIELDS + ["activity_properties_json"])
        df = df.drop_duplicates("activity_id")
        return df
    return cached("activities_full.csv", build)


# ---------------------------------------------------------------------------
# Stage 3: molecules (SMILES, props, HELM, biotherapeutic sequence)
# ---------------------------------------------------------------------------
def _mol_batch(batch):
    rows = []
    for m in paged("molecule", "molecules", {"molecule_chembl_id__in": ",".join(batch)}):
        struct = m.get("molecule_structures") or {}
        props = m.get("molecule_properties") or {}
        bio = m.get("biotherapeutic") or {}
        comps = bio.get("biocomponents") or []
        seqs = [c.get("sequence") for c in comps if c.get("sequence")]
        rows.append({
            "molecule_chembl_id": m.get("molecule_chembl_id"),
            "molecule_pref_name_mol": m.get("pref_name"),
            "canonical_smiles": struct.get("canonical_smiles"),
            "standard_inchi_key": struct.get("standard_inchi_key"),
            "heavy_atoms": props.get("heavy_atoms"),
            "mw_freebase": props.get("mw_freebase"),
            "full_mwt": props.get("full_mwt"),
            "molecular_formula": props.get("full_molformula"),
            "alogp": props.get("alogp"),
            "hbd": props.get("hbd"),
            "hba": props.get("hba"),
            "psa": props.get("psa"),
            "rtb": props.get("rtb"),
            "helm_notation": m.get("helm_notation") or bio.get("helm_notation"),
            "biotherapeutic_sequence": "/".join(seqs) if seqs else None,
            "biotherapeutic_description": bio.get("description"),
            "structure_type": m.get("structure_type"),
            "natural_product": m.get("natural_product"),
            "max_phase": m.get("max_phase"),
        })
    return rows


def stage3_molecules(mol_ids):
    def build():
        batches = list(chunks(mol_ids, ID_BATCH))
        log.info("[3] molecule detail for %d molecules in %d batches", len(mol_ids), len(batches))
        rows = fan_out(batches, _mol_batch, "3:molecules")
        return pd.DataFrame(rows).drop_duplicates("molecule_chembl_id")
    return cached("molecules_full.csv", build)


# ---------------------------------------------------------------------------
# Stage 4: targets
# ---------------------------------------------------------------------------
def _tgt_batch(batch):
    rows = []
    for t in paged("target", "targets", {"target_chembl_id__in": ",".join(batch)}):
        accs = [c.get("accession") for c in (t.get("target_components") or [])
                if c.get("accession")]
        rows.append({
            "target_chembl_id": t.get("target_chembl_id"),
            "pref_name": t.get("pref_name"),
            "target_type": t.get("target_type"),
            "target_organism_tgt": t.get("organism"),
            "uniprot_accession": ";".join(accs) if accs else None,
            "n_components": len(t.get("target_components") or []),
        })
    return rows


def stage4_targets(target_ids):
    def build():
        batches = list(chunks(target_ids, ID_BATCH))
        log.info("[4] target detail for %d targets", len(target_ids))
        rows = fan_out(batches, _tgt_batch, "4:targets")
        return pd.DataFrame(rows).drop_duplicates("target_chembl_id")
    return cached("targets_full.csv", build)


# ---------------------------------------------------------------------------
# Stage 5: assays (description + assay_parameters == lab conditions)
# ---------------------------------------------------------------------------
def _assay_batch(batch):
    rows = []
    for a in paged("assay", "assays", {"assay_chembl_id__in": ",".join(batch)}):
        params = a.get("assay_parameters") or []
        rows.append({
            "assay_chembl_id": a.get("assay_chembl_id"),
            "assay_description_full": a.get("description"),
            "assay_type_full": a.get("assay_type"),
            "assay_type_description": a.get("assay_type_description"),
            "assay_category": a.get("assay_category"),
            "assay_test_type": a.get("assay_test_type"),
            "assay_organism": a.get("assay_organism"),
            "assay_tax_id": a.get("assay_tax_id"),
            "assay_cell_type": a.get("assay_cell_type"),
            "assay_tissue": a.get("assay_tissue"),
            "assay_subcellular_fraction": a.get("assay_subcellular_fraction"),
            "assay_strain": a.get("assay_strain"),
            "confidence_score": a.get("confidence_score"),
            "confidence_description": a.get("confidence_description"),
            "relationship_type": a.get("relationship_type"),
            "bao_format_assay": a.get("bao_format"),
            "bao_label_assay": a.get("bao_label"),
            "variant_sequence": json.dumps(a.get("variant_sequence")) if a.get("variant_sequence") else None,
            "assay_parameters_json": json.dumps(params) if params else None,
            "n_assay_parameters": len(params),
        })
    return rows


def stage5_assays(assay_ids):
    def build():
        batches = list(chunks(assay_ids, ID_BATCH))
        log.info("[5] assay detail for %d assays", len(assay_ids))
        rows = fan_out(batches, _assay_batch, "5:assays")
        return pd.DataFrame(rows).drop_duplicates("assay_chembl_id")
    return cached("assays_full.csv", build)


# ---------------------------------------------------------------------------
# Stage 6: documents (PMID / DOI)
# ---------------------------------------------------------------------------
def _doc_batch(batch):
    rows = []
    for d in paged("document", "documents", {"document_chembl_id__in": ",".join(batch)}):
        rows.append({
            "document_chembl_id": d.get("document_chembl_id"),
            "pubmed_id": d.get("pubmed_id"),
            "doi": d.get("doi"),
            "doc_journal": d.get("journal"),
            "doc_year": d.get("year"),
            "doc_title": d.get("title"),
            "doc_type": d.get("doc_type"),
        })
    return rows


def stage6_documents(doc_ids):
    def build():
        batches = list(chunks(doc_ids, ID_BATCH))
        log.info("[6] document detail for %d documents", len(doc_ids))
        rows = fan_out(batches, _doc_batch, "6:documents")
        return pd.DataFrame(rows).drop_duplicates("document_chembl_id")
    return cached("documents_full.csv", build)


# ---------------------------------------------------------------------------
# Stage 7: UniProt receptor sequences (batched search, not one-by-one)
# ---------------------------------------------------------------------------
UNIPROT_FIELDS = "accession,sequence,protein_name,gene_primary,organism_name,length"


def _uni_batch(batch):
    q = " OR ".join(f"accession:{a}" for a in batch)
    for attempt in range(1, 5):
        try:
            r = session().get("https://rest.uniprot.org/uniprotkb/search",
                              params={"query": q, "fields": UNIPROT_FIELDS,
                                      "format": "tsv", "size": 500},
                              timeout=120)
            if r.status_code == 200:
                lines = r.text.strip().split("\n")
                if len(lines) < 2:
                    return []
                hdr = lines[0].split("\t")
                out = []
                for ln in lines[1:]:
                    cells = ln.split("\t")
                    out.append(dict(zip(hdr, cells)))
                return out
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return []


def stage7_uniprot(accessions):
    def build():
        batches = list(chunks(accessions, 100))
        log.info("[7] UniProt for %d accessions in %d batches", len(accessions), len(batches))
        rows = fan_out(batches, _uni_batch, "7:uniprot")
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["uniprot_accession", "receptor_sequence"])
        ren = {"Entry": "uniprot_accession", "Sequence": "receptor_sequence",
               "Protein names": "protein_name", "Gene Names (primary)": "gene_name",
               "Organism": "organism_uniprot", "Length": "receptor_length"}
        df = df.rename(columns=ren)
        keep = [c for c in ren.values() if c in df.columns]
        return df[keep].drop_duplicates("uniprot_accession")
    return cached("uniprot_full.csv", build)


# ---------------------------------------------------------------------------
# Stage 8: RCSB PDB lookup -- INFORMATIONAL ONLY, never a filter
# ---------------------------------------------------------------------------
def _pdb_one(acc):
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                "operator": "exact_match", "value": acc}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "entity_poly.rcsb_sample_sequence_length",
                "operator": "range",
                "value": {"from": 3, "to": 50, "include_lower": True, "include_upper": True}}},
        ]},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 1},
                            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined",
                                      "direction": "asc"}],
                            "results_content_type": ["experimental"]},
    }
    pdb_id = res = None
    try:
        r = session().post("https://search.rcsb.org/rcsbsearch/v2/query", json=query, timeout=60)
        if r.status_code == 200:
            results = (r.json().get("result_set") or [])
            if results:
                pdb_id = results[0]["identifier"]
    except Exception:
        pass
    if pdb_id:
        j = get_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", tries=2)
        if j:
            rc = (j.get("rcsb_entry_info") or {}).get("resolution_combined")
            if rc:
                res = rc[0]
    time.sleep(0.15)
    return [{"uniprot_accession": acc, "pdb_id": pdb_id, "resolution_A": res}]


def stage8_pdb(accessions):
    def build():
        log.info("[8] RCSB lookup for %d accessions (informational only)", len(accessions))
        rows = fan_out(accessions, _pdb_one, "8:rcsb")
        return pd.DataFrame(rows).drop_duplicates("uniprot_accession")
    return cached("rcsb_pdb.csv", build)


# ---------------------------------------------------------------------------
# Lab-condition extraction from activity_properties + assay_parameters
# ---------------------------------------------------------------------------
COND_MAP = {
    "temperature": ("temperature", "temp"),
    "ph": ("ph",),
    "buffer": ("buffer", "buffer composition", "assay buffer"),
    "ionic_strength": ("ionic strength", "salt concentration", "nacl", "ionic_strength"),
    "incubation_time": ("incubation time", "assay duration", "pre-incubation time", "time"),
    "substrate_conc": ("substrate concentration", "substrate conc", "substrate",
                       "[s]", "km", "atp concentration"),
}


def _harvest(entries):
    """entries: list of dicts with 'type'/'standard_type' + value/units. -> {col: 'val unit'}"""
    out = {}
    for e in entries or []:
        raw = (e.get("standard_type") or e.get("type") or "").strip().lower()
        if not raw:
            continue
        val = e.get("standard_value")
        if val in (None, ""):
            val = e.get("value")
        if val in (None, ""):
            val = e.get("standard_text_value") or e.get("text_value")
        if val in (None, ""):
            continue
        unit = e.get("standard_units") or e.get("units") or ""
        for col, keys in COND_MAP.items():
            if any(k == raw or k in raw for k in keys):
                out.setdefault(col, f"{val} {unit}".strip())
                break
    return out


def extract_conditions(df):
    cols = {c: [] for c in COND_MAP}
    cols["n_condition_fields"] = []
    for ap_json, prm_json in zip(df["activity_properties_json"], df["assay_parameters_json"]):
        merged = {}
        for js in (prm_json, ap_json):        # activity props override assay params
            if isinstance(js, str) and js.strip():
                try:
                    merged.update(_harvest(json.loads(js)))
                except Exception:
                    pass
        for c in COND_MAP:
            cols[c].append(merged.get(c))
        cols["n_condition_fields"].append(len(merged))
    for c, v in cols.items():
        df[c] = v
    return df


# ---------------------------------------------------------------------------
# Assemble
# ---------------------------------------------------------------------------
def main():
    no_rcsb = "--no-rcsb" in sys.argv

    mol_ids = stage1_molecule_ids()
    act = stage2_activities(mol_ids)
    log.info("[2] %d activity rows, %d molecules, %d targets, %d assays, %d docs",
             len(act), act.molecule_chembl_id.nunique(), act.target_chembl_id.nunique(),
             act.assay_chembl_id.nunique(), act.document_chembl_id.nunique())

    # integrity check against the 2026-06-25 cache
    if os.path.exists(OLD_ACT_CACHE):
        old = pd.read_csv(OLD_ACT_CACHE)
        a_new, a_old = set(act.activity_id), set(old.activity_id)
        log.info("[check] old cache %d rows; new-only %d, old-only %d, shared %d",
                 len(old), len(a_new - a_old), len(a_old - a_new), len(a_new & a_old))

    act_mols = sorted(act.molecule_chembl_id.dropna().unique())
    tgt_ids = sorted(act.target_chembl_id.dropna().unique())
    asy_ids = sorted(act.assay_chembl_id.dropna().unique())
    doc_ids = sorted(act.document_chembl_id.dropna().unique())

    moldf = stage3_molecules(act_mols)
    tgtdf = stage4_targets(tgt_ids)
    asydf = stage5_assays(asy_ids)
    docdf = stage6_documents(doc_ids)

    # target-type filter (kept from original -- legitimate)
    keep_tgt = set(tgtdf.loc[tgtdf.target_type.isin(TARGET_TYPES), "target_chembl_id"])
    before = len(act)
    df = act[act.target_chembl_id.isin(keep_tgt)].copy()
    log.info("[merge] target-type filter: %d -> %d rows", before, len(df))

    df = df.merge(moldf, on="molecule_chembl_id", how="left")
    df = df.merge(tgtdf, on="target_chembl_id", how="left")
    df = df.merge(asydf, on="assay_chembl_id", how="left")
    df = df.merge(docdf, on="document_chembl_id", how="left")

    # explode multi-accession targets
    df["uniprot_accession"] = df["uniprot_accession"].fillna("").str.split(";")
    df = df.explode("uniprot_accession", ignore_index=True)
    df["uniprot_accession"] = df["uniprot_accession"].replace("", None)
    log.info("[merge] %d rows after expanding multi-accession targets", len(df))

    accs = sorted([a for a in df["uniprot_accession"].dropna().unique() if a])
    uni = stage7_uniprot(accs)
    df = df.merge(uni, on="uniprot_accession", how="left")

    if not no_rcsb:
        pdb_accs = sorted(df.loc[df["receptor_sequence"].notna(), "uniprot_accession"]
                          .dropna().unique().tolist())
        pdb = stage8_pdb(pdb_accs)
        df = df.merge(pdb, on="uniprot_accession", how="left")
    else:
        df["pdb_id"] = None
        df["resolution_A"] = None

    df = extract_conditions(df)

    # one-letter peptide sequence: prefer the real biotherapeutic sequence, fall back to HELM
    df["peptide_seq_1letter"] = df["biotherapeutic_sequence"].where(
        df["biotherapeutic_sequence"].notna(),
        df["helm_notation"].map(parse_helm_to_oneletter))

    df.to_csv(OUT_CSV, index=False)
    log.info("Saved %d rows x %d cols -> %s", len(df), df.shape[1], OUT_CSV)
    return df


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
PEPTIDE_BLOCK = re.compile(r"PEPTIDE\d+\{([^}]*)\}")


def parse_helm_to_oneletter(helm):
    if not isinstance(helm, str) or not helm:
        return None
    chains = []
    for body in PEPTIDE_BLOCK.findall(helm):
        seq = [tok.strip() if (len(tok.strip()) == 1 and tok.strip() in STANDARD_AA) else "X"
               for tok in body.split(".") if tok.strip()]
        if seq:
            chains.append("".join(seq))
    return "/".join(chains) if chains else None


if __name__ == "__main__":
    main()
