#!/usr/bin/env python3
"""De-leak PDBbind CleanSplit train by sequence identity -- v4, the correct one.

RULE (evaluated over ALL chain x receptor pairs, not just the best one):
  exclude a PDBbind entry if ANY of its protein chains has ANY pair with
      (min(len_chain, len_receptor) >= 60  and  identity >= THRESH)   # remote homology
   or (identity >= 0.90 and alignment_length >= 25)                   # near-identical short hit

identity = parasail Smith-Waterman matches / min(len), BLOSUM62, gap 11/1.
Exhaustive: every unique PDBbind train protein chain against every receptor in
our train+val+test. No k-mer prefilter. mol:na chains skipped.

WHY v4: v3 computed the argmax-by-identity pair FIRST and applied the guards to
that single pair. A high-identity match against a short receptor (min_len < 60,
where both guards correctly decline to fire) hid a longer, lower-identity match
that the rule says must exclude. 168 graphs leaked at up to 0.893 identity.
The two clauses must be tracked independently across all pairs -- which is what
`max_id_long` and `near` below do.

Thresholds: 0.30 is the random-protein floor for full-length pairs (a
composition-shuffled null fires there 0.4% of the time), so the cut is
maximally conservative. The min_len>=60 guard exists because below it the
shuffled null fires 9.8% vs 11.2% for real data -- no signal -- and 501 entries
were being killed by co-crystallised peptide LIGAND chains rather than receptors.
"""
import json, gzip, collections, argparse
from pathlib import Path
from multiprocessing import Pool
import parasail

ROOT = Path(__file__).resolve().parents[1]
GEMS = Path("/home/nilsbeham/boltz_finetune/gems_work/GEMS/PDBbind_data")
OPEN, EXTEND = 11, 1
MIN_LEN = 50   # was 60: a 59-aa chromodomain (3fdt) at 0.763 identity to a val receptor
               # and a 58-aa SH3 (1bbz) at 0.483 to a test receptor slipped under 60
NEAR_ID, NEAR_ALN = 0.80, 10   # tightened from 0.90/25: our LIGANDS are peptides and
                               # cannot be screened, so short near-exact hits are cheap to exclude
                               # (costs 10 codes) and it catches a 53-aa/0.815 match that 0.90/25 missed
OURS = None


def init(ours):
    global OURS
    OURS = ours


def scan(seq):
    """Evaluate BOTH exclusion clauses across ALL receptors for one chain.

    Returns (max_id_long, near, argmax_id, argmax_alnlen, argmax_minlen) where
      max_id_long = max identity restricted to pairs with min_len >= MIN_LEN
      near        = True if any pair has id >= NEAR_ID and alnlen >= NEAR_ALN
    The argmax_* fields are for reporting only and are NEVER used to decide.
    """
    max_id_long, near = 0.0, False
    am = (0.0, 0, 0)
    for o in OURS:
        r = parasail.sw_stats_striped_16(seq, o, OPEN, EXTEND, parasail.blosum62)
        if r.matches <= 0:
            continue
        ml = min(len(seq), len(o))
        v = r.matches / ml
        if ml >= MIN_LEN and v > max_id_long:
            max_id_long = v
        if v >= NEAR_ID and r.length >= NEAR_ALN:
            near = True
        if v > am[0]:
            am = (v, int(r.length), ml)
    return max_id_long, near, am[0], am[1], am[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqres", required=True)
    ap.add_argument("--thresh", type=float, default=0.30)
    ap.add_argument("--procs", type=int, default=26)
    ap.add_argument("--near_id", type=float, default=NEAR_ID)
    ap.add_argument("--near_aln", type=int, default=NEAR_ALN)
    a = ap.parse_args()

    ours = json.load(open(ROOT / "data/our_receptors.json"))["all"]
    train = {c.lower() for c in json.load(open(GEMS / "PDBbind_data_split_cleansplit.json"))["train"]}

    seqs, n_na = collections.defaultdict(list), 0
    with gzip.open(a.seqres, "rt") as f:
        code, is_prot = None, False
        for line in f:
            if line.startswith(">"):
                code = line[1:].split()[0].split("_")[0].lower()
                is_prot = "mol:protein" in line
                if code in train and not is_prot:
                    n_na += 1
            elif code in train and is_prot and line.strip():
                seqs[code].append(line.strip())
    chains = sorted({c for v in seqs.values() for c in v if len(c) >= 5})
    print(f"our receptors {len(ours)} | train codes {len(train)} | in SEQRES {len(seqs)} | "
          f"unique protein chains {len(chains)} | skipped non-protein {n_na}")
    print(f"alignments: {len(chains)*len(ours):,}")

    with Pool(a.procs, initializer=init, initargs=(ours,)) as p:
        res = dict(zip(chains, p.map(scan, chains, chunksize=8)))

    per_code, excl = {}, []
    for code, chs in seqs.items():
        mil, near, top = 0.0, False, (0.0, 0, 0)
        for c in chs:
            r = res.get(c)
            if not r:
                continue
            mil = max(mil, r[0])
            near = near or r[1]
            if r[2] > top[0]:
                top = (r[2], r[3], r[4])
        per_code[code] = {"max_id_long": round(mil, 5), "near": near,
                          "argmax_id": round(top[0], 5), "argmax_alnlen": top[1], "argmax_minlen": top[2]}
        if mil >= a.thresh or near:
            excl.append(code)
    excl = sorted(excl)
    unres = sorted(train - set(seqs))
    keep = sorted(train - set(excl) - set(unres))

    print(f"\nRULE: exclude if (min_len>={MIN_LEN} and id>={a.thresh}) or (id>={NEAR_ID} and alnlen>={NEAR_ALN})")
    print(f"  EXCLUDED          : {len(excl)}")
    print(f"  no protein SEQRES : {len(unres)}  {unres}")
    print(f"  KEPT              : {len(keep)}  ({100*len(keep)/len(train):.1f}% of CleanSplit train)")

    # NOTE: these assertions are BOOKKEEPING ONLY. They recompute from the same
    # per_code dict that produced `excl`, so they are theorems of the lines above
    # and cannot fail -- a bug inside scan() would pass them silently (v3's
    # identical-looking asserts are exactly what created false confidence).
    # The real gate is tools/audit_training_file.py, which re-derives everything
    # from the built .pt with no shared code and therefore CAN fail.
    worst = max(per_code[c]["max_id_long"] for c in keep)
    nnear = sum(per_code[c]["near"] for c in keep)
    print(f"  max identity among KEPT over ALL pairs with min_len>={MIN_LEN}: {worst:.4f}")
    print(f"  kept codes with a near-identical short hit: {nnear}")
    assert worst < a.thresh, f"kept code at {worst} >= {a.thresh}"
    assert nnear == 0, "a kept code has a near-identical short hit"
    print("  assertions passed (all pairs evaluated)")

    json.dump({"train": keep}, open(ROOT / "data/deleaked_split_v6.json", "w"), indent=0)
    json.dump({"rule": f"(min_len>={MIN_LEN} and id>={a.thresh}) or (id>={NEAR_ID} and alnlen>={NEAR_ALN})",
               "metric": "parasail SW matches/min(len), BLOSUM62 11/1, protein chains only, ALL pairs",
               "threshold": a.thresh, "excluded": excl, "unresolved": unres, "kept": keep,
               "per_code": per_code},
              open(ROOT / "data/deleak_report_v6.json", "w"))
    print("wrote data/deleaked_split_v6.json + data/deleak_report_v6.json")


if __name__ == "__main__":
    main()
