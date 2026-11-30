#!/usr/bin/env python3
"""
Re-partition the HELD-OUT pool (old val + old test) into a balanced val/test pair.

Why: the frozen 2026-08 split dealt test a 2nd-percentile draw on the
corr(molecular weight, affinity) axis, which is the exact axis the vanilla
affinity head reads. Absolute correlations measured on it are not
representative of the pool.

Honesty constraints, deliberate:
  * The TRAIN set is never touched -- the fine-tuned model trained on it.
  * Only rows already held out are re-partitioned.
  * The objective uses ONLY dataset properties (MW, affinity, source,
    measurement type, group size). Model predictions are never read here, so
    the split cannot be tuned toward a result.
  * Grouping is preserved: rows sharing an assay OR a receptor stay together,
    so val and test remain receptor-disjoint.
  * eval1 (canonical) and eval2 (non-canonical) are stratified, so both
    appear in both halves in pool proportion.
  * Fixed seed, deterministic.
"""
import json, hashlib, os, sys
import numpy as np, pandas as pd
from pathlib import Path

R = Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify")
C = R / "data/vanilla/consolidated"
SEED = 20260824
TEST_FRAC = 631 / 1729          # preserve the existing val/test proportion

# ---------------------------------------------------------------- load pool
man  = json.loads((C / "manifest.json").read_text())["records"]
mant = json.loads((C / "manifest_test.json").read_text())["records"]
va   = set((C / "val_split.txt").read_text().split())
pool_recs = [r for r in man if r["id"] in va] + mant
byid = {r["id"]: r for r in pool_recs}

def receptor_hash(sid):
    f = C / "msa" / f"{sid}_0.npz"
    z = np.load(f, allow_pickle=True); s = z["sequences"][0]
    res = z["residues"]["res_type"][s["res_start"]:s["res_end"]]
    return hashlib.md5(res.tobytes()).hexdigest()[:12]

def source(sid):
    t = os.path.realpath(C / "embeddings" / f"embeddings_{sid}.npz")
    return t.split("/runs/")[1].split("/")[0] if "/runs/" in t else "?"

rows = []
for r in pool_recs:
    a = r["affinity"]
    rows.append(dict(id=r["id"], y=a["value"], mw=a["mw"], assay=a["assay_id"],
                     mtype=a.get("measurement_type"), rec=receptor_hash(r["id"]),
                     src=source(r["id"])))
D = pd.DataFrame(rows).set_index("id")
print(f"pool: {len(D)} rows, {D.assay.nunique()} assays, {D.rec.nunique()} receptors")
print(f"  source mix: {dict(D.src.value_counts())}")

# --------------------------------------------- groups: assay OR receptor tie
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[ra] = rb
for sid, r in D.iterrows():
    union(("row", sid), ("assay", r.assay)); union(("row", sid), ("rec", r.rec))
D["grp"] = [find(("row", s))for s in D.index]
G = D.groupby("grp")
print(f"  inseparable groups (assay or receptor shared): {D.grp.nunique()}")

gstat = G.agg(n=("y","size"), mw=("mw","mean"), y=("y","mean"),
              src=("src", lambda s: s.value_counts().idxmax())).reset_index()

# ------------------------------------------------------- objective (data only)
POOL = dict(r=np.corrcoef(D.mw, D.y)[0,1], mwm=D.mw.mean(), mws=D.mw.std(),
            ym=D.y.mean(), ys=D.y.std(),
            src=D.src.value_counts(normalize=True).to_dict(),
            mt=D.mtype.value_counts(normalize=True).to_dict())
def score(test_ids):
    T = D.loc[list(test_ids)]; V = D.drop(index=list(test_ids))
    if len(T) < 300 or len(V) < 300: return 1e9
    s = 0.0
    for S in (T, V):
        s += 6.0 * abs(np.corrcoef(S.mw, S.y)[0,1] - POOL["r"])      # the key axis
        s += abs(S.mw.mean()-POOL["mwm"])/POOL["mws"] + abs(S.mw.std()/POOL["mws"]-1)
        s += abs(S.y.mean()-POOL["ym"])/POOL["ys"]   + abs(S.y.std()/POOL["ys"]-1)
        sp = S.src.value_counts(normalize=True).to_dict()
        s += 2.0*sum(abs(sp.get(k,0)-v) for k,v in POOL["src"].items())
        mp = S.mtype.value_counts(normalize=True).to_dict()
        s += sum(abs(mp.get(k,0)-v) for k,v in POOL["mt"].items())
    s += 4.0*abs(len(T)/len(D) - TEST_FRAC)
    return s

# ------------------------- stratified seed, then local search over group swaps
rng = np.random.default_rng(SEED)
gstat["mwq"] = pd.qcut(gstat.mw, 3, labels=False, duplicates="drop")
gstat["yq"]  = pd.qcut(gstat.y,  3, labels=False, duplicates="drop")
test_g = set()
for _, blk in gstat.groupby(["src","mwq","yq"]):
    idx = blk.grp.values[rng.permutation(len(blk))]
    tgt = TEST_FRAC * blk.n.sum(); acc = 0
    for g in idx:
        if acc >= tgt: break
        test_g.add(g); acc += int(gstat.loc[gstat.grp==g,"n"].iloc[0])
members = {g: list(v.index) for g, v in D.groupby("grp")}
ids = lambda gs: [i for g in gs for i in members[g]]
cur = score(ids(test_g)); print(f"\nstratified seed objective {cur:.4f}")
allg = list(members)
for it in range(60000):
    g = allg[rng.integers(len(allg))]
    cand = set(test_g); cand.discard(g) if g in test_g else cand.add(g)
    sc = score(ids(cand))
    if sc < cur: test_g, cur = cand, sc
print(f"after local search       {cur:.4f}")

test_ids = sorted(ids(test_g)); val_ids = sorted(set(D.index) - set(test_ids))
T, V = D.loc[test_ids], D.loc[val_ids]
print(f"\n{'':22s} {'POOL':>9s} {'new VAL':>9s} {'new TEST':>9s} {'old VAL':>9s} {'old TEST':>9s}")
oldV = D.loc[[i for i in D.index if i in va]]; oldT = D.loc[[i for i in D.index if i not in va]]
def line(name, f):
    print(f"{name:22s} {f(D):9.3f} {f(V):9.3f} {f(T):9.3f} {f(oldV):9.3f} {f(oldT):9.3f}")
line("n rows",            lambda d: len(d))
line("corr(MW, affinity)",lambda d: np.corrcoef(d.mw,d.y)[0,1])
line("mean MW",           lambda d: d.mw.mean())
line("sd MW",             lambda d: d.mw.std())
line("mean affinity",     lambda d: d.y.mean())
line("sd affinity",       lambda d: d.y.std())
line("frac eval1",        lambda d: (d.src=="pose_a_eval1").mean())
line("frac eval2",        lambda d: (d.src=="pose_a_eval2").mean())
for t in ("IC50","Ki","Kd","EC50"):
    line(f"frac {t}",      lambda d,t=t: (d.mtype==t).mean())
print(f"\nreceptor overlap new val n test: {len(set(V.rec)&set(T.rec))}")
print(f"assay    overlap new val n test: {len(set(V.assay)&set(T.assay))}")

# ------------------------------------------------------------------ write out
(C/"test_split_v2.txt").write_text("".join(f"{i}\n" for i in test_ids))
(C/"val_split_v2.txt").write_text("".join(f"{i}\n" for i in val_ids))
for name, sel in (("manifest_test_v2.json", test_ids), ("manifest_val_v2.json", val_ids)):
    (C/name).write_text(json.dumps({"records":[byid[i] for i in sel]}))
print(f"\nwrote test_split_v2.txt ({len(test_ids)}), val_split_v2.txt ({len(val_ids)}),"
      f" manifest_test_v2.json, manifest_val_v2.json")
