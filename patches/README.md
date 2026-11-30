# Patches

Two small changes to third-party code were needed to score peptides, plus the
residue arm's patch series against boltz 2.2.1. They are documented and shipped as
appliers or diffs rather than vendored, because the upstream packages carry their own
licences.

## 1. `boltz-2.2.1`: the affinity atom-limit guard

**What.** Stock Boltz-2 raises `ValueError` when a ligand handed to the affinity module has
more than 128 heavy atoms. Peptides routinely exceed that, so the guard is softened to a
warning at two sites in `boltz/data/parse/schema.py`: the CCD-ligand branch and the
SMILES-ligand branch. The `> 56` warning upstream already emits is left untouched.

**Why it matters.** Without this, no peptide above 128 heavy atoms can be scored at all,
and the length-stratified results of §4.2 to §4.3 (up to ≥ 16 residues) could not exist. It is
the mechanism behind every large-peptide number in the thesis.

**Scope note.** §2.4 states that Boltz-2 "deliberately excluded all ligands above 50
heavy atoms". That is a property of the upstream model's *training data*, cited to the
Boltz-2 paper, and is a different thing from this runtime guard. The guard, and the fact
that every reported peptide run was made with it applied, are documented here.

**Apply with** `python patches/apply_atom_limit.py <site-packages>/boltz`. The script is
idempotent and verifies both sites afterwards. It reports the resulting file size; on both
machines used for the thesis the patched `schema.py` is 62,474 bytes against upstream's
62,148, a delta of +326.

Verified on trex and bronto: the patched `schema.py` is byte-identical on both
(sha256 `84d37917400e725f130142cd1baf0a80f031527ef7bc3fc8b01a77a46271dc44`), and every
other one of the 107 installed `boltz/**/*.py` files matches its `RECORD` hash. boltzina
1.0.1 is unmodified.

## 2. `Boltz2_predictor.py`: the `--write_embeddings` flag

Not a patch to boltz. `--write_embeddings` is **native to boltz 2.2.1**; there is no CLI
passthrough in the predictor, so the flag has to be present in its hardcoded `boltz predict`
command list. `apply_embeddings_flag.py` inserts it after `--no_kernels`, idempotently.

Re-run it after any `rsync` that replaces `Boltz2_predictor.py`, or the flag is silently
lost and a fold produces CIFs with no trunk embeddings, meaning the GPU time has to be
spent again.

## Residue-arm patch series (§3.8, Appendix A.1.2)

Shipped as `boltz-2.2.1_residue-arm.patch`, applied with `patch -p1` against a pristine
boltz 2.2.1; `README_residue_arm.md` has the command and what the series contains. Note
that **the source tree and the thesis number the patches differently**: the thesis calls
the `cross_pair_mask` clamp **P4**, the tree calls it **P5**, and the tree's own P4 is a
change the appendix does not describe (zero-gated, off by default, inert in every reported
run).
