# Errata

Differences between the submitted thesis and this repository. The thesis was submitted on
7 September 2026 and cannot change; this file records every place the released artifacts
and the printed text do not line up, and why.

Nothing here changes a conclusion of the thesis. Each entry states what is affected and
what is not.

---

## E1: §3.5 and §4.4 disagree on which pose the confidence run used

§3.5 describes "a vanilla **Pose A** run … to get a reference for the correlation of
structure model confidence with experimental affinity". §4.4 describes "a separate Boltz-2
**Pose B** structural run on PPIKB" for the same purpose.

The run directory is `ppikb_stage1_run`, which is Stage 1, that is Pose B. **§4.4 is correct**; §3.5's
wording is an error. No number changes.

## E2: the residue-arm patch series is numbered differently in the code

Appendix A.1.2 describes four patches and calls the `cross_pair_mask` clamp **P4**. The
source tree numbers that same clamp **P5**, and reserves its own **P4** for a change the
appendix does not describe (`contact_distogram` + `balanced_pooling`).

Both numbering schemes are internally consistent and neither has been renumbered here.
`patches/README.md` prints them side by side. The tree's P4 is zero-gated and off by
default, so it is inert in every run reported in the thesis.

## E3: a runtime guard was patched, and the thesis does not say so

To score peptides at all, one line of the installed Boltz-2 was modified: the hard rejection
of ligands above 128 heavy atoms was softened to a warning
(`boltz/data/parse/schema.py`, +326 bytes, two sites). The patch ships as an idempotent applier, `patches/apply_atom_limit.py`, because pristine
boltz 2.2.1 could not be obtained on any machine here, so a unified diff would have had to
be reconstructed by hand. The applier pattern-matches both call sites and verifies them
afterwards.

§2.4 states that Boltz-2 "deliberately excluded all ligands above 50 heavy atoms", but that is
a fact about the upstream model's *training data*, cited to the Boltz-2 paper, and is not
the same thing. The thesis does not mention the runtime guard.

This is consistent with the work rather than contrary to it: §4.2 and §4.3 are about peptides
lying far outside the affinity head's training distribution, and the length-stratified
results up to ≥ 16 residues could not exist without it. It is recorded here because it is
*how* those numbers were obtained.

## E4: "147 CPSet complexes" is 136

`poseA_cpset_results_147.csv` has 147 rows; 11 of them failed and are listed in
`poseA_failures_11.csv`, leaving 136 scored. Table A.1's Pose A track is n = 136, and
Table 4.1's structure-quality comparison is n = 86 / 86 / 85, the subset with a deposited
structure to compare against. The three numbers are three different things, all correct.

## E5: Table 4.1's plain Pose A column has no surviving source

Table 4.1 reports three folding conditions. `data/cpset/rmsd_results.csv` carries the
structure metrics for two of them, `s2_*` (Pose A + pocket hint) and `s1_*` (Stage 1,
Pose B), and `reproduce/table_4_1.py` reproduces all eight of their published values
exactly, once filtered to `in_scope == True` (86 and 85 rows).

The plain **Pose A** column (n = 86, median centroid 3.56 Å, median shape 2.57 Å,
19/86 under 2 Å, 71/86 under 4 Å) needs `np_*` columns. That string occurs only inside
`calculate_rmsd.py` on every machine searched, never in a data file. The no-pocket
condition was scored, but its results table was not kept.

`data/cpset/nopocket_input.csv` (130 rows) is the surviving input to that condition.

## E6: Table 4.1's pocket hint

Table 4.1's caption reads "Pocket hint: Pose B pocket location used as a hint for Pose A."
The run took the pocket from the deposited structure, deliberately, because a third of
Stage-1 pockets are more than 20 Å from the true site. The released directory and
documentation use the run's actual definition.

---

## E7: Run-to-run variance of the two Boltz-2 arms

Each Boltz-2 arm as reported is a single training run, and a single run of this setup
varies. Two runs of the residue `shrink` arm with byte-identical configurations diverged by
**6.2 points of `val/affinity_pairs_ordered` at the same step**, 58.1 % against 51.9 %. The
cause was that the global RNGs had never been seeded: `random_seed` in the data config
reached only the validation dataset's generator, so dropout, the sampler and CUDA all ran
unseeded.

The fix predates both reported runs. `residue/harness/trainv2.py` was last modified
2026-08-21 and the reported residue run began 2026-08-24 15:32, so both arms as reported
are seeded.

What this implies for reading Section 4.5: the vanilla arm's +0.438 and the residue arm's
+0.431 should not be read as ranking one encoding above the other. A gap of that size is
not resolvable against this variance from single runs. The thesis does not rank them
against each other and reports a different *n* for each, 726 and 683, so no stated claim
depends on the difference.

Independently of the seeding, re-scoring the shipped checkpoints confirms the published
numbers: the residue arm reproduces bit-exactly across all 683 rows, and the vanilla arm
reproduces within its own envelope, two fresh passes giving +0.438124 and +0.438111 against
the shipped +0.437795. See `docs/RESCORE.md`.

---

## A note on what is not an erratum

An earlier draft of this file carried an E7 stating that Table 4.5's untuned column could
not be reproduced from any released file, because the vanilla arm's zero-shot predictions on
the 995-row fusion validation set were missing. That file was subsequently located and
shipped, and `reproduce/table_4_5_untuned.py` now asserts all of that column except the
ligand-count-and-interface-controlled row, which `reproduce/table_4_5_interface.py` checks
against a reconstructed covariate. The entry is removed rather than renumbered, so E1 to E6
keep the numbers they have been cited under.

The 8-row discrepancy noted alongside it still stands and is unexplained: the vanilla arm's
own write-up reports its untuned validation row at n = 1,003 while the fusion validation set
is 995. Neither number is used in any assertion in `reproduce/`.
