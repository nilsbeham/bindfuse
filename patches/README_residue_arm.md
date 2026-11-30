# Boltz patch series: residue-encoded arm

`boltz-2.2.1_residue-arm.patch` is 138 KB over 19 files and applies with `-p1`
against a pristine **boltz 2.2.1**:

    pip install boltz==2.2.1
    patch -p1 -d $(python -c "import boltz,os;print(os.path.dirname(boltz.__file__))") \
      < boltz-2.2.1_residue-arm.patch

Verified: `patch --dry-run` exits 0 against
`boltzina-env/lib/python3.12/site-packages/boltz` (stock 2.2.1, confirmed
byte-identical to upstream by the trex audit).

This is the tree that produced the residue-encoded arm: Table 4.3, and the
residue column of A.3/A.4. THESIS_GAP.md (a run-side note, not in this release) records that it existed on no other
machine, so without this file that arm is not reproducible.

## Contents

Includes the four patches documented in Appendix A.1.2, among them **P4**, the
`cross_pair_mask` clamp:

    cross_pair_mask = (
        lig_mask[:, :, None] * rec_mask[:, None, :]
      + rec_mask[:, :, None] * lig_mask[:, None, :]
      + lig_mask[:, :, None] * lig_mask[:, None, :]
    ).clamp(max=1)

Without the clamp, binder-binder pairs score 1+1+1 = 3 whenever the binder is a
polymer, which is always the case in this arm. Verified on a real batch: 8 binder
tokens produce 64 entries at 3.0. The value feeds the attention bias, the
triangle multiplication and the readout, so it is not a cosmetic difference.
It appears at three sites in the patch, not one.

The series also carries work beyond A.1.2, which the thesis does not enumerate:
`data/sample/assay_group.py` (assay-grouped batching, a new file),
`data/crop/affinity.py`, `data/parse/schema.py` (16 hunks), `model/loss/
affinity.py`, and memory-safety changes in the diffusion and confidence modules.
A.1.2 is therefore not an exhaustive list of the series.

## Excluded from the diff

In-place backups left by the patching process (`*.pre_p5`, `*.pre_predpath`,
`*.orig`, `*.premem`) and `__pycache__`. These are working state, not history;
`*.pre_p5` in particular is a *pre-patch* copy and would silently revert P5 if
anyone applied it.

## Caveat: three divergent trees

THESIS_GAP.md also records two further boltz trees on trex (`boltz_patched/src` and
`run_003_arch_verify/boltz_src/src`) that differ from each other in six files.
This patch is the **residue** tree only. Patches are kept one per arm, with each
model card stating which tree produced which table, because a merged tree would
attribute the wrong code to the wrong number.
