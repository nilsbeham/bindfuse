"""Self-contained manifest records for the fixed-pose scoring tracks.

Why this exists
---------------
Pose B and Pose C used to *deep-copy Pose A's manifest*:

    work = RUN_ROOT / f"boltz_results_{pdb}"
    record = copy.deepcopy(json.load(open(work/"processed"/"manifest.json"))["records"][0])

and copy its MSA npz files wholesale. Neither track needs anything Pose A computes
(they supply their own coordinates and their own ligand), but the copy made a
successful Pose A run a hard precondition. Measured on CPSet: **38 of 168 entries
have no usable Pose A record: 20 with no manifest file at all, and 18 whose
manifest exists but holds an EMPTY `records` list** (the old code raised
`IndexError` on `records[0]` for those, which is why they read as crashes rather
than as missing input). For all 38, Pose B/C could not run regardless of whether
their own inputs were fine. 18 of the 38 are otherwise fully valid for Pose C
(feasible chemistry, OK Stage-2 SMILES, deposited structure present) and 17 for
Pose B (Stage-1 CIF present).

`build_record` removes that precondition. The record it returns is equivalent to
the one Pose A would have supplied, but derived from the pose being scored.

What is and is not a real dependency
------------------------------------
* **MSA: not a dependency.** Handled by `msa_align.apply_policy`, which crops a
  source alignment onto the chain as the structure holds it. Sources are searched
  PDB-first and then in the sequence-keyed `msa_cache`, so the same receptor folded
  under *any* other entry serves. Pose A's directory is one pool among several, not
  a requirement.
* **Ligand, coordinates, constraints: not dependencies.** Both tracks build these
  themselves already.
* **Receptor chain ORDER: a compatibility choice, not a dependency.** See below.
* **Pocket constraints: not a dependency, but NOT inert either.** They measurably
  change the affinity score (0.5 kcal/mol scale) even with `skip_run_structure=True`,
  and the inherited ones are misnumbered on 18 of 96 entries. Do not delete them on
  the assumption that skipping structure prediction makes them irrelevant. See below.

Receptor chain order
--------------------
`order_receptors` sorts the deposited receptor chains to match the residue counts
of Pose A's record, so the complex CIF's first *k* chains line up with it. Nothing
requires Pose A specifically, but the order determines the CIF that gets scored,
so changing it changes results. Measured over the 130 CPSet entries that DO have a
Pose A record: 53 are single-receptor (order is meaningless) and of the 77
multi-receptor entries, a self-contained "descending residue count" rule reproduces
Pose A's order on 55 and **differs on 22**.

So: when a Pose A record exists it is still used for ordering, purely so historical
numbers stay bit-identical. When it does not, the self-contained rule applies and
there is no previous number to differ from. The *requirement* is gone; the
*preference* is deliberate and is recorded in the returned provenance string.

Pocket constraints
------------------
These are **not** a structural dependency on Pose A; they are the output of
`extract_pocket_residues`, a pure function of any receptor+ligand complex, and both
tracks have one.

But they are **NOT inert** for these tracks, which is the opposite of what the
"pocket constraints only matter while folding" intuition predicts. Verified in the
code and by measurement, then independently re-verified. `skip_run_structure` gates
only the diffusion block (boltzina `model/models/boltz2.py` L498-502), the
confidence module's `x_pred` (L591-595) and `coords_affinity` (L621-623). The trunk
is gated separately on `run_trunk_and_structure` (L438), which both drivers pass
True, so the pairformer loop runs. Pocket constraints enter unconditionally at L429,
`z_init = z_init + self.contact_conditioning(feats)`, and the affinity head reads
`z_affinity = z * cross_pair_mask` (L619), a mask that keeps exactly the
ligand-receptor pairs the pocket marks, so it preserves the perturbation.

Two mechanisms, not one: besides the per-contact BINDER>POCKET markings,
`boltz/data/feature/featurizerv2.py:1018-1023` flips the whole matrix from
UNSELECTED to UNSPECIFIED when nothing matched, and those are distinct learned
parameters. Removing a pocket block therefore changes the pair prior globally.

A useful corollary: a pocket whose contacts ALL miss produces an all-UNSELECTED
matrix that gets flipped to all-UNSPECIFIED, bit-identical to no pocket block. So a
*fully* stale pocket is genuinely inert; a *partially* stale one is not.

Measured (seeded, same process, pocket present vs blanked): the effect is real but
**highly entry-dependent, so do not quote a mean**: model2 ddG 1SLD **1.27**, 1BCK
**0.71**, 2AXI **0.03**, against replicate noise of 4e-5 to 0.02. On 1SLD the two
heads move in opposite directions (model1 -0.53, model2 +1.27), so model2 alone
overstates ensemble sensitivity.

So they must not be dropped on the assumption that they do nothing. The real defect
is that Pose A derives them from the **Stage-1 predicted** complex numbered against
the **full construct**, and Pose C applies them to the **deposited** chain, which is
usually shorter: ~18 of the 96 scored Pose C entries reference residue indices that
do not exist in the structure being scored (1SLD 2 of 30 contacts, 3AV9 15 of 27,
5DX3 9 of 23). Worse, on 3AV9 and 5DX3 the binder `asym_id` is stale too: it names
a receptor chain rather than the ligand, so the prior is written between two
receptor chains.

Fixing that means either re-deriving per scored pose or dropping them everywhere for
consistency with PPIKB (which uses `pocket_constraints: []` throughout). Both change
every Pose C number, so both are scientific decisions requiring a full re-run rather
than part of this decoupling, and deliberately NOT done here. `pocket_source` in the
provenance records which applies, and synthesised records get an empty block because
nothing can be inherited when Pose A never ran.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from rdkit.Chem import Descriptors

#: mol_type ids as boltz writes them into a manifest record.
PROTEIN, NONPOLYMER = 0, 3


def _synth_record(rec_id: str, receptor_order: list[str], ca: dict, mol) -> dict:
    """A manifest record describing exactly the complex CIF we are about to write.

    Chain order mirrors the CIF (receptors in `receptor_order`, then the ligand),
    which is the order `parse_mmcif` assigns asym ids in, so record chain N and
    structure chain N are the same molecule by construction.
    """
    chains = []
    entity_of: dict[int, int] = {}
    for i, cid in enumerate(receptor_order):
        n = int(ca[cid])
        entity_of.setdefault(n, len(entity_of))
        chains.append({
            "chain_id": i,
            "chain_name": cid,
            "mol_type": PROTEIN,
            "cluster_id": -1,
            "msa_id": -1,           # set by msa_align.apply_policy
            "num_residues": n,
            "valid": True,
            "entity_id": entity_of[n],
        })
    lig_idx = len(receptor_order)
    chains.append({
        "chain_id": lig_idx,
        "chain_name": "L",
        "mol_type": NONPOLYMER,
        "cluster_id": -1,
        "msa_id": -1,
        "num_residues": 1,
        "valid": True,
        "entity_id": len(entity_of),
    })
    return {
        "id": rec_id,
        "structure": {"resolution": None, "method": None, "deposited": None,
                      "released": None, "revised": None,
                      "num_chains": len(chains), "num_interfaces": None,
                      "pH": None, "temperature": None},
        "chains": chains,
        "interfaces": [],
        # PPIKB scores its entire dataset this way; see the module docstring for why
        # inheriting Pose A's pocket is not an option when Pose A never ran.
        "inference_options": {"pocket_constraints": [], "contact_constraints": []},
        "templates": [],
        "md": None,
        "affinity": {"chain_id": lig_idx, "mw": float(Descriptors.MolWt(mol))},
    }


def build_record(pdb: str, rec_id: str, receptor_ids: list[str], ca: dict, mol,
                 run_root: Path, order_receptors) -> tuple[dict, list[str], str]:
    """Manifest record + receptor chain order for a fixed-pose scoring run.

    Uses Pose A's record when a genuine one exists; that keeps every historical number
    bit-identical, and it is the only way to reproduce the chain ordering on the 22
    multi-receptor entries where a self-contained rule disagrees. Falls back to a
    synthesised record when it does not, so a missing Pose A no longer blocks the
    entry. "Genuine" is checked, not assumed: run_root follows --stage1-root, so the
    manifest found here is not necessarily an affinity record; see the gate below.

    `order_receptors` is passed in rather than imported to avoid a circular import;
    both drivers already define it.

    Returns (record, receptor_order, provenance).
    """
    man = Path(run_root) / f"boltz_results_{pdb}" / "processed" / "manifest.json"
    records = []
    if man.exists():
        try:
            records = json.load(open(man)).get("records") or []
        except (OSError, ValueError):
            records = []

    # A record is only REUSABLE if it is genuinely a Pose A record. Pose A folded the
    # peptide as a SMILES LIGAND, so its record has a NONPOLYMER chain and an affinity
    # block naming it, and every assumption below rests on that shape: the PROTEIN
    # chains are exactly the receptors, and the record already describes a
    # receptor+ligand complex like the one this driver writes.
    #
    # A record from an affinity_modifications tree looks nothing like that: the peptide
    # is a POLYMER there, so it is mol_type PROTEIN alongside the receptors and
    # "affinity" is null. That tree became reachable here when --stage1-root started
    # steering run_root (build_record is handed work.parent, and work follows the
    # Stage-1 root), and inheriting one of its records is wrong three times over:
    # protein_nres counts the peptide, so order_receptors runs one iteration past the
    # receptors and raises "min() iterable argument is empty"; the chains do not describe
    # the complex CIF actually written; and affinity=null makes predict_affinity filter
    # the record out and write no json at all. Synthesis describes the written complex
    # exactly, so fall through to it and name the reason in the provenance column.
    poseA = copy.deepcopy(records[0]) if records else None
    why_not = "no-poseA"
    if poseA is not None:
        rchains = poseA.get("chains") or []
        nprot = sum(1 for c in rchains if c["mol_type"] == PROTEIN)
        if not any(c["mol_type"] == NONPOLYMER for c in rchains) or not poseA.get("affinity"):
            poseA, why_not = None, "poseA-record-rejected:not-an-affinity-record"
        elif nprot != len(receptor_ids):
            # The chain ordering this record exists to reproduce cannot be reproduced
            # from a record that disagrees with the pose about how many receptors there
            # are. Degrade visibly rather than mis-order (or exhaust `remaining`).
            poseA, why_not = None, f"poseA-record-rejected:{nprot}-protein-vs-{len(receptor_ids)}-receptor"

    if poseA is not None:
        record = poseA
        record["id"] = rec_id
        protein_nres = [c["num_residues"] for c in record["chains"]
                        if c["mol_type"] == PROTEIN]
        order = order_receptors(receptor_ids, ca, protein_nres)
        # DROP the inherited pocket. Decided 2026-08-04, matching PPIKB, which
        # scores all 1,739 of its chains with an empty block. These constraints
        # are NOT inert (see above), because they condition the trunk, but the ones
        # inherited here were computed for Pose A's Stage-1 pose against the full
        # construct and are stale for the pose actually being scored: wrong
        # residue indices on ~18 of 96 entries and, on 3AV9/5DX3, a binder
        # asym_id naming a receptor chain instead of the ligand. Applying a
        # known-wrong prior is worse than applying none, and re-deriving per pose
        # was explicitly declined in favour of consistency with PPIKB.
        npocket = len((record.get("inference_options") or {})
                      .get("pocket_constraints") or [])
        record.setdefault("inference_options", {})["pocket_constraints"] = []
        record["inference_options"].setdefault("contact_constraints", [])
        return record, order, f"poseA-record(pocket-dropped={npocket})"

    # No usable Pose A. Order by descending residue count, ties by chain id, so the
    # choice is deterministic and does not depend on any other track having run.
    order = sorted(receptor_ids, key=lambda c: (-int(ca[c]), c))
    record = _synth_record(rec_id, order, ca, mol)
    return record, order, f"synthesised({why_not}, pocket=0)"
