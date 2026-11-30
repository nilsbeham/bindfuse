"""Verify the frozen provenance snapshots against their recorded hashes.

The code that produced a published result and the current code in src/ are not
always the same file. This asserts that the snapshot is intact and that the
divergence from src/ is still exactly what provenance/README.md documents --
so the discrepancy can never drift silently.

    python reproduce/check_provenance.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "provenance" / "ppikb-pose-c-2026-08-04"

# module -> (snapshot sha256, src/ relative path, src/ sha256 if it differs, else None)
# The src/ hashes are the ones printed in provenance/README.md.
EXPECTED = {
    "Boltz2_predictor.py":             ("9ec807e5", "poses/predictor.py",               "662b06cd"),
    "affinity_experimental_driver.py": ("d6e2bd31", "poses/drivers/experimental.py",    "dc4b6587"),
    "peptide_completion.py":           ("b8919c6a", "poses/completion.py",              "9b6b99a5"),
    "ppikb_boltzina_pipeline.py":      ("40898e57", "poses/drivers/ppikb_boltzina.py",  "067b1f6a"),
    "smiles_gen.py":                   ("8366f2f2", "smiles/generate.py",               "72f4cf84"),
    "pose_inputs.py":                  ("d4bd7df2", "poses/pose_inputs.py",             "b7ca2231"),
    # diverges deliberately: the machine-specific ~/Desktop default and the
    # import-time os.makedirs were removed for release. See provenance/README.md.
    "calculate_rmsd.py":               ("3a483648", "poses/rmsd.py",                    "5c1aca44"),
    "detect_cyclization.py":           ("cc57945c", "smiles/cyclization.py",            "0d1ca9b4"),
    "extend_p2smi.py":                 ("84ed3399", "smiles/extend_p2smi.py",           None),
    # these two import each other; the bare-name imports were made relative so the
    # package imports. One line each, nothing else. See provenance/README.md.
    "msa_align.py":                    ("0a2954d2", "core/msa_align.py",                "f6a6e48f"),
    "msa_cache.py":                    ("aba08786", "core/msa_cache.py",                "2e6f009c"),
    "peptide_caps.py":                 ("ae8001fa", "smiles/caps.py",                   "1475d1da"),
    "peptide_chain_select.py":         ("3985ed7d", "core/chains.py",                   None),
}


def sha8(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8]


def main() -> int:
    failures = []
    print(f"{'module':34s}{'snapshot':>10s}{'src/':>10s}   status")
    for name, (want_snap, src_rel, want_src) in sorted(EXPECTED.items()):
        should_differ = want_src is not None
        snap_p = SNAP / name
        src_p = ROOT / "src" / "bindfuse" / src_rel
        if not snap_p.is_file():
            failures.append(f"{name}: missing from snapshot")
            continue
        if not src_p.is_file():
            failures.append(f"{name}: {src_rel} missing from src/")
            continue
        got_snap, got_src = sha8(snap_p), sha8(src_p)
        if got_snap != want_snap:
            failures.append(f"{name}: snapshot {got_snap} != recorded {want_snap}")
        differs = got_snap != got_src
        if differs != should_differ:
            failures.append(
                f"{name}: {'differs from' if differs else 'now matches'} src/, "
                f"but README records the opposite")
        elif differs and got_src != want_src:
            failures.append(f"{name}: src/ {got_src} != recorded {want_src}")
        print(f"{name:34s}{got_snap:>10s}{got_src:>10s}   "
              f"{'differs (expected)' if differs else 'identical'}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: snapshot intact; 11 modules differ from src/, 2 identical, as documented.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
