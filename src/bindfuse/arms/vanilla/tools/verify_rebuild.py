#!/usr/bin/env python3
"""Prove that build_dataset.build_structure() reproduces the pre_affinity_*.npz
that boltz itself writes.

Run this against an inference directory produced WITH affinity requested, so
both the native npz and the CIF we rebuild from came out of the same forward
pass.  Every array is compared field by field; coords are additionally reported
as a max absolute delta so a rounding-only difference is visible rather than
hidden behind a boolean.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from .build_dataset import build_structure  # noqa: E402
from dataclasses import asdict  # noqa: E402


def main(run_dir: Path) -> int:
    pairs = sorted(run_dir.glob("boltz_results_*/predictions/*"))
    if not pairs:
        print("no predictions found"); return 1
    worst = 0.0
    n_ok = n_bad = 0
    for pdir in pairs:
        rid = pdir.name
        native_p = pdir / f"pre_affinity_{rid}.npz"
        if not native_p.exists():
            print(f"{rid}: SKIP (no native pre_affinity npz -- run had no affinity block)")
            continue
        proc = pdir.parent.parent / "processed" / "structures" / f"{rid}.npz"
        rebuilt = asdict(build_structure(proc, pdir / f"{rid}_model_0.cif"))
        native = dict(np.load(native_p, allow_pickle=True))

        if set(native) != set(rebuilt):
            print(f"{rid}: FIELD SET differs {set(native) ^ set(rebuilt)}"); n_bad += 1; continue

        bad = []
        for k in sorted(native):
            a, b = native[k], np.asarray(rebuilt[k])
            if a.shape != b.shape:
                bad.append(f"{k}: shape {a.shape} vs {b.shape}"); continue
            if a.dtype.names:
                for fld in a.dtype.names:
                    fa, fb = a[fld], b[fld]
                    if fa.dtype.kind == "f":
                        d = float(np.abs(fa - fb).max()) if fa.size else 0.0
                        worst = max(worst, d)
                        if d > 1e-4:
                            bad.append(f"{k}.{fld}: max|delta|={d:.3e}")
                    elif not np.array_equal(fa, fb):
                        bad.append(f"{k}.{fld}: not equal")
            elif not np.array_equal(a, b):
                bad.append(f"{k}: not equal")

        if bad:
            print(f"{rid}: MISMATCH -> {bad}"); n_bad += 1
        else:
            print(f"{rid}: OK  ({len(native['atoms'])} atoms)"); n_ok += 1

    print(f"\n{n_ok} exact, {n_bad} mismatched; worst float delta over all fields: {worst:.3e} A")
    return 0 if n_bad == 0 and n_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
