#!/usr/bin/env python3
"""subset_ppb_cache.py -- narrow the ppb embedding cache to the strict2 row set.

The strict2 drop list is a strict SUPERSET of the drop list the current cache was
built under (verified: 0 rows dropped by the old filter survive the new one), so
every row the new dataset needs is already embedded. Re-running the backbone
would recompute ~5.6 GiB of identical fp16 tensors and reintroduce the one
failure mode in this pipeline that produces no error -- a half-written memmap.

So this writes an index VIEW instead: the offsets still address the same memmap,
the .npy files are symlinked, and nothing is recomputed. Same trick
build_inner_split.py uses for train_core/train_dev.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
CACHE = HERE / "cache"


def main() -> int:
    for split in ("train", "val", "test"):
        rows = [json.loads(l) for l in (HERE / f"data/ppb_{split}.jsonl").read_text().splitlines()
                if l.strip()]
        want = {r["id"] for r in rows}
        src = json.loads((CACHE / f"ppb_{split}_index.json").read_text())
        keep = [e for e in src if e["id"] in want]
        missing = want - {e["id"] for e in src}
        assert not missing, (f"{len(missing)} rows are not in the existing cache "
                             f"(e.g. {sorted(missing)[:3]}) -- re-embed instead of subsetting")
        assert [e["id"] for e in keep] == [r["id"] for r in rows], \
            "order differs between jsonl and cache view; the trainer pairs them positionally"
        out = CACHE / f"ppb2_{split}_index.json"
        out.write_text(json.dumps(keep))
        for side in ("ligand", "receptor"):
            link = CACHE / f"ppb2_{split}_{side}.npy"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(f"ppb_{split}_{side}.npy")
        print(f"  ppb2_{split:5s} {len(src):5d} -> {len(keep):5d} rows (view, 0 bytes copied)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
