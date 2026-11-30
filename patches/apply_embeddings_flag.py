#!/usr/bin/env python3
"""Wire trunk-embeddings capture into Boltz2_predictor.py.

WHY
---
Boltz2_predictor.py shells out to `boltz predict`. Stock boltz writes NO trunk
embeddings unless --write_embeddings is passed. The installed boltz DOES support
the flag natively (boltz/data/write/writer.py -> embeddings_<id>.npz, keys s/z),
so no patched boltzina is needed -- but the flag must be in the predictor's own
hardcoded command list, and there is no CLI passthrough to add it at runtime.

Folding without it produces CIFs only, and all the GPU time has to be redone
later purely to obtain embeddings.

WHAT
----
Inserts `"--write_embeddings",` immediately after `"--no_kernels",` in the single
`boltz predict` command list inside run_boltz(). run_boltz is the sole choke point
for every mode, so this one line covers BOTH Stage 1 (--mode affinity_modifications,
Pose B) and Stage 2 (--mode affinity_smiles, Pose A).

Idempotent: re-running is a no-op. RE-RUN THIS AFTER ANY RSYNC that replaces
Boltz2_predictor.py, or the flag is silently lost again.

Usage:  python3 apply_embeddings_flag.py [path-to-Boltz2_predictor.py]
Exit 0 = flag present afterwards. Non-zero = nothing changed, do not fold.
"""
import re
import shutil
import sys
import time
from pathlib import Path

TARGET = Path(sys.argv[1] if len(sys.argv) > 1
              else "/home/nilsbeham/boltz2_project/Boltz2_predictor.py")

def main() -> int:
    if not TARGET.exists():
        print(f"ERROR: {TARGET} not found")
        return 2

    src = TARGET.read_text()

    if '"--write_embeddings"' in src:
        print(f"already wired: --write_embeddings present in {TARGET.name} (no-op)")
        return 0

    # Anchor on the boltz predict command list, so we never touch an unrelated
    # "--no_kernels" elsewhere in the file.
    m = re.search(r'cmd\s*=\s*\[\s*\n(?:.*\n)*?\s*\]', src)
    if not m:
        print("ERROR: could not locate the `cmd = [...]` list in run_boltz()")
        return 3
    block = m.group(0)
    if '"predict"' not in block:
        print("ERROR: located a cmd list, but it is not the `boltz predict` one")
        return 4
    if block.count('"--no_kernels",') != 1:
        print(f"ERROR: expected exactly one '--no_kernels' in the cmd list, "
              f"found {block.count('\"--no_kernels\",')}")
        return 5

    # Match the existing indentation of the --no_kernels line.
    nk = re.search(r'([ \t]*)"--no_kernels",\n', block)
    indent = nk.group(1)
    new_block = block.replace(
        f'{indent}"--no_kernels",\n',
        f'{indent}"--no_kernels",\n'
        f'{indent}# Capture trunk s/z embeddings for affinity fine-tuning. Stock boltz\n'
        f'{indent}# writes none without this; run_boltz is shared, so this covers\n'
        f'{indent}# Stage 1 (Pose B) and Stage 2 (Pose A) alike.\n'
        f'{indent}"--write_embeddings",\n',
        1,
    )

    bak = TARGET.with_suffix(f".py.bak_embflag_{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(TARGET, bak)
    TARGET.write_text(src.replace(block, new_block, 1))

    after = TARGET.read_text()
    if '"--write_embeddings"' not in after:
        shutil.copy2(bak, TARGET)
        print("ERROR: insertion failed; original restored")
        return 6

    import py_compile
    try:
        py_compile.compile(str(TARGET), doraise=True)
    except py_compile.PyCompileError as e:
        shutil.copy2(bak, TARGET)
        print(f"ERROR: patched file does not compile; original restored\n{e}")
        return 7

    print(f"patched  : {TARGET}")
    print(f"backup   : {bak.name}")
    print("inserted : \"--write_embeddings\", after \"--no_kernels\", in run_boltz()")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
