"""Soften Boltz-2's >128-heavy-atom affinity guard from an error to a warning.

Stock boltz 2.2.1 raises ValueError when a ligand passed to the affinity module
exceeds 128 heavy atoms. Peptides routinely do. Without this change, none of the
large-peptide numbers in the thesis can be produced.

Two call sites in boltz/data/parse/schema.py: the CCD branch (`ref_mol`) and the
SMILES branch (`mol_no_h`). Idempotent -- re-running is a no-op.

    python patches/apply_atom_limit.py <site-packages>/boltz

Exit 0 = both sites patched (or already were). Non-zero = nothing changed, do not fold.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

MARKER = "PATCHED (ppikb pipeline)"

REPLACEMENT = '''                    # PATCHED (ppikb pipeline): soften the >128-atom hard reject to a warning so
                    # larger peptide ligands are still scored. Original raised ValueError here.
                    if {var}.GetNumAtoms() > 128:
                        print("WARNING (patched): ligand for affinity has more than 128 atoms; "
                              "scoring anyway (outside the affinity module's supported range).")
                    elif {var}.GetNumAtoms() > 56:'''


def patch(text: str, var: str) -> tuple[str, bool]:
    """Replace the `if <var>.GetNumAtoms() > 128: raise ValueError(...)` block."""
    pattern = re.compile(
        r"([ \t]*)if\s+" + re.escape(var) + r"\.GetNumAtoms\(\)\s*>\s*128\s*:\s*\n"
        r"(?:(?![ \t]*elif\b).*\n)*?"
        r"[ \t]*elif\s+" + re.escape(var) + r"\.GetNumAtoms\(\)\s*>\s*56\s*:",
        re.MULTILINE,
    )
    m = pattern.search(text)
    if not m:
        return text, False
    indent = m.group(1)
    body = REPLACEMENT.format(var=var)
    body = "\n".join(indent + line.lstrip() if line.strip() else line
                     for line in body.split("\n"))
    # keep relative indentation of the print continuation lines
    body = body.replace(indent + '"scoring anyway', indent + '      "scoring anyway')
    return text[:m.start()] + body + text[m.end():], True


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    schema = Path(sys.argv[1]) / "data" / "parse" / "schema.py"
    if not schema.is_file():
        print(f"not found: {schema}")
        return 2

    text = schema.read_text()
    if text.count(MARKER) >= 2:
        print(f"already patched (2 sites)  {schema}  {schema.stat().st_size} bytes")
        return 0

    changed = 0
    for var in ("ref_mol", "mol_no_h"):
        text, did = patch(text, var)
        changed += did

    if changed != 2:
        print(f"expected to patch 2 sites, patched {changed} -- upstream may have changed. "
              "Nothing written.")
        return 1

    shutil.copy2(schema, schema.with_suffix(".py.orig"))
    schema.write_text(text)
    print(f"patched 2 sites  {schema}  {schema.stat().st_size} bytes "
          f"(original saved as schema.py.orig)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
