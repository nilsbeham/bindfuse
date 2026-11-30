"""Check that src/bindfuse/ is a well formed package and every import resolves.

The modules were written as flat scripts that imported each other by bare name.
Grouping them into packages made every one of those imports a latent failure, so
this script asserts the repair holds:

  1. every module parses,
  2. every directory holding a module is a package (it has __init__.py),
  3. every relative import names a module or package that exists in the tree,
  4. no import of a non relative name collides with a module name in the tree,
     which is the old failure mode returning.

The check is static: it reads the source with ast and never executes it, so it
needs only the standard library and runs on a laptop. It therefore says nothing
about third party dependencies. Most modules need PyTorch, Boltz-2, hydra or
RDKit to actually run, and that is stated in README.md.

    python reproduce/check_imports.py

Exits 1 on any failure.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
PKG = SRC / "bindfuse"

# Three imports deliberately name a module that is not inside this package.
#
# Two reach the combiner, which is published at the repository root rather than
# under src/. The path is asserted to exist, so a move cannot break it silently.
OUTSIDE = {
    ("bindfuse/arms/gems/tools/run_analysis.py", "peptide_ensemble"): "fusion/peptide_ensemble.py",
    ("bindfuse/arms/gems/tools/test_methods.py", "peptide_ensemble"): "fusion/peptide_ensemble.py",
}
# One reaches upstream PPISeq's own train.py, which is not redistributed here.
NOT_SHIPPED = {("bindfuse/arms/plm/ppiseq_repro/smoke_test.py", "train")}


def modules() -> list[Path]:
    return sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)


def dotted(p: Path) -> str:
    """Package path of a module file, e.g. bindfuse.poses.rmsd."""
    rel = p.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def resolve(target: str) -> bool:
    """True if a dotted name under bindfuse exists as a module or a package."""
    base = SRC.joinpath(*target.split("."))
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def main() -> int:
    failures: list[str] = []
    mods = modules()
    names = {p.stem for p in mods if p.stem != "__init__"}
    n_rel = 0

    # 2. every directory holding a module is a package
    for d in sorted({p.parent for p in mods}):
        if not (d / "__init__.py").is_file():
            failures.append(f"{d.relative_to(ROOT)}: holds modules but has no __init__.py")

    for p in mods:
        rel = p.relative_to(SRC).as_posix()
        # 1. it parses
        try:
            tree = ast.parse(p.read_text(), filename=str(p))
        except SyntaxError as exc:
            failures.append(f"{rel}: syntax error line {exc.lineno}: {exc.msg}")
            continue

        here = dotted(p).rsplit(".", 1)[0] if p.stem != "__init__" else dotted(p)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                # 3. relative import resolves
                n_rel += 1
                up = here.split(".")
                if node.level > len(up):
                    failures.append(f"{rel}:{node.lineno}: relative import past the package root")
                    continue
                anchor = ".".join(up[: len(up) - node.level + 1])
                base = f"{anchor}.{node.module}" if node.module else anchor
                if not resolve(base):
                    failures.append(f"{rel}:{node.lineno}: no module {base}")
                    continue
                # a from import may name submodules rather than attributes
                for alias in node.names:
                    cand = f"{base}.{alias.name}"
                    if (SRC.joinpath(*cand.split("."))).is_dir() and not resolve(cand):
                        failures.append(f"{rel}:{node.lineno}: {cand} is a directory, not a package")
            else:
                # 4. no absolute import shadows a module in the tree
                if isinstance(node, ast.Import):
                    targets = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    targets = [node.module]
                else:
                    continue
                for t in targets:
                    top = t.split(".")[0]
                    if top == "bindfuse":
                        if not resolve(t):
                            failures.append(f"{rel}:{node.lineno}: no module {t}")
                    elif (rel, top) in OUTSIDE:
                        if not (ROOT / OUTSIDE[(rel, top)]).is_file():
                            failures.append(
                                f"{rel}:{node.lineno}: imports {top!r} from "
                                f"{OUTSIDE[(rel, top)]}, which is missing")
                    elif top in names and (rel, top) not in NOT_SHIPPED:
                        failures.append(
                            f"{rel}:{node.lineno}: imports {top!r} by bare name, but "
                            f"{top}.py is a module in this package")

    print(f"{len(mods)} modules parsed, {n_rel} relative imports resolved, "
          f"{len({p.parent for p in mods})} packages")
    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: every module parses and every intra-package import resolves.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
