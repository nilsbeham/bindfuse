"""Check that src/bindfuse/ is a well formed package and every import resolves.

The modules were written as flat scripts that imported each other by bare name.
Grouping them into packages made every one of those imports a latent failure, and
renaming them for release made a second class: imports naming a module that is
still here under a different name. This script asserts both repairs hold:

  1. every module parses,
  2. every directory holding a module is a package (it has __init__.py),
  3. every relative import names a module or package that exists in the tree,
  4. every absolute import is the standard library, a dependency declared in
     pyproject.toml, an upstream project installed from source, or one of the
     three documented imports that leave the package. Anything else fails,
     which is what catches a bare name or a stale pre release name.

The check is static: it reads the source with ast and never executes it, so it
needs only the standard library and runs on a laptop. It therefore says nothing
about whether a dependency is installed. Most modules need PyTorch, Boltz-2,
hydra or RDKit to actually run, and docs/INSTALL.md covers that.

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

# import name -> distribution name, which must appear in pyproject.toml.
DEPENDENCIES = {
    "Bio": "biopython",
    "boltz": "boltz",
    "boltzina": "boltzina",
    "chembl_webresource_client": "chembl-webresource-client",
    "datasets": "datasets",
    "gemmi": "gemmi",
    "hydra": "hydra-core",
    "numpy": "numpy",
    "omegaconf": "omegaconf",
    "openpyxl": "openpyxl",
    "p2smi": "p2smi",
    "pandas": "pandas",
    "parasail": "parasail",
    "pytorch_lightning": "pytorch-lightning",
    "rdkit": "rdkit",
    "requests": "requests",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "torch": "torch",
    "torch_geometric": "torch-geometric",
    "wandb": "wandb",
    "yaml": "pyyaml",
}

# Not on PyPI: installed from their own repositories. See docs/INSTALL.md.
UPSTREAM = {
    "ppiseq": "PPISeq",
    "gems_compat": "GEMS",
    "model": "GEMS",
    "Dataset": "GEMS",
}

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
    parts = list(p.relative_to(SRC).with_suffix("").parts)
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
    n_rel = 0
    n_abs = 0
    seen: set[str] = set()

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

        here = dotted(p) if p.stem == "__init__" else dotted(p).rsplit(".", 1)[0]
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

            # 4. absolute imports
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module]
            else:
                continue
            for t in targets:
                n_abs += 1
                top = t.split(".")[0]
                seen.add(top)
                if top == "bindfuse":
                    if not resolve(t):
                        failures.append(f"{rel}:{node.lineno}: no module {t}")
                elif (rel, top) in OUTSIDE:
                    if not (ROOT / OUTSIDE[(rel, top)]).is_file():
                        failures.append(f"{rel}:{node.lineno}: imports {top!r} from "
                                        f"{OUTSIDE[(rel, top)]}, which is missing")
                elif (rel, top) in NOT_SHIPPED or top in UPSTREAM or top in DEPENDENCIES:
                    continue
                elif top not in sys.stdlib_module_names:
                    failures.append(
                        f"{rel}:{node.lineno}: imports {top!r}, which is neither the standard "
                        f"library, a module in this package, nor a declared dependency")

    # the dependency table and pyproject.toml must agree, in both directions
    manifest = (ROOT / "pyproject.toml").read_text()
    for imp, dist in sorted(DEPENDENCIES.items()):
        if dist not in manifest:
            failures.append(f"pyproject.toml does not declare {dist!r}, imported as {imp!r}")
        if imp not in seen:
            failures.append(f"{imp!r} is listed as a dependency but imported nowhere in src/")

    print(f"{len(mods)} modules parsed, {len({p.parent for p in mods})} packages, "
          f"{n_rel} relative and {n_abs} absolute imports checked, "
          f"{len(DEPENDENCIES)} declared dependencies")
    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: every module parses and every import resolves.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
