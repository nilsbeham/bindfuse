"""Check MANIFEST.tsv against the files it claims to describe.

Every released file is listed with its sha256 and the machine it came from. This
recomputes all of them. A drift means either a file changed after the manifest was
written, or a file was added and never recorded -- both of which make the manifest
worse than useless, because it looks authoritative while being wrong.

Exits 1 on any missing file, hash drift, or untracked file.
"""
import csv
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = ("MANIFEST.tsv",)


def tracked():
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        return None          # not a git checkout (e.g. an unpacked tarball)
    return {f for f in out.stdout.split()
            if "__pycache__" not in f and not f.endswith(".pyc")
            and f not in SKIP and os.path.isfile(os.path.join(ROOT, f))}


def main() -> int:
    with open(os.path.join(ROOT, "MANIFEST.tsv"), newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    missing, drifted = [], []
    for r in rows:
        p = os.path.join(ROOT, r["path"])
        if not os.path.exists(p):
            missing.append(r["path"])
            continue
        if hashlib.sha256(open(p, "rb").read()).hexdigest() != r["sha256"]:
            drifted.append(r["path"])

    for p in missing:
        print(f"  MISSING   {p}")
    for p in drifted:
        print(f"  DRIFTED   {p}   (file changed since the manifest was written)")

    untracked = []
    live = tracked()
    if live is not None:
        untracked = sorted(live - {r["path"] for r in rows})
        for p in untracked:
            print(f"  UNLISTED  {p}   (in the repo, absent from the manifest)")

    bad = len(missing) + len(drifted) + len(untracked)
    if bad:
        print(f"  {bad} problem(s) -- regenerate MANIFEST.tsv")
        return 1
    print(f"  MANIFEST.tsv: all {len(rows)} files present and unchanged"
          + ("" if live is None else ", nothing unlisted"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
