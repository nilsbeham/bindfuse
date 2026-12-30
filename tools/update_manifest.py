#!/usr/bin/env python3
"""Rewrite MANIFEST.tsv from the current working tree.

`reproduce/check_manifest.py` verifies that every git-tracked file matches the sha256 in
MANIFEST.tsv and that nothing is unlisted, and tells you to regenerate the manifest when it
does not. This is what regenerates it.

`source_host` records which machine a file came from and cannot be derived from the tree, so
existing values are preserved. A file not already listed is attributed to --host, which
defaults to the machine you are on. MANIFEST.tsv never lists itself: it cannot contain its
own hash.

Usage:
    python tools/update_manifest.py            # preserve hosts, new files -> this host
    python tools/update_manifest.py --check     # report what would change, write nothing
"""

import argparse
import csv
import hashlib
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "MANIFEST.tsv"
SELF = "MANIFEST.tsv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    return [p for p in out.stdout.splitlines() if p and p != SELF]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=socket.gethostname().split(".")[0],
                    help="source_host for files not already listed")
    ap.add_argument("--check", action="store_true",
                    help="report changes without writing")
    args = ap.parse_args()

    existing = {}
    if MANIFEST.exists():
        with open(MANIFEST, encoding="utf-8") as fh:
            existing = {r["path"]: r for r in csv.DictReader(fh, delimiter="\t")}

    rows, added, changed, removed = [], [], [], []
    for rel in sorted(tracked_files()):
        path = ROOT / rel
        if not path.is_file():
            continue
        digest = sha256(path)
        prior = existing.get(rel)
        host = prior["source_host"] if prior else args.host
        if prior is None:
            added.append(rel)
        elif prior["sha256"] != digest:
            changed.append(rel)
        rows.append((rel, digest, host))

    listed = {r[0] for r in rows}
    removed = [p for p in existing if p not in listed and p != SELF]

    for label, items in (("new", added), ("changed", changed), ("gone", removed)):
        for item in items:
            print(f"  {label:8s} {item}")
    if not (added or changed or removed):
        print("MANIFEST.tsv is already current.")
        return 0

    if args.check:
        print(f"\n{len(added)} new, {len(changed)} changed, {len(removed)} gone. "
              f"Nothing written (--check).")
        return 1

    with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["path", "sha256", "source_host"])
        writer.writerows(rows)

    print(f"\nwrote {len(rows)} entries to MANIFEST.tsv "
          f"({len(added)} new, {len(changed)} changed, {len(removed)} gone)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
