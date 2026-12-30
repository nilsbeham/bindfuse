# bindfuse — working notes

## The check suite is standard-library only

`README.md` states that `reproduce/check_thesis.py` "uses the standard library only: no
numpy, no scipy", `pyproject.toml` declares `dependencies = []`, and `.github/workflows/check.yml`
installs nothing. Anything added under `reproduce/` must hold to that, or all three become
false at once and CI fails on every push.

This bit once: `reproduce/figure_4_7.py` imported numpy for a least-squares fit. It passed
locally, where numpy is installed, and failed in CI on every push until the fit was moved to
`bindfuse.stats.ols_beta`.

Before pushing anything new under `reproduce/`, run it with numpy made unimportable:

```bash
D=$(mktemp -d); echo 'raise ImportError("blocked")' > "$D/numpy.py"
PYTHONPATH=$D python3 reproduce/check_thesis.py
```

Linear algebra already available in the standard library path: `bindfuse.stats.ols_beta`,
`ols_apply`, `residuals`, `pearson`, `spearman`, and `bindfuse.fusion.fit_offsets`,
`debiased_mean`. `fusion/peptide_ensemble.py` is the numpy implementation the thesis ran —
reproduce scripts should agree with it, not import it.

## Regenerate the manifest last, then stage it

`tools/update_manifest.py` reads `git ls-files`, so new files must be staged before it runs —
but it writes `MANIFEST.tsv` after that staging, so a plain `git commit` leaves the refreshed
manifest out and `check_manifest.py` then reports the files as DRIFTED. Correct order:

```bash
git add -A && python3 tools/update_manifest.py && git add MANIFEST.tsv && git commit
```

## Release invariants

- `data/cpset/*.csv` carries CPSet affinity values. CPSet ships with no licence, so the
  Hugging Face release strips that column and `LICENSES.md` says so. Making this repository
  public publishes those values — that is Nils's decision, not an agent's.
- The 1,464 PDBbind-derived affinity labels stay withheld; `restricted_complement/` on
  Hugging Face holds the identifiers and a join script instead. The *structures* are released
  — the claim that 386 were withheld was wrong and has been corrected in both repositories.
- Commits carry no AI attribution. Use `git -c user.name="Nils Beham"` and no trailer.
