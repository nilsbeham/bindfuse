"""Extract Phase-1 reproduction metrics from a ppiseq training run.

Model selection follows the repo's own config: the best epoch is the one with
the highest `eval_validation_spearman` (metric_for_best_model, greater_is_better),
and the reported test numbers are that same epoch's test metrics -- which is what
`load_best_model_at_end=True` restores.

Sources, in order of preference:
  1. trainer_state.json inside the saved checkpoint (authoritative log_history)
  2. the run's stdout log (the metric dicts Trainer prints each epoch)
"""
import ast
import glob
import json
import os
import re
import sys

PUBLISHED = {
    "run1": dict(
        label="Prot-T5 + ConvBERT-PAD",
        spearman=(0.48, 0.03), pearson=(0.51, 0.02), rmse=(1.42, 0.10),
        val_spearman=(0.48, 0.02),
    ),
    "run2": dict(
        label="Ankh2-Ext1 + Finetuning-HP",
        spearman=(0.47, 0.01), pearson=(0.48, 0.01), rmse=(1.45, 0.13),
        val_spearman=(0.48, 0.01),
    ),
}


def from_trainer_state(run_dir):
    hits = glob.glob(os.path.join(run_dir, "**", "trainer_state.json"),
                     recursive=True)
    if not hits:
        return None
    newest = max(hits, key=os.path.getmtime)
    with open(newest) as f:
        return json.load(f)["log_history"], newest


def from_stdout(log_path):
    if not os.path.exists(log_path):
        return None
    hist = []
    pat = re.compile(r"\{'eval_[^}]*\}")
    with open(log_path, errors="replace") as f:
        for line in f:
            for m in pat.finditer(line):
                try:
                    hist.append(ast.literal_eval(m.group(0)))
                except (ValueError, SyntaxError):
                    pass
    return (hist, log_path) if hist else None


def merge_by_epoch(hist):
    """Trainer logs validation and test as separate records; join on epoch."""
    per_epoch = {}
    for rec in hist:
        if not any(k.startswith("eval_") for k in rec):
            continue
        ep = round(float(rec.get("epoch", -1)), 4)
        per_epoch.setdefault(ep, {}).update(rec)
    return per_epoch


def fmt(v, published, name):
    mean, sd = published
    delta = v - mean
    within = abs(delta) <= sd
    flag = "within" if within else ("OUTSIDE" if abs(delta) > 2 * sd else "near-edge")
    return (f"  {name:22s} ours={v:+.4f}   published={mean:.2f} +/- {sd:.2f}   "
            f"delta={delta:+.4f}  [{flag}]")


def main(run_key, run_dir, log_path):
    # save_total_limit=1 + load_best_model_at_end means the retained checkpoint
    # is the BEST epoch, so its trainer_state.json stops at that epoch and hides
    # the later (early-stopped) ones. The stdout log has the full history. Take
    # whichever source yields more evaluated epochs.
    candidates = [s for s in (from_trainer_state(run_dir), from_stdout(log_path))
                  if s is not None]
    if not candidates:
        print(f"no metrics found for {run_key} "
              f"(looked in {run_dir} and {log_path})")
        return 1

    def usable_of(hist):
        return {e: m for e, m in merge_by_epoch(hist).items()
                if "eval_validation_spearman" in m and "eval_test_spearman" in m}

    hist, origin = max(candidates, key=lambda s: len(usable_of(s[0])))
    usable = usable_of(hist)
    if not usable:
        print(f"metrics found in {origin} but no epoch has both val and test")
        return 1

    best_ep = max(usable, key=lambda e: usable[e]["eval_validation_spearman"])
    m = usable[best_ep]
    p = PUBLISHED[run_key]

    print(f"=== {run_key}: {p['label']} ===")
    print(f"source: {origin}")
    print(f"epochs evaluated: {len(usable)}   "
          f"best epoch (by eval_validation_spearman): {best_ep:g}")
    print("  -- validation --")
    print(fmt(m["eval_validation_spearman"], p["val_spearman"], "Spearman (val)"))
    print("  -- test (model selected on validation) --")
    print(fmt(m["eval_test_spearman"], p["spearman"], "Spearman (test)"))
    print(fmt(m["eval_test_pearsonr"], p["pearson"], "Pearson  (test)"))
    print(fmt(m["eval_test_rmse"], p["rmse"], "RMSE     (test)"))
    print("\n  per-epoch trajectory (val_spearman -> test_spearman):")
    for e in sorted(usable):
        mk = " <-- best" if e == best_ep else ""
        print(f"    epoch {e:5g}: {usable[e]['eval_validation_spearman']:+.4f} -> "
              f"{usable[e]['eval_test_spearman']:+.4f}{mk}")
    return 0


if __name__ == "__main__":
    key = sys.argv[1]
    root = "/home/nilsbeham/ppiseq_iso_2026-08-05"
    # Trainer's output_dir is "weights/" + run_name, resolved against the launch
    # directory (hydra.job.chdir stays False here), and run_name embeds the ckpt
    # id, so "Rostlab/..." nests one extra level under weights/backbone_<org>/.
    dirs = {"run1": "weights/backbone_Rostlab",
            "run2": "weights/backbone_ElnaggarLab"}
    logs = {"run1": "logs/run1.log", "run2": "logs/run2.log"}
    sys.exit(main(key, os.path.join(root, dirs[key]), os.path.join(root, logs[key])))
