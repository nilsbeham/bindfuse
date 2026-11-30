#!/usr/bin/env bash
# run_v2d_grid.sh -- the PLM arm under PROTOCOL_v2d.md.
#
# Every learning rate in this file is screened over THREE seeds and is eligible
# only if all three are usable; see tools/pick_lr_stable.py for why a one-seed
# screen is not evidence of stability. Every checkpoint is the epoch with the
# highest PEARSON r on that stage's monitor split. Our val and test are read
# once, at the end, and never select anything.
#
# Sequential by necessity: the stage-1 learning rate determines the warm
# initialisation, which the stage-2 grid then depends on.
set -u
H=/home/nilsbeham/ppiseq_v2split_2026-08-27
PY=/home/nilsbeham/ppiseq_iso_2026-08-05/ppiseq-env/bin/python
cd "$H"
die() { echo "ABORT: $*" >&2; exit 1; }
step() { echo; echo "=== $* $(date +%H:%M:%S) ==="; }
SEEDS="7 11 23"

run() {  # run <tag> <args...>
  local TAG="$1"; shift
  [ -f "out/$TAG/summary.json" ] && { echo "  skip $TAG (exists)"; return 0; }
  "$PY" train_head.py "$@" --tag "$TAG" > "logs/$TAG.log" 2>&1
  printf '  %-28s %s\n' "$TAG" "$(grep -o 'stopped_reason=.*' "logs/$TAG.log" | tail -1)"
}

step "[0/7] integrity: our splits and every cache"
md5sum -c data/OUR_SPLITS.md5 || die "our train/val/test changed"
"$PY" tools/verify_cache.py ppb2_train ppb2_val train val test train_core train_dev \
    > logs/v2d_verify_cache.log 2>&1 || die "cache verification failed"
tail -1 logs/v2d_verify_cache.log

# ---------------------------------------------------------------- stage 1
step "[1/7] STAGE 1 GRID -- PPI pretraining, 4 lrs x 3 seeds"
S1ARGS=(--arm scratch --train-split ppb2_train --val-split ppb2_val
        --batch-mode random --rank-weight 0 --monitor pearson
        --accum-samples 32 --max-rows 32 --token-budget 12000
        --epochs 30 --patience 5)
for LR in 5e-4 2e-4 1e-4 5e-5; do
  for S in $SEEDS; do run "v2d_s1_lr${LR}_s${S}" "${S1ARGS[@]}" --lr "$LR" --seed "$S"; done
done

step "[2/7] stage-1 lr by the pre-registered rule"
LR1=$("$PY" tools/pick_lr_stable.py --glob 'out/v2d_s1_lr*/summary.json' \
      2>&1 | tee logs/v2d_pick_lr_stage1.txt | tail -1) || die "no stable stage-1 lr"
cat logs/v2d_pick_lr_stage1.txt
echo "stage-1 lr = $LR1"

step "[3/7] PPI-ONLY FLOOR -- stage-1 heads on our data, no peptide ever seen"
S1=$(ls -d out/v2d_s1_lr${LR1}_s*/ | sed 's|$|head_best.pt|;s|^|--head |' | tr '\n' ' ')
[ -n "$S1" ] || die "no stage-1 heads at lr $LR1"
"$PY" score_v2.py --name v2d_ppi_only --arm scratch --splits val,test $S1 \
    2>&1 | tee logs/v2d_ppi_only.log | grep -vE "^Using the latest|legacy|fresh head" \
    || die "floor scoring failed"

# ---------------------------------------------------------------- stage 2
step "[4/7] STAGE 2 GRID -- PPI->FT, 4 lrs x 3 seeds"
# The warm initialisation is the stage-1 seed with the highest ppb2_val Pearson
# at the chosen lr. Fixed by rule, on THEIR monitor split, before our data.
INIT=$("$PY" - "$LR1" <<'PYX'
import json, sys
from pathlib import Path
lr = float(sys.argv[1])
runs = [json.loads(f.read_text()) for f in Path("out").glob("v2d_s1_lr*/summary.json")]
ok = [d for d in runs if d["usable"] and float(d["lr"]) == lr]
if not ok: sys.exit("no usable stage-1 head at the chosen lr")
b = max(ok, key=lambda d: d["best"])
print(f"  warm init: {b['tag']}  ppb2_val pearson {b['best']:+.4f} @ epoch {b['best_epoch']}",
      file=sys.stderr)
print(f"out/{b['tag']}/head_best.pt")
PYX
) || die "no warm init"
echo "$INIT"
FTARGS=(--arm warm --init-head "$INIT" --train-split train_core --val-split train_dev
        --batch-mode assay --rank-weight 0 --monitor pearson
        --accum-samples 32 --epochs 40 --patience 10)
for LR in 5e-4 2e-4 1e-4 3e-5; do
  for S in $SEEDS; do run "v2d_ft_lr${LR}_s${S}" "${FTARGS[@]}" --lr "$LR" --seed "$S"; done
done

step "[5/7] CONTROL GRID -- peptide-only, 5 lrs x 3 seeds"
# Same head, same loss, same batching, same monitor, same selection rule. Only
# the initialisation differs. The grid extends one step higher because a fresh
# head tolerates a larger step than a warm one; both arms are screened by the
# identical procedure, which is what makes the comparison fair.
PPARGS=(--arm scratch --train-split train_core --val-split train_dev
        --batch-mode assay --rank-weight 0 --monitor pearson
        --accum-samples 32 --epochs 40 --patience 10)
for LR in 1e-3 5e-4 2e-4 1e-4 3e-5; do
  for S in $SEEDS; do run "v2d_pep_lr${LR}_s${S}" "${PPARGS[@]}" --lr "$LR" --seed "$S"; done
done

step "[6/7] stage-2 learning rates by the pre-registered rule"
LRF=$("$PY" tools/pick_lr_stable.py --glob 'out/v2d_ft_lr*/summary.json' \
      2>&1 | tee logs/v2d_pick_lr_ft.txt | tail -1) || die "no stable PPI->FT lr"
cat logs/v2d_pick_lr_ft.txt; echo "PPI->FT lr = $LRF"
LRP=$("$PY" tools/pick_lr_stable.py --glob 'out/v2d_pep_lr*/summary.json' \
      2>&1 | tee logs/v2d_pick_lr_pep.txt | tail -1) || die "no stable peptide-only lr"
cat logs/v2d_pick_lr_pep.txt; echo "peptide-only lr = $LRP"

step "[7/7] FINAL SCORING -- three rows, one metric, no shopping"
# Globs are anchored to _s<digit> so that no screen or grid cell outside the
# chosen lr can be swept into an ensemble. An unanchored glob did exactly that
# on 2026-08-30, averaging five lr-screen heads into the control arm.
score() {  # score <name> <dir-prefix>
  local HEADS
  HEADS=$(ls -d out/$2_s[0-9]*/ 2>/dev/null | sed 's|$|head_best.pt|;s|^|--head |' | tr '\n' ' ')
  [ -n "$HEADS" ] || { echo "  no heads for $1"; return 1; }
  echo "  $1 <- $(echo "$HEADS" | grep -o 'out/[^/]*' | tr '\n' ' ')"
  "$PY" score_v2.py --name "$1" --arm scratch --splits val,test $HEADS 2>&1 \
      | grep -vE "^Using the latest|legacy|fresh head|warm start"
}
score v2d_ppi_ft       "v2d_ft_lr${LRF}"
score v2d_peptide_only "v2d_pep_lr${LRP}"

step "[8/8] SENSITIVITY -- every stable lr scored, not just the chosen one"
# The learning rate is selected on train_dev (301 rows of OUR TRAIN) and never on
# val or test, so the headline figures cannot be inflated by the search. What the
# search CAN do is fit the noise of a 301-row dev set. This block is the check on
# that: every lr that passed the stability filter is scored on val and test, and
# the spread across them is reported.
#
# This is a DECLARED sensitivity analysis, not a selection -- the reported arm is
# fixed above, by the pre-registered rule, before this runs. Nothing here changes
# which lr is quoted. If the ordering of the two arms holds across all stable
# lrs, then the hyperparameter choice is irrelevant to the conclusion, which is
# the only claim being defended.
for ARM in ft pep; do
  for D in $(ls -d out/v2d_${ARM}_lr*_s7/ 2>/dev/null); do
    LR=$(basename "$D" | sed "s/v2d_${ARM}_lr//;s/_s7//")
    NST=$("$PY" - "$ARM" "$LR" <<'PYX'
import json, sys
from pathlib import Path
arm, lr = sys.argv[1], sys.argv[2]
runs = [json.loads(f.read_text())
        for f in Path("out").glob(f"v2d_{arm}_lr{lr}_s*/summary.json")]
print(sum(1 for d in runs if not d["usable"]) or 0)
PYX
)
    [ "$NST" = "0" ] || { echo "  lr $LR ($ARM): UNSTABLE, not scored"; continue; }
    score "v2d_sens_${ARM}_lr${LR}" "v2d_${ARM}_lr${LR}" > "logs/v2d_sens_${ARM}_${LR}.log" 2>&1
    "$PY" - "$ARM" "$LR" <<'PYX'
import json, sys
from pathlib import Path
arm, lr = sys.argv[1], sys.argv[2]
f = Path(f"results/scores_v2d_sens_{arm}_lr{lr}.json")
if not f.exists(): sys.exit(0)
d = json.loads(f.read_text())
row = " ".join(f"{s} r {d[s]['ensemble']['pearson']:+.4f}" for s in ("val", "test") if s in d)
print(f"  {arm:4s} lr {lr:<8s} {row}")
PYX
  done
done

echo
md5sum -c data/OUR_SPLITS.md5 || die "our splits changed DURING the run"
echo "V2D GRID DONE $(date +%H:%M:%S)"
