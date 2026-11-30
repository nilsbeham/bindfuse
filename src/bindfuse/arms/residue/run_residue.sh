#!/bin/bash
# run_residue.sh -- residue-encoded affinity fine-tune, one initialisation arm.
#
#   input  = Pose-B trunk pair representation (z), residue-tokenised
#   coords = Pose-B predicted coordinates (the same run that produced z)
#   label  = 6 - pAff   (log10 affinity in uM, lower = stronger)
#
# Usage:  ./run_residue.sh <arm>      arm = keep | targeted | shrink | full
#
# There is deliberately no default arm. Running one arm alone answers nothing:
# the residue input has NO zero-shot floor (measured Pearson -0.05, vs +0.63 for
# the SMILES encoding on the same complexes), so "did it improve?" is not
# answerable from a single number. The arms are only interpretable against each
# other.
set -u
R="$(cd "$(dirname "$0")" && pwd)"

ARM="${1:-}"
case "$ARM" in
  keep|targeted|shrink|full) ;;
  *) echo "usage: $0 {keep|targeted|shrink|full}" >&2; exit 2 ;;
esac
shift || true

EPOCHS="${EPOCHS:-50}"

# CHECKPOINT RETENTION -- keep EVERY epoch (2026-08-24).
#
# This was save_top_k=3 monitored on within_r, and it threw away the best model
# the project has produced. Overall r peaked at +0.4330 on epoch 11 while
# within_r was falling, so epoch 11 never entered the top 3; the three slots
# stayed pinned to epochs 3/4/5 and last.ckpt was overwritten hourly. Those
# weights no longer exist anywhere on disk.
#
# The lesson is not "pick a better monitor" -- any monitor is a bet placed
# before you have seen the curve. With -1 no bet is placed: every epoch is on
# disk and the best one is chosen afterwards, from the metrics, with the whole
# curve visible. Downstream work (inference, the MLP stacker, warm-starting a
# follow-up arm) needs the actual weights, not a number in a log.
#
# Cost is disk, which we have: 4.3 GB x 50 epochs = 215 GB, plus ~20 GB for
# last.ckpt, the wandb stream and the per-epoch prediction CSVs.
SAVE_TOP_K="${SAVE_TOP_K:--1}"

# Derive the disk requirement from what this run will actually write, so the
# start-time guard cannot drift out of date when EPOCHS or SAVE_TOP_K change.
# Checked once at launch -- see gpu_guard.sh.
if [ "$SAVE_TOP_K" -lt 0 ] 2>/dev/null; then
  _ckpts="$EPOCHS"
else
  _ckpts="$SAVE_TOP_K"
fi
export MIN_FREE_DISK_GIB="${MIN_FREE_DISK_GIB:-$(( _ckpts * 43 / 10 + 25 ))}"

# Which metric ModelCheckpoint reports as `best_model_path`. With SAVE_TOP_K=-1
# this no longer decides what survives -- everything survives -- so it is a
# label, not a gate. Pointed at overall Pearson because that is the project's
# primary metric. See the note below on why within_r was the old default.
SELECT_ON="${SELECT_ON:-val/affinity_pearson}"

# Refuse to start on a busy card or a nearly-full disk -- see gpu_guard.sh.
. "$R/gpu_guard.sh"
_gpu_guard "$@"

# Hydra's override grammar reads the FIRST '=' as the key/value separator and
# then rejects any further '=' in the value:
#
#   resume=/path/epoch=1-step=30.ckpt
#   -> OverrideParseException: mismatched input '=' expecting <EOF>
#
# Every numbered checkpoint has two of them in its name. last.ckpt has none,
# which is why supervise_residue.sh -- which only ever resumes from last.ckpt --
# never tripped over this. Now that every epoch is kept and meant to be reloaded
# for inference, resuming from a numbered checkpoint is the normal case, so
# quote the value here rather than making every caller remember.
_ARGS=()
for _a in "$@"; do
  case "$_a" in
    resume=*|+resume=*|pretrained=*)
      _k="${_a%%=*}"; _v="${_a#*=}"
      case "$_v" in "'"*) ;; *) _v="'${_v}'" ;; esac
      _ARGS+=("${_k}=${_v}") ;;
    *) _ARGS+=("$_a") ;;
  esac
done
set -- ${_ARGS[@]+"${_ARGS[@]}"}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export BOLTZ_PRINT_EVERY="${BOLTZ_PRINT_EVERY:-100}"

# Weights & Biases. Default ONLINE so the run is watchable while it happens. An
# offline run loses nothing -- `wandb sync <dir>` uploads it afterwards -- so the
# only cost of falling back is that you cannot watch it live. If the key is
# missing or rejected, fall back rather than dying three hours into a run.
export WANDB_MODE="${WANDB_MODE:-online}"

# The key lives in ~/.config/wandb/api_key (mode 600), NOT in this script and not
# in ~/.netrc. Why not netrc: `wandb login` in the pinned client (0.18.7) refuses
# any key that is not exactly 40 characters --
#
#     ValueError: API key must be 40 characters long, yours was 86
#
# and the current wandb_v1_* key format is 86. The client itself handles the new
# format fine over the wire (verified: HTTP 200 from api.wandb.ai/graphql); only
# its netrc WRITER has the stale length check. Passing WANDB_API_KEY skips the
# writer entirely. Do not "fix" this by downgrading to an old 40-char key.
if [ -z "${WANDB_API_KEY:-}" ] && [ -r "$HOME/.config/wandb/api_key" ]; then
  WANDB_API_KEY="$(cat "$HOME/.config/wandb/api_key")"
  export WANDB_API_KEY
fi

if [ "$WANDB_MODE" = "online" ]; then
  if "$R/env/bin/python" -c 'import wandb; wandb.Api().viewer' >/dev/null 2>&1; then
    echo "wandb: authenticated, logging online to '${WANDB_PROJECT:-boltz2-affinity-residue}'"
  else
    echo "wandb: credentials missing or rejected -> falling back to WANDB_MODE=offline"
    echo "       put a valid key in ~/.config/wandb/api_key (chmod 600); the run is"
    echo "       still fully recoverable afterwards with 'wandb sync <run dir>'"
    export WANDB_MODE=offline
  fi
fi

# Zero-shot floor of the STOCK checkpoint on the CURRENT val set. The console
# prints every validation as "baseline -> now" against these, so a number reads
# as progress rather than as an abstract level.
#
# CURRENT -- v2 val (997 rows), measured 2026-08-24 on the STOCK checkpoint with
# the `keep` arm (weights untouched, 0 missing / 0 unexpected keys):
#     logs/zeroshot_v2_20260824_150749.log
#     MAE 1.3430   overall r 0.0808   within_r 0.0828   between_r 0.0849
#     pairs ordered 53.6% (2621 comparisons)   spread 40% of the labels'
# These are vanilla WEIGHTS through the RESIDUE-ENCODED path, which is the floor
# this arm has to beat. They are NOT comparable to trex's vanilla numbers, which
# come from the SMILES/Pose-A control arm.
#
# Re-measure after ANY change to the val set (validation-only, ~12 min, writes
# nothing):   ./run_residue.sh keep +validation_only=true disable_checkpoint=true
#
# VOID -- do not quote any of these, each belongs to a superseded row set:
#   pre-P5,  old val  (1086): MAE 1.4065  r 0.1115  within_r +0.0694
#       -- binder-binder block of z amplified 3x by the cross_pair_mask bug.
#   post-P5, old val  (1086): MAE 1.2840  r 0.0842  within_r -0.0056
#   post-P5, v1 val   (1132): MAE 1.3254  r 0.0590  within_r +0.0325
#       -- correct for v1; v1 is archived, see archive/split_v1_2026-08-22/.
export BOLTZ_BASELINE_MAE="${BOLTZ_BASELINE_MAE:-1.3430}"
export BOLTZ_BASELINE_R="${BOLTZ_BASELINE_R:-0.0808}"
export BOLTZ_BASELINE_WITHIN_R="${BOLTZ_BASELINE_WITHIN_R:-0.0828}"

# Residue encoding is only MODESTLY lighter than the SMILES arm, not dramatically
# so -- measured on 400 rows each:
#
#            median   p90   max   >512 tokens
#   residue     381   415   643      0.5%
#   SMILES      442   502   753      7.0%
#
# a 1.16x median reduction, because the token count is dominated by the RECEPTOR
# (~372 residues), not the peptide. Dropping the peptide from ~70 atom-tokens to
# ~8 residue-tokens saves ~14% of the total, not a factor of several. The real
# win is at the tail: 7.0% -> 0.5% of rows above 512 tokens.
#
# And with pad_to_max_tokens=true, per-step memory is set by max_tokens, NOT by
# the actual token count -- so the reduction buys nothing at all unless
# max_tokens comes down with it. max_tokens=256 matches the vanilla arm (keeping
# the two comparable) and is above the post-crop size, since AffinityCropper
# caps the receptor at 200 tokens and P2 exempts the binder on top of that.
#
# Batch 4 also matches vanilla. Do NOT raise it "because residue is lighter"
# without re-measuring: at equal max_tokens the padded cost is equal.
BATCH="${BATCH:-4}"
LR="${LR:-3e-5}"      # vanilla sweep: 1e-4 and 3e-4 both collapsed the spread
# EARLY STOPPING IS OFF AND STAYS OFF (2026-08-24). 0 disables the callback.
#
# It was patience 6 on val/affinity_pearson, which would have ended this arm
# around epoch 17 of 50. Overall r does not climb monotonically here: on the
# previous split it peaked +0.4330 at epoch 11, declined for SIX consecutive
# epochs (0.424/0.409/0.402/0.398/0.396/0.392) -- enough to trip patience 6 --
# bottomed at +0.3440 by epoch 26, then RECOVERED to +0.3670 by epoch 30. An
# early stop hides that entire tail. With SAVE_TOP_K=-1 nothing is discarded
# anyway, so there is no storage argument for stopping early either: run the
# full schedule and pick the epoch afterwards from the complete curve.
#
# Set PATIENCE=<n> explicitly if you ever want it back. Do not change this
# default.
PATIENCE="${PATIENCE:-0}"


PROJECT="${WANDB_PROJECT:-boltz2-affinity-residue}"
RUN_NAME="${WANDB_NAME:-residue-01_poseB-z+poseB-coords_init-${ARM}_lr${LR}_bs${BATCH}}"
export WANDB_TAGS="${WANDB_TAGS:-pose-b-embeddings,pose-b-coordinates,residue-encoded,affinity-head-only,frozen-trunk,init-${ARM}}"

exec "$R/harness/train.sh" save_top_k="$SAVE_TOP_K" paths=residue \
  data.max_tokens=256 data.max_atoms=2048 data.batch_size="$BATCH" \
  trainer.accumulate_grad_batches=1 \
  trainer.max_epochs="$EPOCHS" \
  model.training_args.max_lr="$LR" \
  model.training_args.weight_decay=0.001 \
  `# Selection metric -- neither of the two obvious choices is right:` \
  `#` \
  `#   val/affinity_pairs_ordered  zero-shot is 54.6% and EVERY fine-tuned sweep` \
  `#     arm came in below it (51.5/47.3/53.2/53.6/50.9/51.8) over just 2958` \
  `#     comparisons (~0.9% SE around a coin flip). Mostly noise.` \
  `#   val/affinity_pearson        dominated by BETWEEN-assay variance, i.e. it` \
  `#     largely measures whether the model can tell assays apart, which is not` \
  `#     the task. Measured on the vanilla arm: overall r held at 0.247 across` \
  `#     epochs 4-5 while the within-assay part fell 0.202 -> 0.062. Selecting on` \
  `#     it picks a model that ranks WORSE.` \
  `#` \
  `# val/affinity_within_r is the assay-centred correlation: predictions and` \
  `# targets mean-centred within each assay before correlating. That is the` \
  `# quantity the pairwise loss actually optimises.` \
  `#` \
  `# SUPERSEDED 2026-08-24: with SAVE_TOP_K=-1 nothing is discarded, so this` \
  `#   argument no longer has to be settled up front. Every epoch is kept and` \
  `#   the metric only labels best_model_path. Default moved to pearson (the` \
  `#   project's primary metric); override with SELECT_ON=... .` \
  +select_on="$SELECT_ON" \
  +early_stop_patience="$PATIENCE" \
  +init_strategy="$ARM" \
  wandb.project="$PROJECT" wandb.name="$RUN_NAME" \
  "$@"
