# gpu_guard.sh -- sourced by the Boltz run scripts before they launch.
#
# Refuse to START a multi-hour run when the card is already busy. The in-model
# OOM guard handles memory that disappears MID-run; it cannot help with memory
# that was never there. Without this check a run launched next to someone else's
# job spends its first hour skipping every batch and then aborts on the streak
# limit -- an hour spent to learn something `nvidia-smi` knew up front.
#
#   MIN_FREE_GIB=0 ./run_residue.sh shrink    disables the check
#
# Also refuses to start without enough DISK for every checkpoint the run intends
# to write. This is a start-time check for a failure that would otherwise land at
# hour 30: `save_top_k=-1` keeps EVERY epoch at ~4.3 GB, so a 50-epoch run needs
# ~235 GB, and a disk that fills at epoch 41 kills the run there and leaves the
# last checkpoint half-written. The caller passes the real requirement:
#
#   MIN_FREE_DISK_GIB=235 ./run_residue.sh shrink
#
# run_residue.sh computes it from EPOCHS and SAVE_TOP_K, so it stays correct when
# either changes. Default 60 covers a small-top-k run.
_gpu_guard() {
  local need="${MIN_FREE_GIB:-14}"
  [ "$need" = "0" ] && { echo "gpu_guard: disabled (MIN_FREE_GIB=0)"; return 0; }
  command -v nvidia-smi >/dev/null 2>&1 || { echo "gpu_guard: no nvidia-smi, skipping"; return 0; }
  local free
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  local free_gib=$(( free / 1024 ))
  echo "gpu_guard: ${free_gib} GiB free, need ${need} GiB"
  if [ "$free_gib" -lt "$need" ]; then
    echo ""
    echo "REFUSING TO START: only ${free_gib} GiB free on the GPU (need ${need})."
    echo "  Another process is holding memory:"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv | sed 's/^/    /'
    echo ""
    echo "  Wait for it, or lower the requirement:  BATCH=2 MIN_FREE_GIB=10 $0 $*"
    echo "  Or skip the check entirely:             MIN_FREE_GIB=0 $0 $*"
    exit 3
  fi
  # Free disk matters as much as free VRAM once checkpoints start landing.
  local disk_gib need_disk="${MIN_FREE_DISK_GIB:-60}"
  disk_gib=$(df -BG --output=avail "$(dirname "$0")" | tail -1 | tr -dc '0-9')
  echo "gpu_guard: ${disk_gib} GiB free on disk, need ${need_disk} GiB"
  if [ "$disk_gib" -lt "$need_disk" ]; then
    echo ""
    echo "REFUSING TO START: only ${disk_gib} GiB of disk free, this run needs ${need_disk} GiB."
    echo "  Checkpoints are ~4.3 GB each and this run keeps every epoch."
    echo "  Free space, or lower EPOCHS / set SAVE_TOP_K to a small number."
    exit 3
  fi
}
