"""Terminal status + live health checks. Reads already-logged metrics from
trainer.callback_metrics and inspects parameters directly; logs nothing new to W&B.

Health checks:
  - grad_norm over TRAINABLE params only (affinity head). Flags zero/NaN/Inf.
  - trainable_delta / frozen_delta vs a start-of-training snapshot. frozen_delta
    must always be exactly 0 (trunk frozen); flagged loudly if not.
"""
import pytorch_lightning as pl
import torch
from pytorch_lightning.utilities import rank_zero_only


def _fmt(metrics, key):
    v = metrics.get(key)
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.4f}"
    except Exception:
        return str(v)


def _representative(named, want_trainable, k=4):
    """Up to k (name, param) pairs, evenly sampled across the matching set."""
    matches = [(n, p) for n, p in named if p.requires_grad == want_trainable]
    if len(matches) <= k:
        return matches
    step = len(matches) / k
    return [matches[int(i * step)] for i in range(k)]


class TrainingProgressPrinter(pl.Callback):
    def __init__(self, every_n_steps: int = 50):
        self.every_n_steps = every_n_steps
        self._train_snap = None
        self._frozen_snap = None

    @rank_zero_only
    def on_train_start(self, trainer, pl_module):
        named = list(pl_module.named_parameters())
        n_tr = sum(p.numel() for _, p in named if p.requires_grad)
        n_fr = sum(p.numel() for _, p in named if not p.requires_grad)
        print(f"\n[freeze-check @ train start] trainable={n_tr/1e6:.2f}M frozen={n_fr/1e6:.2f}M "
              f"({100*n_tr/max(n_tr+n_fr,1):.2f}% trainable)", flush=True)
        snap = lambda sel: [(n, p.detach().to(torch.float64).reshape(-1).cpu().clone()) for n, p in sel]
        self._train_snap = snap(_representative(named, True))
        self._frozen_snap = snap(_representative(named, False))
        print(f"[freeze-check] fingerprint tensors: {len(self._train_snap)} trainable, "
              f"{len(self._frozen_snap)} frozen", flush=True)

    def _delta(self, pl_module, snap):
        if not snap:
            return 0.0
        cur = dict(pl_module.named_parameters())
        total = 0.0
        for name, flat0 in snap:
            p = cur.get(name)
            if p is not None:
                total += (p.detach().to(torch.float64).reshape(-1).cpu() - flat0).abs().sum().item()
        return total

    @rank_zero_only
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        step = trainer.global_step
        if not (self.every_n_steps and step % self.every_n_steps == 0):
            return
        # grad norm over TRAINABLE params only (pre-clip)
        sq, n_grad = 0.0, 0
        for _, p in pl_module.named_parameters():
            if p.requires_grad and p.grad is not None:
                sq += p.grad.detach().norm(2).item() ** 2
                n_grad += 1
        gnorm = sq ** 0.5
        m = trainer.callback_metrics
        e = trainer.current_epoch + 1
        # lr in %.4f prints "0.0000" for the whole warmup (max_lr is 1e-4), which
        # reads as "the scheduler is dead". Use scientific notation.
        lr = m.get("lr")
        lr_s = f"{float(lr):.3e}" if lr is not None else "n/a"
        # Break out the two affinity terms. The pairwise term reads 0.0000 unless
        # the batch holds >= 2 rows sharing an assay_id -- which needs
        # batch_size > 1 AND an assay-grouping sampler. Printing it makes a
        # silently-dead ranking objective visible instead of hiding it inside
        # train/loss.
        # boltz2.py runs TWO affinity modules and the reported loss is
        # affinity_loss1 + affinity_loss2. Printing only model1 made the total
        # look like it did not add up, and would have hidden a dead model2
        # entirely. Show both.
        parts = []
        for k in ("model1", "model2"):
            a, b = (_fmt(m, f"train/{k}/affinity_absolute_loss"),
                    _fmt(m, f"train/{k}/affinity_pairwise_loss"))
            if a != "n/a" or b != "n/a":
                parts.append(f"{k}[abs={a} pairwise={b}]")
        absl = _fmt(m, "train/model1/affinity_absolute_loss")
        pair = _fmt(m, "train/model1/affinity_pairwise_loss")
        print(f"[epoch {e} | step {step}] loss={_fmt(m,'train/loss')} "
              f"{' '.join(parts) if parts else f'abs={absl} pairwise={pair}'} "
              f"lr={lr_s} grad_norm={gnorm:.4e}", flush=True)
        if pair not in ("n/a",) and float(pair) == 0.0:
            print("  !!! HEALTH: pairwise loss is exactly 0 -- no batch contained two "
                  "rows from the same assay (batch_size>1 + AssayGroupSampler needed)",
                  flush=True)
        if n_grad == 0:
            print(f"  !!! HEALTH: NO trainable params have gradients @ step {step}: grads not flowing", flush=True)
        elif gnorm == 0.0:
            print(f"  !!! HEALTH: grad_norm is EXACTLY ZERO @ step {step}: grads not flowing", flush=True)
        elif gnorm != gnorm or gnorm in (float('inf'), float('-inf')):
            print(f"  !!! HEALTH: grad_norm is NaN/Inf @ step {step}: unstable gradients", flush=True)

        t_delta = self._delta(pl_module, self._train_snap)
        f_delta = self._delta(pl_module, self._frozen_snap)
        print(f"[epoch {e} | step {step}] trainable_delta={t_delta:.4e} frozen_delta={f_delta:.4e}", flush=True)
        if f_delta != 0.0:
            print(f"  !!! HEALTH: FROZEN weights CHANGED (frozen_delta={f_delta:.4e}) @ step {step} "
                  f"(trunk freeze is BROKEN)", flush=True)
        if step > 0 and t_delta == 0.0:
            print(f"  !!! HEALTH: trainable_delta is ZERO @ step {step}: affinity head NOT updating", flush=True)

    @rank_zero_only
    def on_train_epoch_start(self, trainer, pl_module):
        print(f"\n===== Epoch {trainer.current_epoch+1}/{trainer.max_epochs} START =====", flush=True)

    @rank_zero_only
    def on_train_epoch_end(self, trainer, pl_module):
        print(f"===== Epoch {trainer.current_epoch+1} END =====", flush=True)

    @rank_zero_only
    def on_validation_end(self, trainer, pl_module):
        # NOT on_validation_epoch_end: Lightning runs CALLBACK hooks before the
        # LightningModule hook of the same name, and Boltz2.on_validation_epoch_end
        # is where val/affinity_* are logged -- so at that point callback_metrics
        # does not have them yet and every field printed "n/a".  on_validation_end
        # fires after the module hook.
        m = trainer.callback_metrics
        print(f"[epoch {trainer.current_epoch+1} | VALIDATION] "
              f"pearson={_fmt(m,'val/affinity_pearson')} r2={_fmt(m,'val/affinity_r2')} "
              f"mae={_fmt(m,'val/affinity_epoch_mae')} rmse={_fmt(m,'val/affinity_epoch_rmse')}", flush=True)

    @rank_zero_only
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        print(f"[checkpoint] saved @ epoch {trainer.current_epoch+1} step {trainer.global_step} "
              f"(monitor val/affinity_pearson={_fmt(trainer.callback_metrics,'val/affinity_pearson')})", flush=True)
