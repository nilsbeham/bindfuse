"""affinity_monitor.py -- console monitoring for the affinity fine-tune.

Answers, without needing a dashboard, the four questions that actually matter
while this runs:

  1. is the head learning and is the trunk still frozen
  2. is the ranking objective alive (it silently dies if a batch holds no two
     rows from one assay)
  3. is validation improving on the vanilla starting point
  4. has the model collapsed to predicting one number for everything -- which
     can still show a decent correlation while being useless

Everything is measured against the zero-shot vanilla baseline, so a number
going "1.873 -> 1.402" reads directly as progress rather than as an abstract
loss value.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities import rank_zero_only

try:                                   # optional: absent in offline-only setups
    import wandb
    from wandb import AlertLevel
except Exception:                      # noqa: BLE001
    wandb, AlertLevel = None, None

BAR = "=" * 72


def _f(m, k, default=None):
    v = m.get(k)
    if v is None:
        return default
    return float(v)


class AffinityMonitor(Callback):
    def __init__(self, every_n_steps: int = 25,
                 manifest_dir: str | None = None,
                 baseline_mae: float | None = None,
                 baseline_r: float | None = None) -> None:
        self.every = int(every_n_steps)
        self.manifest_dir = manifest_dir
        self.base_mae = baseline_mae if baseline_mae is not None else \
            float(os.environ.get("BOLTZ_BASELINE_MAE", "nan"))
        self.base_r = baseline_r if baseline_r is not None else \
            float(os.environ.get("BOLTZ_BASELINE_R", "nan"))
        # zero-shot within-assay ranking r; the objective's starting line
        self.base_within_r = float(os.environ.get("BOLTZ_BASELINE_WITHIN_R", "nan"))
        self._ref = None          # flat copy of every parameter at step 0
        self._gnorm = 0.0
        self._snapshot = None
        self._assay = None
        self._history = []
        self._derived = {}
        self._best = None
        # console extras: wall-clock per epoch, previous validation for trend
        # arrows, and the metric the run is actually SELECTING on (read off the
        # trainer's own callbacks so it can never disagree with them).
        self._t_epoch = None
        self._t_run = None
        self._prev = {}
        self._sel_name = None
        self._sel_best = None
        self._sel_best_ep = None
        # Alerts only fire in online mode -- an offline run has no server to post
        # to, so this stays silent rather than erroring.
        # Opt-in: alerts also need "Scriptable run alerts" switched on in the
        # W&B account, so default off rather than posting into a void.
        self._alerts = (os.environ.get("WANDB_MODE", "offline") == "online"
                        and os.environ.get("BOLTZ_ALERTS", "0") == "1")

    def _alert(self, title, text, level="INFO", wait=0):
        """Push to Slack/email via W&B. Requires WANDB_MODE=online, a logged-in
        account, and 'Scriptable run alerts' enabled in W&B user settings."""
        if not (self._alerts and wandb is not None and wandb.run is not None):
            return
        try:
            wandb.run.alert(title=title, text=text,
                            level=getattr(AlertLevel, level, None),
                            wait_duration=wait)
        except Exception as exc:  # noqa: BLE001
            print(f"    (alert not sent: {exc})", flush=True)

    # ---------- parameter movement ----------
    def _capture(self, pl_module):
        self._ref = {}
        for n, p in pl_module.named_parameters():
            self._ref[n] = p.detach().to(torch.float64).reshape(-1).cpu().clone()

    def _moved(self, pl_module):
        head = frozen = 0.0
        for n, p in pl_module.named_parameters():
            r = self._ref.get(n)
            if r is None:
                continue
            d = (p.detach().to(torch.float64).reshape(-1).cpu() - r).abs().sum().item()
            if p.requires_grad:
                head += d
            else:
                frozen += d
        return head, frozen

    def setup(self, trainer, pl_module, stage=None):
        # sample_id -> assay_id, so within-assay ranking can be scored at val time.
        # Read straight from the manifests rather than introspecting the
        # datamodule, whose internals differ between the train and val wrappers.
        self._assay = {}
        if self.manifest_dir:
            # v2 names first. The v1 files were moved to
            # archive/split_v1_2026-08-22/ on 2026-08-24; if this tuple still
            # listed only them the map would come up empty and within-assay
            # ranking would quietly stop being reported for the whole run.
            for name in ("manifest_v2.json", "manifest_test_v2.json",
                         "manifest.json", "manifest_test.json"):
                fp = Path(self.manifest_dir) / name
                if not fp.exists():
                    continue
                for rec in json.loads(fp.read_text())["records"]:
                    a = (rec.get("affinity") or {}).get("assay_id")
                    if a:
                        self._assay[str(rec["id"])] = str(a)
        if not self._assay:
            print("  (no assay ids found -- within-assay ranking will not be reported)")
        self._setup_done = True

    def on_train_start(self, trainer, pl_module):
        import time
        self._t_run = time.time()
        # Read the selection metric off ModelCheckpoint / EarlyStopping rather
        # than taking it as an argument -- a console that calls one epoch "best"
        # while the checkpointer keeps a different one sends you chasing a file
        # that was never written.
        from pytorch_lightning.callbacks import EarlyStopping
        from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
        for cb in trainer.callbacks:
            if isinstance(cb, (ModelCheckpoint, EarlyStopping)) and getattr(cb, "monitor", None):
                self._sel_name = cb.monitor
                if isinstance(cb, EarlyStopping):
                    break
        self._capture(pl_module)
        n_tr = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in pl_module.parameters())
        print(f"\n{BAR}\n  affinity fine-tune: training {n_tr/1e6:.2f}M of "
              f"{n_all/1e6:.0f}M parameters ({100*n_tr/n_all:.1f}%)")
        if not np.isnan(self.base_mae):
            print(f"  vanilla starting point:  error {self.base_mae:.3f}   "
                  f"correlation {self.base_r:+.3f}"
                  + (f"   within-assay ranking r {self.base_within_r:+.3f}"
                     if not np.isnan(self.base_within_r) else ""))
        print(f"{BAR}\n", flush=True)
        self._alert("Fine-tune started",
                    f"{n_tr/1e6:.2f}M of {n_all/1e6:.0f}M parameters training.\n"
                    f"vanilla baseline: error {self.base_mae:.3f}, "
                    f"correlation {self.base_r:.3f}, ranking 54.6%", "INFO")

    def on_train_end(self, trainer, pl_module):
        if self._history:
            b = min(self._history, key=lambda x: x[1])
            self._alert("Fine-tune finished",
                        f"{len(self._history)} epochs.\n"
                        f"best error {b[1]:.3f} at epoch {b[0]} "
                        f"(vanilla {self.base_mae:.3f})", "INFO")

    @rank_zero_only
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        sq = 0.0
        for _, p in pl_module.named_parameters():
            if p.requires_grad and p.grad is not None:
                sq += p.grad.detach().norm(2).item() ** 2
        self._gnorm = sq ** 0.5

    # ---------- timers ----------
    @rank_zero_only
    def on_train_epoch_start(self, trainer, pl_module):
        import time
        self._t_epoch = time.time()

    # ---------- per-step line ----------
    @rank_zero_only
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if not self.every or step % self.every or step == getattr(self, "_last", -1):
            return
        self._last = step
        m = trainer.callback_metrics

        # how many within-assay comparisons this batch actually contained --
        # the ranking loss forms pairs only inside an assay, so a batch whose
        # rows all come from different assays contributes nothing to it
        pairs = None
        aid = batch.get("assay_id") if isinstance(batch, dict) else None
        if aid is not None:
            try:
                ids = [str(x) for x in (aid.tolist() if torch.is_tensor(aid) else aid)]
                c: dict = {}
                for x in ids:
                    c[x] = c.get(x, 0) + 1
                pairs = sum(v * (v - 1) // 2 for v in c.values())
            except Exception:
                pairs = None

        absl = sum(x for x in (_f(m, "train/model1/affinity_absolute_loss"),
                               _f(m, "train/model2/affinity_absolute_loss")) if x is not None)
        rank = sum(x for x in (_f(m, "train/model1/affinity_pairwise_loss"),
                               _f(m, "train/model2/affinity_pairwise_loss")) if x is not None)
        loss = _f(m, "train/loss", float("nan"))
        lr = _f(m, "lr", 0.0)
        total = trainer.num_training_batches
        pct = 100.0 * (batch_idx + 1) / total if total and total != float("inf") else 0.0
        head, frozen = self._moved(pl_module)

        import time
        eta = ""
        if self._t_epoch and total and total != float("inf") and batch_idx >= 0:
            el = time.time() - self._t_epoch
            rate = el / max(batch_idx + 1, 1)
            rem = rate * max(total - batch_idx - 1, 0)
            eta = f" | {el/60:4.1f}m elapsed, ~{rem/60:4.1f}m left in epoch"
        max_ep = trainer.max_epochs or "?"
        print(f"epoch {trainer.current_epoch+1}/{max_ep} | step {step:5d} | "
              f"{batch_idx+1:5d}/{total} ({pct:4.1f}%) | lr {lr:.2e}{eta}")
        print(f"    loss {loss:8.3f}  =  value {absl:6.3f}  +  ranking {rank:6.3f}"
              + (f"   [{pairs} comparisons in batch]" if pairs is not None else ""))
        print(f"    head moved {head:9.3f}   trunk moved {frozen:.3e}"
              f"{'  <-- SHOULD BE 0' if frozen > 0 else ' (frozen, correct)'}"
              f"   grad {self._gnorm:.1f}")
        if pairs == 0:
            print("    !! no two rows in this batch shared an assay -- ranking loss "
                  "contributed nothing this step")
        if rank == 0 and absl == 0:
            print("    !! both loss terms are exactly 0 -- affinity labels are not reaching the loss")
        print(flush=True)

    # ---------- validation ----------
    def on_validation_epoch_end(self, trainer, pl_module):
        # The module clears validation_predictions in ITS hook, which runs after
        # this one, so snapshot here. Derived metrics are also COMPUTED and
        # LOGGED here rather than in on_validation_end, because ModelCheckpoint
        # and EarlyStopping read callback_metrics at on_validation_end -- a
        # metric logged there is one epoch too late to select on.
        preds = getattr(pl_module, "validation_predictions", None)
        self._snapshot = list(preds) if preds else None
        self._derived = {}
        if not self._snapshot:
            return
        p = np.array([d["affinity_pred"] for d in self._snapshot])
        t = np.array([d["affinity_target"] for d in self._snapshot])
        sp, st = float(p.std()), float(t.std())
        self._derived["spread"] = (sp, st)
        pl_module.log("val/affinity_spread_ratio", sp / st if st else 0.0, sync_dist=True)
        if self._assay:
            by: dict = {}
            for d in self._snapshot:
                a = self._assay.get(str(d["sample_id"]))
                if a:
                    by.setdefault(a, []).append((d["affinity_pred"], d["affinity_target"]))
            ok = tot = 0
            for v in by.values():
                for i in range(len(v)):
                    for j in range(i + 1, len(v)):
                        if v[i][1] == v[j][1]:
                            continue
                        tot += 1
                        ok += (v[i][0] - v[j][0]) * (v[i][1] - v[j][1]) > 0
            if tot:
                self._derived["pairs"] = (ok / tot, tot)
                # the metric this project actually cares about: ranking analogues
                # against one target. Selectable for checkpointing / early stop.
                pl_module.log("val/affinity_pairs_ordered", ok / tot, sync_dist=True)

            # ---- within- vs between-assay correlation ----
            # The plain Pearson r over all rows is dominated by BETWEEN-assay
            # variance: it mostly measures whether the model can tell assays
            # apart, which is not the task. Splitting it is not cosmetic -- in
            # this project overall r held at 0.247 across epochs 4-5 while the
            # within-assay part fell 0.202 -> 0.062. Selecting a checkpoint on
            # the overall number picks a model that ranks worse.
            pw, tw, am, at = [], [], [], []
            for v in by.values():
                if len(v) < 2:
                    # singletons carry no ranking information, but they do
                    # carry the assay's level -- keep them for between-assay
                    am.append(v[0][0]); at.append(v[0][1])
                    continue
                mp = sum(x[0] for x in v) / len(v)
                mt = sum(x[1] for x in v) / len(v)
                am.append(mp); at.append(mt)
                for x in v:
                    pw.append(x[0] - mp); tw.append(x[1] - mt)
            if len(pw) > 2:
                a_, b_ = np.array(pw), np.array(tw)
                wr = float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 1e-9 and b_.std() > 1e-9 else 0.0
                if not np.isfinite(wr):
                    wr = 0.0
                self._derived["within_r"] = (wr, len(pw))
                pl_module.log("val/affinity_within_r", wr, sync_dist=True)
                self._derived["within_spread"] = (float(a_.std()), float(b_.std()))
            if len(am) > 2:
                a_, b_ = np.array(am), np.array(at)
                br = float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 1e-9 and b_.std() > 1e-9 else 0.0
                if not np.isfinite(br):
                    br = 0.0
                self._derived["between_r"] = (br, len(am))
                pl_module.log("val/affinity_between_r", br, sync_dist=True)

    @rank_zero_only
    def on_validation_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        mae = _f(m, "val/affinity_mae")
        r = _f(m, "val/affinity_pearson")
        if mae is None:
            return
        n = len(self._snapshot) if self._snapshot else 0
        ep = trainer.current_epoch + 1

        import time
        took = (time.time() - self._t_epoch) / 60 if self._t_epoch else float("nan")
        total_h = (time.time() - self._t_run) / 3600 if self._t_run else float("nan")
        lr_now = _f(m, "lr", float("nan"))
        max_ep = trainer.max_epochs or "?"
        print(f"\n{BAR}")
        lr_s = f"{lr_now:.2e}" if np.isfinite(lr_now) else "n/a"
        print(f"  VALIDATION   epoch {ep}/{max_ep}   step {trainer.global_step}   lr {lr_s}")
        timing = (f"{took:.1f} min this epoch   |   {total_h:.2f} h into the run"
                  if np.isfinite(took) else "validation-only pass")
        print(f"  {n} rows scored   |   {timing}")
        print(f"{BAR}")

        def trend(key, now, better_is_low):
            prev = self._prev.get(key)
            self._prev[key] = now
            if prev is None or not np.isfinite(prev) or not np.isfinite(now):
                return "        "
            d = now - prev
            if abs(d) < 1e-9:
                return "   flat "
            good = (d < 0) if better_is_low else (d > 0)
            return f" {'^' if d > 0 else 'v'}{abs(d):5.3f}" + ("+" if good else "-")

        def line(label, now, base, better_is_low):
            if base is None or np.isnan(base):
                print(f"    {label:<22s} {now:8.3f}{trend(label, now, better_is_low)}")
                return
            d = base - now if better_is_low else now - base
            arrow = "better" if d > 0 else "worse "
            print(f"    {label:<22s} {base:7.3f} -> {now:7.3f}   {arrow} by {abs(d):.3f}"
                  f"{trend(label, now, better_is_low)}")

        line("typical error", mae, self.base_mae, True)
        if r is not None:
            line("correlation (overall)", r, self.base_r, False)

        # The overall number above mixes two different abilities. Print them
        # apart, and mark the one that is the actual objective.
        if self._derived.get("between_r"):
            br, nb = self._derived["between_r"]
            print(f"    {'  .. telling assays apart':<22s} {br:7.3f}"
                  f"          ({nb} assays -- NOT the objective)")
        if self._derived.get("within_r"):
            wr, nw = self._derived["within_r"]
            base = self.base_within_r
            if base is not None and not np.isnan(base):
                d = wr - base
                print(f"    {'  .. RANKING within assay':<22s} {base:7.3f} -> {wr:7.3f}   "
                      f"{'better' if d > 0 else 'worse '} by {abs(d):.3f}"
                      f"{trend('within', wr, False)}   <-- THE OBJECTIVE")
            else:
                print(f"    {'  .. RANKING within assay':<22s} {wr:7.3f}"
                      f"{trend('within', wr, False)}"
                      f"   ({nw} rows in multi-row assays)   <-- THE OBJECTIVE")
            if self._derived.get("within_spread"):
                ws, wt = self._derived["within_spread"]
                print(f"    {'  .. ranking spread':<22s} {ws:7.3f}  vs {wt:7.3f} in the labels"
                      f"   ({100*ws/wt if wt else 0:3.0f}% of real)")

        if self._derived.get("spread"):
            sp, st = self._derived["spread"]
            flag = "  <-- COLLAPSING" if st > 0 and sp < 0.25 * st else ""
            print(f"    {'prediction spread':<22s} {sp:7.3f}  vs {st:7.3f} in the labels"
                  f"   ({100*sp/st:3.0f}% of real){flag}")
        if self._derived.get("pairs"):
            acc, tot = self._derived["pairs"]
            print(f"    {'pairs ordered right':<22s} {100*acc:6.1f}%"
                  f"{trend('pairs', 100*acc, False)}"
                  f"  ({tot} same-assay comparisons, 50% = coin flip)")

        within = self._derived.get("within_r", (float("nan"), 0))[0]
        pairs = self._derived.get("pairs", (float("nan"), 0))[0]
        spread = (self._derived["spread"][0] / self._derived["spread"][1]
                  if self._derived.get("spread") and self._derived["spread"][1] else float("nan"))
        body = (f"epoch {ep}\n"
                f"error {mae:.3f} (vanilla {self.base_mae:.3f})\n"
                f"correlation {r:.3f} (vanilla {self.base_r:.3f})\n"
                f"within-assay ranking r {within:.3f}\n"
                f"pairs ordered right {100*pairs:.1f}% (vanilla 54.6%)\n"
                f"prediction spread {100*spread:.0f}% of the labels")
        if self._best is None or (not np.isnan(within) and within > self._best):
            self._best = within
            self._alert(f"New best epoch {ep}", body, "INFO")
        if not np.isnan(spread) and spread < 0.25:
            self._alert(f"Model collapsing (epoch {ep})",
                        "Predictions are shrinking toward a constant.\n" + body, "WARN")

        self._history.append((ep, mae, r if r is not None else float("nan")))

        # What the run is SELECTING on -- and how close it is to giving up.
        # "best epoch" used to be reported by MAE, which is NOT what the
        # checkpointer keeps, so the console could name an epoch that was never
        # saved. Report the real selection metric.
        print("    " + "-" * 62)
        if self._sel_name:
            sel = _f(m, self._sel_name)
            if sel is not None and np.isfinite(sel):
                # Ask ModelCheckpoint what its best score actually is rather than
                # tracking it here. Tracking it locally is wrong across a RESUME:
                # this callback is a fresh object in the new process and starts
                # with no history, while ModelCheckpoint restores best_model_score
                # from the checkpoint. The two then disagree, and the console
                # announces "NEW BEST -- checkpoint saved" for an epoch that
                # ModelCheckpoint correctly refused to save. Observed on the
                # epoch-10 resume: console claimed a save at within_r +0.0423
                # while the real best was +0.1282 from epoch 3 and no file was
                # written.
                mc = trainer.checkpoint_callback
                real_best = None
                if mc is not None and getattr(mc, "best_model_score", None) is not None:
                    real_best = float(mc.best_model_score)
                if real_best is None:
                    if self._sel_best is None or sel > self._sel_best:
                        self._sel_best, self._sel_best_ep = sel, ep
                    real_best = self._sel_best
                saved = mc is not None and sel >= real_best - 1e-12
                if saved:
                    self._sel_best_ep = ep
                    tag = "NEW BEST -- checkpoint saved"
                elif mc is None:
                    tag = "checkpointing off"
                else:
                    where = f" @ epoch {self._sel_best_ep}" if self._sel_best_ep else ""
                    tag = f"best {real_best:+.4f}{where}"
                self._sel_best = real_best
                print(f"    {'SELECTING ON':<22s} {self._sel_name}")
                print(f"    {'  this epoch':<22s} {sel:+7.4f}   {tag}")
        from pytorch_lightning.callbacks import EarlyStopping
        for cb in trainer.callbacks:
            if isinstance(cb, EarlyStopping):
                # EarlyStopping updates wait_count in ITS on_validation_end, which
                # has not run yet at this point, so reading cb.wait_count here
                # always shows the previous value. Count from our own best epoch.
                since = len(self._history) - (self._sel_best_ep or len(self._history))
                left = max(cb.patience - since, 0)
                bar = "#" * (cb.patience - left) + "." * left
                print(f"    {'  patience':<22s} {left} of {cb.patience} checks left "
                      f"before early stop  [{bar}]")
                break
        print(f"    {'lowest error so far':<22s} epoch {min(self._history, key=lambda x: x[1])[0]}"
              f"  ({min(self._history, key=lambda x: x[1])[1]:.3f})")
        print(f"{BAR}\n", flush=True)
