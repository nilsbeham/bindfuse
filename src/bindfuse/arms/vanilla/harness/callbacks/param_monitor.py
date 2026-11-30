"""
Logs per-layer gradient norms and weight norms for affinity head parameters.
Also logs max trunk weight norm per epoch to verify trunk stays frozen.
"""
import pytorch_lightning as pl


class AffinityParamMonitor(pl.Callback):

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        logs = {}
        for name, param in pl_module.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            grad_norm = param.grad.detach().norm(2).item()
            weight_norm = param.detach().norm(2).item()
            short = name.replace("affinity_module.", "aff.")
            logs[f"grad_norm/{short}"] = grad_norm
            logs[f"weight_norm/{short}"] = weight_norm
        # trainer.logger is None whenever no logger is configured (e.g. debug
        # mode, or wandb disabled); logging is best-effort, never fatal.
        if trainer.logger is not None and logs:
            trainer.logger.log_metrics(logs, step=trainer.global_step)

    def on_train_epoch_end(self, trainer, pl_module):
        trunk_norms = []
        for name, param in pl_module.named_parameters():
            if any(name.startswith(m) for m in
                   ["affinity_module", "affinity_module1", "affinity_module2"]):
                continue
            trunk_norms.append(param.detach().norm(2).item())
        if trunk_norms and trainer.logger is not None:
            trainer.logger.log_metrics(
                {"trunk/max_weight_norm": max(trunk_norms)},
                step=trainer.global_step
            )
