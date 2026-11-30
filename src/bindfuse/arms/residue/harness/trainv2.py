import os
import random
import string
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import hydra
import omegaconf
import pytorch_lightning as pl
import torch
import torch.multiprocessing
from omegaconf import OmegaConf, listconfig
from pytorch_lightning import LightningModule
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities import rank_zero_only

from boltz.data.module.trainingv3 import BoltzTrainingDataModule, DataConfig
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from .callbacks.param_monitor import AffinityParamMonitor
from .callbacks.progress_printer import TrainingProgressPrinter
from .callbacks.affinity_monitor import AffinityMonitor


@dataclass
class TrainConfig:
    """Train configuration.

    Attributes
    ----------
    data : DataConfig
        The data configuration.
    model : ModelConfig
        The model configuration.
    output : str
        The output directory.
    trainer : Optional[dict]
        The trainer configuration.
    resume : Optional[str]
        The resume checkpoint.
    pretrained : Optional[str]
        The pretrained model.
    wandb : Optional[dict]
        The wandb configuration.
    disable_checkpoint : bool
        Disable checkpoint.
    matmul_precision : Optional[str]
        The matmul precision.
    find_unused_parameters : Optional[bool]
        Find unused parameters.
    ddp_static_graph : Optional[bool]
        Use static graph for DDP -- required for gradient accumulation with frozen modules
    save_top_k : Optional[int]
        Save top k checkpoints.
    validation_only : bool
        Run validation only.
    debug : bool
        Debug mode.
    strict_loading : bool
        Fail on mismatched checkpoint weights.
    load_confidence_from_trunk: Optional[bool]
        Load pre-trained confidence weights from trunk.
    """

    data: DataConfig
    model: LightningModule
    output: str
    trainer: Optional[dict] = None
    resume: Optional[str] = None
    pretrained: Optional[str] = None
    wandb: Optional[dict] = None
    disable_checkpoint: bool = False
    matmul_precision: Optional[str] = None
    find_unused_parameters: Optional[bool] = False
    ddp_static_graph: Optional[bool] = False
    save_top_k: Optional[int] = 1
    validation_only: bool = False
    # Which validation metric selects the best checkpoint and drives early
    # stopping. Default keeps the fork's pearson; this project's real target is
    # val/affinity_pairs_ordered (within-assay ranking), logged by AffinityMonitor.
    select_on: Optional[str] = None
    # 0 disables early stopping. With ~80 min per epoch, a fixed long run costs
    # days even if the model stopped improving early.
    early_stop_patience: int = 0
    debug: bool = False
    strict_loading: bool = True
    load_confidence_from_trunk: Optional[bool] = False
    # ---- residue arm: pretrained-weight handling -----------------------------
    # strict=True on the checkpoint load. Must be False whenever the affinity
    # module carries P4's zero-gated additions, which the stock checkpoint lacks.
    strict_pretrained: bool = False
    # keep | targeted | shrink | full  -- see reinit.py. "keep" is the previous
    # behaviour, so the vanilla arm is unchanged by this flag existing.
    init_strategy: str = "keep"
    # shrink-and-perturb coefficients (Ash & Adams 2020): theta <- lam*theta + gam*theta_fresh
    init_lambda: float = 0.5
    init_gamma: float = 0.1


def train(raw_config: str, args: list[str]) -> None:  # noqa: C901, PLR0912, PLR0915
    """Run training.

    Parameters
    ----------
    raw_config : str
        The input yaml configuration.
    args : list[str]
        Any command line overrides.

    """
    config_path = Path(raw_config)
    config_dir = str(config_path.parent.absolute())
    config_name = config_path.stem

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        raw_config = compose(config_name=config_name, overrides=args)

    raw_config = omegaconf.OmegaConf.to_container(raw_config, resolve=True)
    raw_config.pop("paths", None)
    raw_config = omegaconf.OmegaConf.create(raw_config)

    # Instantiate the task
    cfg = hydra.utils.instantiate(raw_config)
    cfg = TrainConfig(**cfg)

    # Set matmul precision
    # REPRODUCIBILITY. Nothing here ever seeded the global RNGs: `random_seed`
    # in the data config reaches only trainingv3 (the val dataset's generator),
    # so model dropout, the sampler and CUDA all ran unseeded. Measured cost --
    # two runs of the residue `shrink` arm with byte-identical configs diverged
    # by 6.2 points of val/affinity_pairs_ordered at the SAME step (58.1% vs
    # 51.9%), which is ~7x the binomial SE of a single evaluation. Run-to-run
    # variance dominated evaluation variance, so every single-run comparison
    # between arms was underpowered and one arm's apparent 7-sigma win did not
    # reproduce. Seed everything, including dataloader workers.
    pl.seed_everything(int(getattr(cfg.data, "random_seed", 43) or 43), workers=True)

    if cfg.matmul_precision is not None:
        torch.set_float32_matmul_precision(cfg.matmul_precision)

    # Create trainer dict
    trainer = cfg.trainer
    if trainer is None:
        trainer = {}

    # Flip some arguments in debug mode
    devices = trainer.get("devices", 1)

    wandb = cfg.wandb
    if cfg.debug:
        if isinstance(devices, int):
            devices = 1
        elif isinstance(devices, (list, listconfig.ListConfig)):
            devices = [devices[0]]
        trainer["devices"] = devices
        cfg.data.num_workers = 0
        if wandb:
            wandb = None

    # Create objects
    data_config = DataConfig(**cfg.data)
    data_module = BoltzTrainingDataModule(data_config)
    model_module = cfg.model

    if cfg.pretrained and not cfg.resume:
        file_path = cfg.pretrained

        print(f"Loading model from {file_path}")
        # strict=False, not strict=True: the residue arm's affinity module may
        # carry P4's two zero-initialised additions (contact_bin_pairwise_embed,
        # affinity_heads.pool_gate) which do not exist in the stock checkpoint.
        # Both are exact no-ops at init, so a stock load stays bit-identical.
        # Missing keys are printed below so a genuine load failure cannot hide
        # behind the relaxed flag.
        strict = bool(getattr(cfg, "strict_pretrained", False))
        model_module = type(model_module).load_from_checkpoint(
            file_path, map_location="cpu", strict=strict, **(model_module.hparams)
        )
        if not strict:
            import torch as _torch
            _ck = _torch.load(file_path, map_location="cpu", weights_only=False)
            _sd = _ck.get("state_dict", _ck)
            _missing = [k for k in model_module.state_dict() if k not in _sd]
            _unexpected = [k for k in _sd if k not in model_module.state_dict()]
            print(f"  checkpoint load: {len(_missing)} missing, {len(_unexpected)} unexpected")
            for k in _missing[:10]:
                print(f"    missing:    {k}")
            for k in _unexpected[:10]:
                print(f"    unexpected: {k}")
            del _ck, _sd

        # Initialisation strategy for the residue arm. Default "keep" reproduces
        # the previous behaviour exactly, so the vanilla arm is unaffected.
        _strategy = str(getattr(cfg, "init_strategy", "keep"))
        if _strategy != "keep":
            # harness/train/trainv2.py -> the run root that holds reinit.py
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from ..reinit import apply_strategy

            apply_strategy(
                model_module, _strategy,
                lam=float(getattr(cfg, "init_lambda", 0.5)),
                gam=float(getattr(cfg, "init_gamma", 0.1)),
                # Draw from the run's seed, not a hardcoded 0 -- otherwise every
                # seed produces the SAME reset/perturbation and multi-seed runs
                # differ only in dropout.
                seed=int(getattr(cfg.data, "random_seed", 0) or 0),
            )
            # apply_strategy calls torch.manual_seed itself, so restore the run
            # seed afterwards; otherwise the training RNG state depends on how
            # many draws the strategy happened to make.
            pl.seed_everything(int(getattr(cfg.data, "random_seed", 43) or 43),
                               workers=True)

    # Create checkpoint callback
    callbacks = []
    dirpath = cfg.output
    if not cfg.disable_checkpoint:
        # Determine what metric to monitor based on configuration
        if hasattr(cfg.model, 'affinity_prediction') and cfg.model.affinity_prediction:
            # Selectable via +select_on=... . Default stays pearson; the
            # project's real target is val/affinity_pairs_ordered (within-assay
            # ranking), which AffinityMonitor logs.
            monitor_metric = cfg.select_on or "val/affinity_pearson"
            monitor_mode = "max"
        elif hasattr(cfg.model, 'validate_structure') and cfg.model.validate_structure:
            monitor_metric = "val/lddt"
            monitor_mode = "max"
        else:
            # Default: just save all
            monitor_metric = None
            monitor_mode = None

        mc = ModelCheckpoint(
            monitor=monitor_metric,
            save_top_k=cfg.save_top_k,
            save_last=True,
            mode=monitor_mode,
            every_n_epochs=1,
        )
        callbacks = [mc]

    # Parameter monitoring: per-layer grad/weight norms for the affinity head + trunk-frozen check
    callbacks.append(AffinityParamMonitor())
    # Early stopping: with ~80 min per epoch, running a fixed 50 epochs costs
    # ~3 days regardless of whether the model stopped improving on epoch 8.
    patience = int(cfg.early_stop_patience or 0)
    if patience:
        from pytorch_lightning.callbacks import EarlyStopping
        callbacks.append(EarlyStopping(
            monitor=cfg.select_on or "val/affinity_pearson",
            mode="max", patience=patience, verbose=True, check_finite=False,
            # strict=False: a missing metric warns instead of raising. Without it
            # any epoch that produces no validation predictions kills a multi-day
            # run outright, an hour after the last checkpoint.
            strict=False))
    # Terminal status + live health checks: per-step loss/lr/grad_norm, weight-update
    # (trainable vs frozen) deltas, epoch banners, per-val Pearson, checkpoint saves
    # interval overridable so a short diagnostic run can print every step
    # AffinityMonitor replaces the raw progress printer for affinity runs: it
    # reports against the vanilla zero-shot baseline, shows whether the ranking
    # objective actually had comparisons to make, and flags a collapsing model.
    if getattr(cfg.model, "affinity_prediction", False):
        callbacks.append(AffinityMonitor(
            every_n_steps=int(os.environ.get("BOLTZ_PRINT_EVERY", "25")),
            manifest_dir=str(cfg.data.datasets[0].target_dir)))
    else:
        callbacks.append(TrainingProgressPrinter(
        every_n_steps=int(os.environ.get("BOLTZ_PRINT_EVERY", "50"))))

    # Create wandb logger
    loggers = []
    if wandb:
        wdb_logger = WandbLogger(
            name=wandb["name"],
            group=wandb["name"],
            save_dir=cfg.output,
            project=wandb["project"],
            # entity=wandb["entity"], ## uncomment when using the wandb api
            log_model=False,
        )
        loggers.append(wdb_logger)
        # Save the config to wandb

        @rank_zero_only
        def save_config_to_wandb() -> None:
            try:
                config_out = Path(wdb_logger.experiment.dir) / "run.yaml"
                with Path.open(config_out, "w") as f:
                    OmegaConf.save(raw_config, f)
                wdb_logger.experiment.save(str(config_out))
            except Exception as e:
                print(f"Warning: Could not save config to wandb: + {e}")

        save_config_to_wandb()

    # Set up trainer
    strategy = "auto"
    if (isinstance(devices, int) and devices > 1) or (
        isinstance(devices, (list, listconfig.ListConfig)) and len(devices) > 1
    ):
        strategy = DDPStrategy(find_unused_parameters=cfg.find_unused_parameters, static_graph=cfg.ddp_static_graph)

    trainer = pl.Trainer(
        default_root_dir=str(dirpath),
        strategy=strategy,
        callbacks=callbacks,
        logger=loggers,
        enable_checkpointing=not cfg.disable_checkpoint,
        reload_dataloaders_every_n_epochs=1,
        **trainer,
    )

    if not cfg.strict_loading:
        model_module.strict_loading = False

    if cfg.validation_only:
        trainer.validate(
            model_module,
            datamodule=data_module,
            ckpt_path=cfg.resume,
        )
    else:
        trainer.fit(
            model_module,
            datamodule=data_module,
            ckpt_path=cfg.resume,
        )


if __name__ == "__main__":
    arg1 = sys.argv[1]
    arg2 = sys.argv[2:]
    train(arg1, arg2)
