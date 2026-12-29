"""Hydra entrypoint for URoute meta-training on CircuitNet DRC."""

from __future__ import annotations

import logging
import os

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from src.datasets import (
    CircuitNetDRCMetaDataset,
    GeometricAugmentation,
    ImportanceSamplingTaskManager,
)
from src.engine import Trainer
from src.models import URoute
from src.utils import AimLogger, setup_runtime

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    logger.info("Resolved configuration:\n%s", OmegaConf.to_yaml(cfg, resolve=True))

    device = setup_runtime(cfg)
    data_root = to_absolute_path(str(cfg.dataset.data_root))

    # Resolve optional resume_checkpoint relative to original working directory
    if getattr(cfg.train, "resume_checkpoint", None):
        cfg.train.resume_checkpoint = to_absolute_path(str(cfg.train.resume_checkpoint))

    os.makedirs(str(cfg.paths.checkpoint_dir), exist_ok=True)

    with AimLogger(cfg) as aim_logger:
        augmentation = GeometricAugmentation.from_config(cfg.dataset.augmentation)
        split_ratios = (
            float(cfg.dataset.split_ratios.support),
            float(cfg.dataset.split_ratios.val),
            float(cfg.dataset.split_ratios.test),
        )

        dataset = CircuitNetDRCMetaDataset(
            data_root=data_root,
            design_names=list(cfg.dataset.train_designs),
            feature_subdir=str(cfg.dataset.feature_subdir),
            label_subdir=str(cfg.dataset.label_subdir),
            image_size=int(cfg.dataset.image_size),
            expected_channels=int(cfg.model.in_channels_query),
            split_ratios=split_ratios,
            seed=int(cfg.seed),
            augmentation=augmentation,
            num_workers=int(cfg.dataset.num_workers),
            pin_memory=bool(cfg.dataset.pin_memory),
        )

        model = URoute.from_config(cfg.model)
        num_params = sum(p.numel() for p in model.parameters())
        logger.info("Initialized URoute model (%d trainable/total parameters).", num_params)

        is_cfg = cfg.train.importance_sampling
        sampler = ImportanceSamplingTaskManager(
            design_names=dataset.design_names,
            enabled=bool(is_cfg.enabled),
            history_size=int(is_cfg.history_size),
            gamma=float(is_cfg.gamma),
            warmup_iters=int(is_cfg.warmup_iters),
            seed=int(cfg.seed),
        )

        trainer = Trainer(
            cfg=cfg,
            model=model,
            dataset=dataset,
            sampler=sampler,
            aim_logger=aim_logger,
            device=device,
        )
        best_ckpt = trainer.train()
        logger.info("Training finished. Best/last checkpoint: %s", best_ckpt)


if __name__ == "__main__":
    main()
