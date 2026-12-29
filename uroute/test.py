"""Hydra entrypoint for URoute meta-testing on CircuitNet DRC."""

from __future__ import annotations

import logging

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from src.datasets import CircuitNetDRCMetaDataset
from src.engine import Evaluator
from src.models import URoute
from src.utils import AimLogger, load_checkpoint, setup_runtime

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    logger.info("Resolved configuration:\n%s", OmegaConf.to_yaml(cfg, resolve=True))

    if not cfg.test.checkpoint_path:
        raise ValueError(
            "test.checkpoint_path is required for test.py "
            "(e.g., test.checkpoint_path=outputs/<run>/checkpoints/best_model.pth)."
        )

    device = setup_runtime(cfg)
    data_root = to_absolute_path(str(cfg.dataset.data_root))
    checkpoint_path = to_absolute_path(str(cfg.test.checkpoint_path))

    with AimLogger(cfg) as aim_logger:
        model = URoute.from_config(cfg.model)
        checkpoint = load_checkpoint(
            filepath=checkpoint_path,
            model=model,
            map_location=device,
        )
        model.to(device)
        model.eval()

        ckpt_threshold = checkpoint.get("best_threshold")

        split_ratios = (
            float(cfg.dataset.split_ratios.support),
            float(cfg.dataset.split_ratios.val),
            float(cfg.dataset.split_ratios.test),
        )
        dataset = CircuitNetDRCMetaDataset(
            data_root=data_root,
            design_names=list(cfg.dataset.test_designs),
            feature_subdir=str(cfg.dataset.feature_subdir),
            label_subdir=str(cfg.dataset.label_subdir),
            image_size=int(cfg.dataset.image_size),
            expected_channels=int(cfg.model.in_channels_query),
            split_ratios=split_ratios,
            seed=int(cfg.seed),
            augmentation=None,
            num_workers=int(cfg.dataset.num_workers),
            pin_memory=bool(cfg.dataset.pin_memory),
        )

        evaluator = Evaluator(
            cfg=cfg,
            model=model,
            dataset=dataset,
            aim_logger=aim_logger,
            device=device,
            ckpt_best_threshold=float(ckpt_threshold) if ckpt_threshold is not None else None,
        )
        evaluator.run_all()
        logger.info("Evaluation completed.")


if __name__ == "__main__":
    main()
