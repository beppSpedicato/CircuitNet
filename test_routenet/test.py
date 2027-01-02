"""Hydra entrypoint for full-test-set and per-design RouteNet evaluation."""

from __future__ import annotations

import logging

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from src.datasets import CircuitNetDRCTestDataset
from src.engine import RouteNetEvaluator
from src.models import build_routenet
from src.utils import AimLogger, load_routenet_checkpoint, setup_runtime

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    logger.info("Resolved configuration:\n%s", OmegaConf.to_yaml(cfg, resolve=True))

    if not cfg.test.checkpoint_path:
        raise ValueError(
            "test.checkpoint_path is required for test.py "
            "(e.g., test.checkpoint_path=/path/to/model_iters_200000.pth)."
        )

    eval_full = bool(OmegaConf.select(cfg, "test.eval_full", default=True))
    eval_per_design = bool(OmegaConf.select(cfg, "test.eval_per_design", default=True))
    if not eval_full and not eval_per_design:
        raise ValueError(
            "At least one of test.eval_full or test.eval_per_design must be true."
        )

    device = setup_runtime(cfg)
    data_root = to_absolute_path(str(cfg.dataset.data_root))
    checkpoint_path = to_absolute_path(str(cfg.test.checkpoint_path))
    ann_file = (
        to_absolute_path(str(cfg.dataset.ann_file))
        if cfg.dataset.ann_file
        else None
    )
    design_names = (
        list(cfg.dataset.test_designs)
        if cfg.dataset.test_designs
        else None
    )

    with AimLogger(cfg) as aim_logger:
        model = build_routenet(cfg.model)
        load_routenet_checkpoint(
            filepath=checkpoint_path,
            model=model,
            map_location=device,
            strict=True,
        )
        model.to(device)
        model.eval()

        dataset = CircuitNetDRCTestDataset(
            data_root=data_root,
            ann_file=ann_file,
            design_names=design_names,
            feature_subdir=str(cfg.dataset.feature_subdir),
            label_subdir=str(cfg.dataset.label_subdir),
            image_size=int(cfg.dataset.image_size),
            expected_channels=int(cfg.model.in_channels),
            normalize_label=bool(cfg.dataset.normalize_label),
            num_workers=int(cfg.dataset.num_workers),
            pin_memory=bool(cfg.dataset.pin_memory),
        )

        evaluator = RouteNetEvaluator(
            cfg=cfg,
            model=model,
            dataset=dataset,
            aim_logger=aim_logger,
            device=device,
        )
        evaluator.evaluate()
        logger.info("Evaluation completed.")


if __name__ == "__main__":
    main()
