"""Dataset and dataloader builders for URoute training, validation, and testing."""

from torch.utils.data import DataLoader

from datasets.augmentations import JointRoutabilityAugment
from datasets.uroute_dataset import URouteEpisodeDataset, URouteEvalDataset


def build_train_episodes(opt: dict) -> URouteEpisodeDataset:
    """Build meta-training episode loader backed by train_support / train_query CSVs."""
    aug_enabled = bool(opt.get("augment", True))
    augment = JointRoutabilityAugment(
        enabled=aug_enabled,
        max_shift_frac=float(opt.get("aug_max_shift_frac", 0.1)),
        rot90=bool(opt.get("aug_rot90", True)),
        hflip=bool(opt.get("aug_hflip", True)),
        vflip=bool(opt.get("aug_vflip", True)),
        seed=opt.get("seed", None),
    )
    return URouteEpisodeDataset(
        support_ann_file=opt["ann_file_train_support"],
        query_ann_file=opt["ann_file_train_query"],
        dataroot=opt.get("dataroot"),
        in_channels=int(opt.get("in_channels", 4)),
        feature_channels=opt.get("feature_channels", None),
        num_shots=int(opt.get("num_shots", 5)),
        augment=augment,
    )


def build_eval_loader(opt: dict) -> DataLoader:
    """Build deterministic batch_size=1 DataLoader for validation or testing.

    Expected keys in ``opt``:
      - ``ann_file_support``: path to support CSV (``d_s``)
      - ``ann_file_query``:   path to query CSV (``d_v`` for val, ``d_t`` for test)
      - ``dataroot``:         dataset root directory
      - ``in_channels``:      default 4
      - ``feature_channels``: optional list of channel indices (or None)
      - ``num_shots``:        default 5
      - ``support_mode``:     'per_query' | 'fixed_subset'
      - ``support_split_id``: int (default 0)
      - ``seed``:             int (default 42)
      - ``design_name_target``: optional design filter
      - ``max_samples``:      optional stratified sample cap (validation only)
      - ``num_workers``:      default 2
      - ``cpu``:              bool (default False)
    """
    dataset = URouteEvalDataset(
        support_ann_file=opt["ann_file_support"],
        query_ann_file=opt["ann_file_query"],
        dataroot=opt.get("dataroot"),
        in_channels=int(opt.get("in_channels", 4)),
        feature_channels=opt.get("feature_channels", None),
        num_shots=int(opt.get("num_shots", 5)),
        support_mode=opt.get("support_mode", "per_query"),
        support_split_id=int(opt.get("support_split_id", 0)),
        seed=int(opt.get("seed", 42)),
        design_name_target=opt.get("design_name_target", None),
        max_samples=opt.get("max_samples", None),
    )
    return DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(opt.get("num_workers", 2)),
        pin_memory=not bool(opt.get("cpu", False)),
    )
