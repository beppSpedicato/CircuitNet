# Copyright 2022 CircuitNet. All rights reserved.

from torch.utils.data import DataLoader
from datasets.drc_dataset import DRCDataset
from datasets.uroute_dataset import (
    TaskImportanceSampler,
    URouteImportanceBatchSampler,
    URouteTrainDataset,
    build_uroute_test_splits,
    build_uroute_val_dataset,
)
import time


class IterLoader:
    def __init__(self, dataloader):
        self._dataloader = dataloader
        self.iter_loader = iter(self._dataloader)

    def __next__(self):
        try:
            data = next(self.iter_loader)
        except StopIteration:
            time.sleep(2)
            self.iter_loader = iter(self._dataloader)
            data = next(self.iter_loader)
        return data

    def __len__(self):
        return len(self._dataloader)

    def __iter__(self):
        return self


def build_dataset(opt):
    """Build a dataloader from options.

    Expected fields in opt:
      - ann_file: path to csv
      - dataroot: dataset root
      - test_mode: bool
      - batch_size: int (train only)
      - design_name_target: str (optional, filter samples to a single design)

    Returns:
      - test_mode=True: torch.utils.data.DataLoader
      - test_mode=False: IterLoader over a DataLoader (infinite stream)
    """
    dataset = DRCDataset(**opt)
    if opt['test_mode']:
        return DataLoader(dataset=dataset, num_workers=1, batch_size=1, shuffle=False)
    else:
        return IterLoader(
            DataLoader(
                dataset=dataset,
                num_workers=16,
                batch_size=opt.pop('batch_size'),
                shuffle=True,
                drop_last=True,
                pin_memory=True,
            )
        )


def build_uroute_train_loader(opt):
    """Build episodic URoute training DataLoader and main-process importance sampler.

    Returns:
      - (loader, importance_sampler, train_dataset)
    """
    opt = dict(opt)
    seed = int(opt.get('seed', 42)) if opt.get('seed', None) is not None else 42
    n_shots = int(opt.get('n_shots', 5))
    batch_size = int(opt.get('batch_size', 4))
    num_workers = int(opt.get('num_workers', 4))
    use_is = bool(opt.get('use_importance_sampling', True))
    is_buffer_size = int(opt.get('is_buffer_size', 10))
    is_gamma = float(opt.get('is_gamma', 0.01))
    use_pin_memory = not bool(opt.get('cpu', False))

    train_dataset = URouteTrainDataset(
        ann_file=opt['ann_file_train'],
        dataroot=opt.get('dataroot', None),
        n_shots=n_shots,
        augment=bool(opt.get('augment', True)),
        max_translate_frac=float(opt.get('max_translate_frac', 0.1)),
        design_name_target=opt.get('design_name_target', None),
    )

    importance_sampler = TaskImportanceSampler(
        task_keys=train_dataset.task_keys,
        buffer_size=is_buffer_size,
        gamma=is_gamma,
        seed=seed,
        enabled=use_is,
    )
    batch_sampler = URouteImportanceBatchSampler(
        importance_sampler=importance_sampler,
        task_sizes=train_dataset.task_sizes,
        n_shots=n_shots,
        batch_size=batch_size,
        seed=seed,
    )

    dl_kwargs = dict(
        dataset=train_dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    if num_workers > 0:
        dl_kwargs['prefetch_factor'] = int(opt.get('prefetch_factor', 2))

    loader = DataLoader(**dl_kwargs)
    return loader, importance_sampler, train_dataset


def build_uroute_val_loader(opt, train_dataset=None):
    """Build deterministic finite validation DataLoader for URouteNet."""
    opt = dict(opt)
    val_dataset = build_uroute_val_dataset(opt, train_dataset=train_dataset)
    num_workers = int(opt.get('val_num_workers', min(2, int(opt.get('num_workers', 4)))))
    return DataLoader(
        dataset=val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
    )


def build_uroute_test_loaders(opt):
    """Build disjoint calibration (d_v) and test (d_t) DataLoaders for URouteNet.

    Returns:
      - (calib_loader_or_None, test_loader, split_summary)
    """
    opt = dict(opt)
    calib_ds, test_ds, split_summary = build_uroute_test_splits(opt)
    num_workers = int(opt.get('test_num_workers', 1))
    calib_loader = (
        DataLoader(dataset=calib_ds, batch_size=1, shuffle=False, num_workers=num_workers)
        if calib_ds is not None
        else None
    )
    test_loader = DataLoader(
        dataset=test_ds, batch_size=1, shuffle=False, num_workers=num_workers
    )
    return calib_loader, test_loader, split_summary
