# Copyright 2022 CircuitNet. All rights reserved.

from __future__ import annotations

import os.path as osp
import copy
import re
from typing import Optional
import numpy as np

_N28_DESIGN_RE = re.compile(r'^\d{1,5}-(?P<design>.+?)-\d(?:-|$)')


def extract_design_name(file_path: str) -> Optional[str]:
    """Extract the design name from a CircuitNet sample path or filename.

    Supported naming formats (applied to filename stem without extension):
    - N14-style: ``<design-name>_<other_stuff>`` (separator ``_``, internal ``-``)
    - N28-style: ``<id>-<design-name>-<macro_count>-<other-stuff>``
      where ``id`` is 1-5 digits and ``macro_count`` is a single digit.
    """
    stem = osp.splitext(osp.basename(file_path))[0]
    if '_' in stem:
        return stem.split('_', 1)[0]
    match = _N28_DESIGN_RE.match(stem)
    if match:
        return match.group('design')
    return None


def extract_task_key(file_path: str) -> tuple[str, str]:
    """Extract a ``(tech_node, design_name)`` task key from a CircuitNet sample path.

    Supported naming formats:
    - N14-style (``'_'`` in stem): ``('N14', <design>)``
    - N28-style (matches ``_N28_DESIGN_RE``): ``('N28', <design>)``
    - Fallback: ``('UNKNOWN', <stem>)``
    """
    stem = osp.splitext(osp.basename(file_path))[0]
    if '_' in stem:
        return ('N14', stem.split('_', 1)[0])
    match = _N28_DESIGN_RE.match(stem)
    if match:
        return ('N28', match.group('design'))
    return ('UNKNOWN', stem)


def load_feature_label_pair(feature_path: str, label_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a CircuitNet DRC feature/label pair as contiguous CHW float32 arrays.

    Handles feature maps in HWC ``(H, W, C)`` layout (and 2D ``(H, W)`` fallback)
    and labels in 2D ``(H, W)``, HWC ``(H, W, 1)``, or CHW ``(1, H, W)`` layouts.
    """
    feature = np.load(feature_path)
    if feature.ndim == 3:
        feature = feature.transpose(2, 0, 1)
    elif feature.ndim == 2:
        feature = feature[np.newaxis, ...]
    else:
        raise ValueError(
            f"Unexpected feature shape {feature.shape} for '{feature_path}'"
        )
    feature = np.ascontiguousarray(feature, dtype=np.float32)

    label = np.load(label_path)
    if label.ndim == 2:
        label = label[np.newaxis, ...]
    elif label.ndim == 3 and label.shape[2] == 1:
        label = label.transpose(2, 0, 1)
    elif label.ndim == 3 and label.shape[0] == 1:
        pass
    else:
        raise ValueError(
            f"Unexpected label shape {label.shape} for '{label_path}'"
        )
    label = np.ascontiguousarray(label, dtype=np.float32)

    return feature, label


class DRCDataset(object):
    def __init__(self, ann_file, dataroot, test_mode=None, design_name_target=None, **kwargs):
        super().__init__()
        self.ann_file = ann_file
        self.dataroot = dataroot
        self.test_mode = test_mode
        self.design_name_target = design_name_target
        self.data_infos = self.load_annotations()

    def load_annotations(self):
        data_infos = []
        available_designs = set()
        with open(self.ann_file, 'r') as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                feature, label = line.split(',')
                if self.design_name_target is not None:
                    design_name = extract_design_name(label)
                    if design_name is not None:
                        available_designs.add(design_name)
                    if design_name != self.design_name_target:
                        continue
                feature_path, label_path = feature, label
                if self.dataroot is not None:
                    feature_path = osp.join(self.dataroot, feature)
                    label_path = osp.join(self.dataroot, label)
                data_infos.append(dict(feature_path=feature_path, label_path=label_path))

        if self.design_name_target is not None and len(data_infos) == 0:
            raise ValueError(
                f"No samples matched design_name_target={self.design_name_target!r} "
                f"in '{self.ann_file}'. Available designs: {sorted(available_designs)}"
            )
        return data_infos

    def prepare_data(self, idx):
        results = copy.deepcopy(self.data_infos[idx])

        feature, label = load_feature_label_pair(results['feature_path'], results['label_path'])

        return feature, label, results['label_path']

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, idx):
        return self.prepare_data(idx)