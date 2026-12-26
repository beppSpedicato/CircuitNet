#!/usr/bin/env python3
"""Pure-stdlib shared utilities for CircuitNet DRC siloed learning.

All orchestration code avoids third-party dependencies so it can be validated
locally without PyTorch/Hydra/NumPy/Pandas/PyYAML, while invoking the existing
``drc_prediction/train.py`` and ``drc_prediction/test.py`` scripts on the remote
server with ``cwd=drc_prediction`` and relative ``save_path`` values.
"""

from __future__ import annotations

import csv
import math
import os
import os.path as osp
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

SILOED_LEARNING_DIR = osp.dirname(osp.abspath(__file__))
DRC_PREDICTION_DIR = osp.dirname(SILOED_LEARNING_DIR)
DEFAULT_TRAINING_REL = "siloed_learning/siloed_training"
DEFAULT_NODE_TRAINING_REL = "siloed_learning/siloed_training_node"
DEFAULT_TRAIN_MERGED_REL = "./files/train_merged.csv"
DEFAULT_TEST_MERGED_REL = "./files/test_merged.csv"
ALL_TEST_TARGET = "ALL"
COMPLETED_STATUSES = ("ok", "partial_roc_fallback")

RESULT_COLUMNS = [
    "train_silo",
    "test_design",
    "accuracy",
    "f1",
    "roc_auc",
    "nrms",
    "ssim",
    "precision",
    "recall",
    "checkpoint",
    "status",
]

NODE_RESULT_COLUMNS = [
    "train_node",
    "test_node",
    "accuracy",
    "f1",
    "roc_auc",
    "nrms",
    "ssim",
    "precision",
    "recall",
    "checkpoint",
    "status",
]

DESIGN_ON_NODE_RESULT_COLUMNS = [
    "train_silo",
    "test_node",
    "accuracy",
    "f1",
    "roc_auc",
    "nrms",
    "ssim",
    "precision",
    "recall",
    "checkpoint",
    "status",
]

# Regexes matching CircuitNet/create_fed_metadata.py exactly.
N14_RE = re.compile(
    r"^(?P<design_name>.+?)_freq_(?P<freq_mhz>[^_]+)_mp_(?P<macro_placement>[^_]+)"
    r"_fpu_(?P<utilization>[^_]+)_fpa_(?P<aspect_ratio>[^_]+)"
    r"_p_(?P<power_mesh>[^_]+)_fi_(?P<filler_insertion>[^_]+)$"
)

N28_RE = re.compile(
    r"^(?P<sample_id>\d+)-(?P<design_name>.+?)-(?P<macro_count>\d+)"
    r"-c(?P<clock>[^-]+)-u(?P<utilization>[^-]+)-m(?P<macro_placement>[^-]+)"
    r"-p(?P<power_mesh>[^-]+)-f(?P<filler_insertion>[^-]+)$"
)

_FLOAT_TOKEN = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|NaN|NAN|inf|Inf|INF|-inf|-Inf|-INF)"
_NRMS_RE = re.compile(rf"===> Avg\. NRMS:\s*{_FLOAT_TOKEN}")
_SSIM_RE = re.compile(rf"===> Avg\. SSIM:\s*{_FLOAT_TOKEN}")
_ROC_AUC_RE = re.compile(rf"===> AUC of ROC\.\s*{_FLOAT_TOKEN}")
_ACC_RE = re.compile(rf"===> Accuracy @ label>=[^:]+:\s*{_FLOAT_TOKEN}")
_PREC_RE = re.compile(rf"===> Precision:\s*{_FLOAT_TOKEN}")


def _normalize_rel(rel_path: str) -> str:
    """Normalize a relative path to POSIX form without leading './' or trailing '/'."""
    norm = rel_path.replace("\\", "/").strip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _resolve_from_drc_dir(path: str) -> str:
    if osp.isabs(path):
        return path
    return osp.normpath(osp.join(DRC_PREDICTION_DIR, path))


def _format_yaml_number(value: float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _format_yaml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _format_yaml_number(value)
    text = str(value)
    # Quote strings that could be mis-parsed by YAML 1.1/1.2.
    special_tokens = {"true", "false", "null", "none", "yes", "no", "on", "off", ""}
    needs_quote = (
        text.lower() in special_tokens
        or any(ch in text for ch in (":", "#", "[", "]", "{", "}", ",", "&", "*", "?", "|", ">", "!", "%", "@", "`"))
        or text[0] in ("'", '"', " ", "\t")
        or text[-1] in (" ", "\t")
    )
    if needs_quote:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _safe_float(token: str) -> Optional[float]:
    try:
        return float(token)
    except (TypeError, ValueError):
        return None


def _last_match_float(pattern: re.Pattern[str], text: str) -> Optional[float]:
    matches = pattern.findall(text)
    if not matches:
        return None
    return _safe_float(matches[-1])


@dataclass
class SiloedConfig:
    """Hyperparameters and path configuration for RouteNetGN + BiasedMSELoss silos."""

    dataroot: str = "/home/spedicato/newcas/CircuitNet_datasets/CircuitNet-merged/training_set/DRC"
    gpu: int = 0
    seed: int = 42
    max_iters: int = 100000
    save_freq: int = 20000
    model_type: str = "RouteNetGroupNorm"
    batch_size: int = 8
    in_channels: int = 9
    out_channels: int = 1
    lr: float = 0.0002
    weight_decay: float = 0.0001
    loss_type: str = "BiasedMSELoss"
    biased_loss_s: float = 5
    biased_loss_b: float = 0.1
    threshold: float = 0.1
    eval_metric: Tuple[str, ...] = ("NRMS", "SSIM")
    plot_roc: bool = True
    training_rel_dir: str = DEFAULT_TRAINING_REL
    train_merged_csv: str = DEFAULT_TRAIN_MERGED_REL
    test_merged_csv: str = DEFAULT_TEST_MERGED_REL

    @property
    def training_rel(self) -> str:
        rel = _normalize_rel(self.training_rel_dir)
        if not rel or osp.isabs(self.training_rel_dir):
            raise ValueError(
                f"training_rel_dir must be a non-empty relative path under drc_prediction/, "
                f"got {self.training_rel_dir!r}"
            )
        return rel

    @property
    def training_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.training_rel)

    @property
    def metadata_rel_dir(self) -> str:
        return f"{self.training_rel}/metadata"

    @property
    def metadata_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.metadata_rel_dir)

    @property
    def train_config_rel_dir(self) -> str:
        return f"{self.training_rel}/configs/train"

    @property
    def train_config_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.train_config_rel_dir)

    @property
    def test_config_rel_dir(self) -> str:
        return f"{self.training_rel}/configs/test"

    @property
    def test_config_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.test_config_rel_dir)

    @property
    def runs_rel_dir(self) -> str:
        return f"{self.training_rel}/runs"

    @property
    def runs_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.runs_rel_dir)

    @property
    def logs_rel_dir(self) -> str:
        return f"{self.training_rel}/logs"

    @property
    def logs_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.logs_rel_dir)

    @property
    def hydra_logs_rel_dir(self) -> str:
        return f"{self.training_rel}/hydra_logs"

    @property
    def hydra_logs_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.hydra_logs_rel_dir)

    @property
    def results_rel_dir(self) -> str:
        return f"{self.training_rel}/results"

    @property
    def results_abs_dir(self) -> str:
        return osp.join(DRC_PREDICTION_DIR, self.results_rel_dir)

    @property
    def default_results_csv_abs(self) -> str:
        return osp.join(self.results_abs_dir, "siloed_test_results.csv")

    @property
    def default_node_results_csv_abs(self) -> str:
        return osp.join(self.results_abs_dir, "siloed_node_test_results.csv")

    @property
    def default_design_on_node_results_csv_abs(self) -> str:
        return osp.join(self.results_abs_dir, "siloed_test_by_node_results.csv")

    @property
    def train_merged_abs(self) -> str:
        return _resolve_from_drc_dir(self.train_merged_csv)

    @property
    def test_merged_abs(self) -> str:
        return _resolve_from_drc_dir(self.test_merged_csv)

    def silo_train_csv_rel(self, design_name: str) -> str:
        return f"./{self.metadata_rel_dir}/train_{design_name}.csv"

    def silo_train_csv_abs(self, design_name: str) -> str:
        return osp.join(self.metadata_abs_dir, f"train_{design_name}.csv")

    def silo_test_csv_rel(self, name: str) -> str:
        # No leading './' so Hydra CLI overrides and open() from drc_prediction/ work cleanly.
        return f"{self.metadata_rel_dir}/test_{name}.csv"

    def silo_test_csv_abs(self, name: str) -> str:
        return osp.join(self.metadata_abs_dir, f"test_{name}.csv")

    def silo_run_rel(self, design_name: str) -> str:
        # No leading '/' or './' so train.py's f"./{save_path}/..." works directly.
        return f"{self.runs_rel_dir}/{design_name}"

    def silo_run_abs(self, design_name: str) -> str:
        return osp.join(self.runs_abs_dir, design_name)

    def silo_eval_base_rel(self, design_name: str) -> str:
        # No leading '/' so metrics.py's os.path.join(os.getcwd(), save_path, ...) works.
        return f"{self.runs_rel_dir}/{design_name}/eval"

    def silo_eval_base_abs(self, design_name: str) -> str:
        return osp.join(self.silo_run_abs(design_name), "eval")

    def silo_eval_target_rel(self, train_design: str, eval_target: str) -> str:
        return f"{self.silo_eval_base_rel(train_design)}/{eval_target}"

    def silo_eval_target_abs(self, train_design: str, eval_target: str) -> str:
        return osp.join(self.silo_eval_base_abs(train_design), eval_target)

    def silo_checkpoint_rel(self, design_name: str, checkpoint_iter: int) -> str:
        return f"./{self.runs_rel_dir}/{design_name}/model_iters_{checkpoint_iter}.pth"

    def silo_checkpoint_abs(self, design_name: str, checkpoint_iter: int) -> str:
        return osp.join(self.silo_run_abs(design_name), f"model_iters_{checkpoint_iter}.pth")

    def train_config_name(self, design_name: str) -> str:
        return f"drc_train_{design_name}_BS_GN"

    def test_config_name(self, design_name: str) -> str:
        return f"drc_test_{design_name}_BS_GN"

    def train_config_abs_path(self, design_name: str) -> str:
        return osp.join(self.train_config_abs_dir, f"{self.train_config_name(design_name)}.yaml")

    def test_config_abs_path(self, design_name: str) -> str:
        return osp.join(self.test_config_abs_dir, f"{self.test_config_name(design_name)}.yaml")

    def hydra_train_rel_dir(self, design_name: str) -> str:
        return f"{self.hydra_logs_rel_dir}/train/{design_name}"

    def hydra_test_rel_dir(self, train_design: str, eval_target: str) -> str:
        return f"{self.hydra_logs_rel_dir}/test/{train_design}/{eval_target}"

    def train_log_abs_path(self, design_name: str) -> str:
        return osp.join(self.logs_abs_dir, f"train_{design_name}.log")

    def test_log_abs_path(self, train_design: str, eval_target: str) -> str:
        return osp.join(self.logs_abs_dir, f"test_{train_design}_on_{eval_target}.log")


def validate_train_schedule(max_iters: int, save_freq: int, print_freq: int = 100) -> None:
    """Validate that train.py will actually write model_iters_<max_iters>.pth."""
    if max_iters <= 0:
        raise ValueError(f"max_iters must be positive, got {max_iters}")
    if save_freq <= 0:
        raise ValueError(f"save_freq must be positive, got {save_freq}")
    if max_iters % print_freq != 0:
        raise ValueError(
            f"max_iters ({max_iters}) must be divisible by print_freq ({print_freq}) "
            f"because train.py checks save_freq only every {print_freq} iterations."
        )
    if save_freq % print_freq != 0:
        raise ValueError(
            f"save_freq ({save_freq}) must be divisible by print_freq ({print_freq}) "
            f"because train.py checks save_freq only every {print_freq} iterations."
        )
    if max_iters % save_freq != 0:
        raise ValueError(
            f"max_iters ({max_iters}) must be divisible by save_freq ({save_freq}) "
            f"so model_iters_{max_iters}.pth is saved at the end of training."
        )


def extract_design_name_from_stem(stem: str, src_path: str = "", line_no: int = 0) -> str:
    """Extract design_name from an N14 or N28 CircuitNet filename stem."""
    m14 = N14_RE.match(stem)
    if m14:
        return m14.group("design_name")

    m28 = N28_RE.match(stem)
    if m28:
        return m28.group("design_name")

    location = f" in {src_path!r} line {line_no}" if src_path else ""
    raise ValueError(f"Unrecognized filename format{location}: stem={stem!r}")


def _extract_stem_from_row(line: str, src_path: str = "", line_no: int = 0) -> str:
    """Parse one headerless two-column annotation CSV row and return its validated stem."""
    parts = line.split(",")
    if len(parts) != 2:
        location = f" in {src_path!r} line {line_no}" if src_path else ""
        raise ValueError(
            f"Malformed row{location}: expected 2 comma-separated paths, got {len(parts)} ({line!r})"
        )
    feat_path, lab_path = parts[0].strip(), parts[1].strip()
    feat_stem = osp.splitext(osp.basename(feat_path))[0]
    lab_stem = osp.splitext(osp.basename(lab_path))[0]
    if feat_stem != lab_stem:
        location = f" in {src_path!r} line {line_no}" if src_path else ""
        raise ValueError(
            f"Feature/label stem mismatch{location}: {feat_stem!r} != {lab_stem!r}"
        )
    return feat_stem


def extract_design_name_from_row(line: str, src_path: str = "", line_no: int = 0) -> str:
    """Parse one headerless two-column annotation CSV row and return its design_name."""
    stem = _extract_stem_from_row(line, src_path=src_path, line_no=line_no)
    return extract_design_name_from_stem(stem, src_path=src_path, line_no=line_no)


def extract_node_type_from_stem(stem: str, src_path: str = "", line_no: int = 0) -> str:
    """Extract node type ('N14' or 'N28') from a CircuitNet filename stem."""
    if N14_RE.match(stem):
        return "N14"
    if N28_RE.match(stem):
        return "N28"

    location = f" in {src_path!r} line {line_no}" if src_path else ""
    raise ValueError(f"Unrecognized filename format{location}: stem={stem!r}")


def extract_node_type_from_row(line: str, src_path: str = "", line_no: int = 0) -> str:
    """Parse one headerless two-column annotation CSV row and return its node type."""
    stem = _extract_stem_from_row(line, src_path=src_path, line_no=line_no)
    return extract_node_type_from_stem(stem, src_path=src_path, line_no=line_no)


def discover_designs(csv_path: str) -> Dict[str, List[str]]:
    """Group all non-empty rows of a headerless RouteNet CSV by sorted design_name."""
    if not osp.isfile(csv_path):
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    grouped: Dict[str, List[str]] = {}
    with open(csv_path, "r", encoding="utf-8") as fin:
        for line_no, raw in enumerate(fin, start=1):
            line = raw.strip()
            if not line:
                continue
            design = extract_design_name_from_row(line, src_path=csv_path, line_no=line_no)
            grouped.setdefault(design, []).append(line)

    if not grouped:
        raise ValueError(f"No data rows found in {csv_path!r}")

    return {k: grouped[k] for k in sorted(grouped)}


def discover_nodes(csv_path: str) -> Dict[str, List[str]]:
    """Group all non-empty rows of a headerless RouteNet CSV by sorted node type."""
    if not osp.isfile(csv_path):
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    grouped: Dict[str, List[str]] = {}
    with open(csv_path, "r", encoding="utf-8") as fin:
        for line_no, raw in enumerate(fin, start=1):
            line = raw.strip()
            if not line:
                continue
            node = extract_node_type_from_row(line, src_path=csv_path, line_no=line_no)
            grouped.setdefault(node, []).append(line)

    if not grouped:
        raise ValueError(f"No data rows found in {csv_path!r}")

    return {k: grouped[k] for k in sorted(grouped)}


def select_names(
    available: Sequence[str],
    requested: Optional[Sequence[str]],
    kind: str,
    allow_all_token: bool = False,
    include_all_by_default: bool = True,
) -> List[str]:
    """Validate and preserve deterministic order for requested silo/test target names."""
    available_set = set(available)
    if allow_all_token:
        available_set.add(ALL_TEST_TARGET)

    if not requested:
        result = sorted(available)
        if allow_all_token and include_all_by_default:
            result.append(ALL_TEST_TARGET)
        return result

    unknown = [name for name in requested if name not in available_set]
    if unknown:
        raise ValueError(
            f"Unknown {kind}: {unknown}. Available: {sorted(available_set)}"
        )

    seen = set()
    ordered: List[str] = []
    for name in requested:
        if name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered


def write_silo_train_csvs(
    train_merged_path: str,
    metadata_dir: str,
    selected_silos: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Write ``train_<design_name>.csv`` for each selected silo from ``train_merged.csv``."""
    grouped = discover_designs(train_merged_path)
    chosen = select_names(list(grouped.keys()), selected_silos, kind="training silo(s)")

    os.makedirs(metadata_dir, exist_ok=True)
    counts: Dict[str, int] = {}
    for design in chosen:
        rows = grouped[design]
        out_path = osp.join(metadata_dir, f"train_{design}.csv")
        with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
            for row in rows:
                fout.write(f"{row}\n")
        counts[design] = len(rows)
    return counts


def write_node_train_csvs(
    train_merged_path: str,
    metadata_dir: str,
    selected_nodes: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Write ``train_<node>.csv`` for each selected node type from ``train_merged.csv``."""
    grouped = discover_nodes(train_merged_path)
    chosen = select_names(list(grouped.keys()), selected_nodes, kind="training node(s)")

    os.makedirs(metadata_dir, exist_ok=True)
    counts: Dict[str, int] = {}
    for node in chosen:
        rows = grouped[node]
        out_path = osp.join(metadata_dir, f"train_{node}.csv")
        with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
            for row in rows:
                fout.write(f"{row}\n")
        counts[node] = len(rows)
    return counts


def write_node_test_csvs(
    test_merged_path: str,
    metadata_dir: str,
    selected_targets: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Write ``test_<node>.csv`` for each selected non-ALL node target from ``test_merged.csv``."""
    grouped = discover_nodes(test_merged_path)
    chosen = select_names(
        list(grouped.keys()),
        selected_targets,
        kind="test node target(s)",
        allow_all_token=True,
    )

    counts: Dict[str, int] = {}
    node_targets = [target for target in chosen if target != ALL_TEST_TARGET]
    if not node_targets:
        return counts

    os.makedirs(metadata_dir, exist_ok=True)
    for node in node_targets:
        rows = grouped[node]
        out_path = osp.join(metadata_dir, f"test_{node}.csv")
        with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
            for row in rows:
                fout.write(f"{row}\n")
        counts[node] = len(rows)
    return counts


def _render_yaml_metrics(metrics: Sequence[str]) -> List[str]:
    lines = ["eval_metric:"]
    for metric in metrics:
        lines.append(f"- {_format_yaml_scalar(metric)}")
    return lines


def render_train_yaml(design_name: str, cfg: SiloedConfig) -> str:
    """Render Hydra training YAML matching DRC_TRAIN_MERGED_BS_GN.yaml for one silo."""
    lines = [
        f"gpu: {_format_yaml_scalar(cfg.gpu)}",
        f"dataroot: {_format_yaml_scalar(cfg.dataroot)}",
        f"save_path: {_format_yaml_scalar(cfg.silo_run_rel(design_name))}",
        f"max_iters: {_format_yaml_scalar(cfg.max_iters)}",
        f"ann_file_train: {_format_yaml_scalar(cfg.silo_train_csv_rel(design_name))}",
        f"model_type: {_format_yaml_scalar(cfg.model_type)}",
        f"batch_size: {_format_yaml_scalar(cfg.batch_size)}",
        f"in_channels: {_format_yaml_scalar(cfg.in_channels)}",
        f"out_channels: {_format_yaml_scalar(cfg.out_channels)}",
        f"lr: {_format_yaml_scalar(cfg.lr)}",
        f"weight_decay: {_format_yaml_scalar(cfg.weight_decay)}",
        f"loss_type: {_format_yaml_scalar(cfg.loss_type)}",
        f"biased_loss_s: {_format_yaml_scalar(cfg.biased_loss_s)}",
        f"biased_loss_b: {_format_yaml_scalar(cfg.biased_loss_b)}",
        f"threshold: {_format_yaml_scalar(cfg.threshold)}",
        *_render_yaml_metrics(cfg.eval_metric),
        f"save_freq: {_format_yaml_scalar(cfg.save_freq)}",
        f"ann_file_test: {_format_yaml_scalar(cfg.test_merged_csv)}",
        f"plot_roc: {_format_yaml_scalar(cfg.plot_roc)}",
        f"seed: {_format_yaml_scalar(cfg.seed)}",
    ]
    return "\n".join(lines) + "\n"


def render_test_yaml(
    design_name: str,
    cfg: SiloedConfig,
    checkpoint_iter: Optional[int] = None,
) -> str:
    """Render Hydra testing YAML for one trained silo checkpoint."""
    ckpt_iter = cfg.max_iters if checkpoint_iter is None else checkpoint_iter
    lines = [
        f"gpu: {_format_yaml_scalar(cfg.gpu)}",
        f"dataroot: {_format_yaml_scalar(cfg.dataroot)}",
        f"save_path: {_format_yaml_scalar(cfg.silo_eval_base_rel(design_name))}",
        f"max_iters: {_format_yaml_scalar(cfg.max_iters)}",
        f"ann_file_train: {_format_yaml_scalar(cfg.silo_train_csv_rel(design_name))}",
        f"model_type: {_format_yaml_scalar(cfg.model_type)}",
        f"batch_size: {_format_yaml_scalar(cfg.batch_size)}",
        f"in_channels: {_format_yaml_scalar(cfg.in_channels)}",
        f"out_channels: {_format_yaml_scalar(cfg.out_channels)}",
        f"lr: {_format_yaml_scalar(cfg.lr)}",
        f"weight_decay: {_format_yaml_scalar(cfg.weight_decay)}",
        f"loss_type: {_format_yaml_scalar(cfg.loss_type)}",
        f"biased_loss_s: {_format_yaml_scalar(cfg.biased_loss_s)}",
        f"biased_loss_b: {_format_yaml_scalar(cfg.biased_loss_b)}",
        f"threshold: {_format_yaml_scalar(cfg.threshold)}",
        *_render_yaml_metrics(cfg.eval_metric),
        f"save_freq: {_format_yaml_scalar(cfg.save_freq)}",
        f"ann_file_test: {_format_yaml_scalar(cfg.test_merged_csv)}",
        f"plot_roc: {_format_yaml_scalar(cfg.plot_roc)}",
        f"seed: {_format_yaml_scalar(cfg.seed)}",
        f"pretrained: {_format_yaml_scalar(cfg.silo_checkpoint_rel(design_name, ckpt_iter))}",
    ]
    return "\n".join(lines) + "\n"


def write_silo_configs(
    designs: Sequence[str],
    cfg: SiloedConfig,
    checkpoint_iter: Optional[int] = None,
    write_train: bool = True,
    write_test: bool = True,
    overwrite: bool = True,
) -> Dict[str, Dict[str, str]]:
    """Write train and/or test Hydra YAML config files for each silo."""
    if write_train:
        os.makedirs(cfg.train_config_abs_dir, exist_ok=True)
    if write_test:
        os.makedirs(cfg.test_config_abs_dir, exist_ok=True)

    written: Dict[str, Dict[str, str]] = {}
    for design in designs:
        entry: Dict[str, str] = {}
        if write_train:
            train_path = cfg.train_config_abs_path(design)
            if overwrite or not osp.exists(train_path):
                with open(train_path, "w", encoding="utf-8", newline="\n") as fout:
                    fout.write(render_train_yaml(design, cfg))
            entry["train"] = train_path

        if write_test:
            test_path = cfg.test_config_abs_path(design)
            if overwrite or not osp.exists(test_path):
                with open(test_path, "w", encoding="utf-8", newline="\n") as fout:
                    fout.write(render_test_yaml(design, cfg, checkpoint_iter=checkpoint_iter))
            entry["test"] = test_path

        written[design] = entry
    return written


def build_train_command(python_bin: str, design_name: str, cfg: SiloedConfig) -> List[str]:
    """Build subprocess command to train one silo with drc_prediction/train.py."""
    return [
        python_bin,
        "train.py",
        f"--config-path={cfg.train_config_rel_dir}",
        f"--config-name={cfg.train_config_name(design_name)}",
        f"hydra.run.dir={cfg.hydra_train_rel_dir(design_name)}",
    ]


def build_test_command(
    python_bin: str,
    train_design: str,
    eval_target: str,
    cfg: SiloedConfig,
) -> List[str]:
    """Build subprocess command to test one silo on a specific design or ALL."""
    cmd = [python_bin, "test.py"]
    if eval_target != ALL_TEST_TARGET:
        cmd.extend(["--specific-design", eval_target])

    cmd.extend(
        [
            f"--config-path={cfg.test_config_rel_dir}",
            f"--config-name={cfg.test_config_name(train_design)}",
            f"hydra.run.dir={cfg.hydra_test_rel_dir(train_design, eval_target)}",
        ]
    )
    if eval_target == ALL_TEST_TARGET:
        # Route ALL into a sibling directory so rglob("*.npy") never overlaps per-design folders.
        cmd.append(f"save_path={cfg.silo_eval_target_rel(train_design, ALL_TEST_TARGET)}")
    return cmd


def build_node_test_command(
    python_bin: str,
    train_node: str,
    eval_target: str,
    cfg: SiloedConfig,
) -> List[str]:
    """Build subprocess command to test one node silo on a specific node (N14/N28) or ALL."""
    cmd = [
        python_bin,
        "test.py",
        f"--config-path={cfg.test_config_rel_dir}",
        f"--config-name={cfg.test_config_name(train_node)}",
        f"hydra.run.dir={cfg.hydra_test_rel_dir(train_node, eval_target)}",
        f"save_path={cfg.silo_eval_target_rel(train_node, eval_target)}",
    ]
    if eval_target != ALL_TEST_TARGET:
        cmd.append(f"ann_file_test={cfg.silo_test_csv_rel(eval_target)}")
    return cmd


def run_logged_subprocess(cmd: Sequence[str], cwd: str, log_path: str) -> Tuple[int, str]:
    """Run a subprocess, streaming combined stdout/stderr to terminal and log_path."""
    log_dir = osp.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    output_lines: List[str] = []
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"$ {' '.join(cmd)}\n")
        log_file.write(f"# cwd: {cwd}\n\n")
        log_file.flush()

        proc = subprocess.Popen(
            list(cmd),
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
            output_lines.append(line)
        proc.wait()
        log_file.write(f"\n# exit_code: {proc.returncode}\n")

    return proc.returncode, "".join(output_lines)


def parse_test_stdout(output_text: str) -> Dict[str, Optional[float]]:
    """Parse printed metrics from drc_prediction/test.py stdout."""
    return {
        "nrms": _last_match_float(_NRMS_RE, output_text),
        "ssim": _last_match_float(_SSIM_RE, output_text),
        "roc_auc": _last_match_float(_ROC_AUC_RE, output_text),
        "accuracy": _last_match_float(_ACC_RE, output_text),
        "precision": _last_match_float(_PREC_RE, output_text),
    }


def compute_metrics_from_roc_prc_csv(csv_path: str) -> Dict[str, Optional[float]]:
    """Compute Accuracy, Precision, Recall, F1, and fallback ROC-AUC from roc_prc.csv.

    Follows the exact row-filtering and summation convention used in
    ``drc_prediction/test.py`` and ``drc_prediction/sweep_seed_results.ipynb``.
    """
    total_tn = 0
    total_fp = 0
    total_fn = 0
    total_tp = 0
    valid_rows = 0

    # Preserve per-threshold sums/counts for fallback ROC-AUC matching utils/metrics.py.
    per_thr: Dict[str, List[float]] = {}

    with open(csv_path, "r", encoding="utf-8") as fin:
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 6:
                continue
            thr_str = parts[0].strip()
            try:
                tn = int(parts[2])
                fp = int(parts[3])
                fn = int(parts[4])
                tp = int(parts[5])
            except ValueError:
                continue

            if (fp == 0 and tn == 0) or (tp == 0 and fn == 0) or (tp == 0 and fp == 0):
                continue

            pos = tp + fn
            neg = fp + tn
            if pos <= 0 or neg <= 0:
                continue

            total_tn += tn
            total_fp += fp
            total_fn += fn
            total_tp += tp
            valid_rows += 1

            acc = per_thr.get(thr_str)
            if acc is None:
                acc = [0.0, 0.0, 0.0]  # tpr_sum, fpr_sum, count
                per_thr[thr_str] = acc
            acc[0] += tp / pos
            acc[1] += fp / neg
            acc[2] += 1.0

    total = total_tp + total_tn + total_fp + total_fn
    accuracy = (total_tp + total_tn) / total if total > 0 else None
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else None
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else None
    if precision is not None and recall is not None:
        denom = precision + recall
        f1: Optional[float] = (2.0 * precision * recall / denom) if denom > 0 else 0.0
    else:
        f1 = None

    roc_auc_fallback: Optional[float] = None
    if per_thr:
        tpr_means = [vals[0] / vals[2] for vals in per_thr.values()]
        fpr_means = [vals[1] / vals[2] for vals in per_thr.values()]

        # Match utils/metrics.py::get_sorted_list exactly.
        fpr_dedup: List[float] = []
        tpr_dedup: List[float] = []
        seen_fpr = set()
        for fpr_val, tpr_val in zip(fpr_means, tpr_means):
            if fpr_val not in seen_fpr:
                seen_fpr.add(fpr_val)
                fpr_dedup.append(fpr_val)
                tpr_dedup.append(tpr_val)

        fpr_dedup.reverse()
        tpr_dedup.reverse()
        pairs = sorted(zip(fpr_dedup, tpr_dedup))
        fpr_sorted = [p[0] for p in pairs] + [1.0]
        tpr_sorted = [p[1] for p in pairs] + [1.0]

        area = 0.0
        for i in range(len(tpr_sorted) - 1):
            area += (tpr_sorted[i] + tpr_sorted[i + 1]) * (fpr_sorted[i + 1] - fpr_sorted[i]) / 2.0
        roc_auc_fallback = area

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc_fallback": roc_auc_fallback,
        "valid_rows": valid_rows,
    }


def cleanup_test_predictions(eval_target_abs_dir: str) -> bool:
    """Delete intermediate ``test_result/`` (*.npy predictions) if it exists."""
    pred_dir = osp.join(eval_target_abs_dir, "test_result")
    if osp.isdir(pred_dir):
        shutil.rmtree(pred_dir)
        return True
    return False


def build_result_record(
    train_design: str,
    eval_target: str,
    checkpoint_iter: int,
    stdout_metrics: Dict[str, Optional[float]],
    csv_metrics: Optional[Dict[str, Optional[float]]],
    returncode: Optional[int],
    roc_prc_exists: bool,
    key_columns: Tuple[str, str] = ("train_silo", "test_design"),
) -> Dict[str, object]:
    """Combine stdout metrics and roc_prc.csv metrics into a result table record."""
    nrms = stdout_metrics.get("nrms")
    ssim = stdout_metrics.get("ssim")
    roc_auc = stdout_metrics.get("roc_auc")

    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc_fallback: Optional[float] = None

    if csv_metrics is not None:
        accuracy = csv_metrics.get("accuracy")
        precision = csv_metrics.get("precision")
        recall = csv_metrics.get("recall")
        f1 = csv_metrics.get("f1")
        roc_auc_fallback = csv_metrics.get("roc_auc_fallback")

    if roc_auc is None:
        roc_auc = roc_auc_fallback

    if returncode == 0 and roc_prc_exists:
        status = "ok"
    elif (
        roc_prc_exists
        and nrms is not None
        and ssim is not None
        and (returncode is None or returncode != 0)
    ):
        status = "partial_roc_fallback"
    elif returncode is None and roc_prc_exists:
        status = "ok"
    elif returncode is None:
        status = "missing_artifacts"
    else:
        status = f"error_rc_{returncode}"

    return {
        key_columns[0]: train_design,
        key_columns[1]: eval_target,
        "accuracy": accuracy,
        "f1": f1,
        "roc_auc": roc_auc,
        "nrms": nrms,
        "ssim": ssim,
        "precision": precision,
        "recall": recall,
        "checkpoint": f"model_iters_{checkpoint_iter}.pth",
        "status": status,
    }


def evaluate_silo_on_target(
    python_bin: str,
    train_design: str,
    eval_target: str,
    cfg: SiloedConfig,
    checkpoint_iter: int,
    keep_preds: bool = False,
    dry_run: bool = False,
    command_builder=None,
    key_columns: Tuple[str, str] = ("train_silo", "test_design"),
) -> Dict[str, object]:
    """Run test.py for one (train_silo, eval_target) pair, parse metrics, and clean up .npy files."""
    builder = build_test_command if command_builder is None else command_builder
    cmd = builder(python_bin, train_design, eval_target, cfg)
    eval_dir = cfg.silo_eval_target_abs(train_design, eval_target)
    roc_prc_path = osp.join(eval_dir, "roc_prc.csv")
    log_path = cfg.test_log_abs_path(train_design, eval_target)

    if dry_run:
        print(f"[DRY-RUN][TEST] {train_design} -> {eval_target}: {' '.join(cmd)}")
        return {
            key_columns[0]: train_design,
            key_columns[1]: eval_target,
            "accuracy": None,
            "f1": None,
            "roc_auc": None,
            "nrms": None,
            "ssim": None,
            "precision": None,
            "recall": None,
            "checkpoint": f"model_iters_{checkpoint_iter}.pth",
            "status": "dry_run",
        }

    print(f"\n==> Testing silo '{train_design}' on '{eval_target}'")
    print(f"    cmd: {' '.join(cmd)}")
    print(f"    log: {log_path}")
    rc, output_text = run_logged_subprocess(cmd, cwd=DRC_PREDICTION_DIR, log_path=log_path)

    stdout_metrics = parse_test_stdout(output_text)
    roc_prc_exists = osp.isfile(roc_prc_path)
    csv_metrics = compute_metrics_from_roc_prc_csv(roc_prc_path) if roc_prc_exists else None

    record = build_result_record(
        train_design=train_design,
        eval_target=eval_target,
        checkpoint_iter=checkpoint_iter,
        stdout_metrics=stdout_metrics,
        csv_metrics=csv_metrics,
        returncode=rc,
        roc_prc_exists=roc_prc_exists,
        key_columns=key_columns,
    )

    if record["status"] == "partial_roc_fallback":
        print(
            f"[WARN] test.py exited with rc={rc} for ({train_design} -> {eval_target}), "
            f"likely due to PRC spline edge case; recovered ROC-AUC via trapezoid fallback."
        )
    elif record["status"] not in COMPLETED_STATUSES:
        print(
            f"[ERROR] Test failed for ({train_design} -> {eval_target}) "
            f"with status={record['status']}. See {log_path}"
        )

    if not keep_preds and roc_prc_exists:
        removed = cleanup_test_predictions(eval_dir)
        if removed:
            print(f"    cleaned up intermediate predictions: {osp.join(eval_dir, 'test_result')}")

    return record


def recompute_target_from_artifacts(
    train_design: str,
    eval_target: str,
    cfg: SiloedConfig,
    checkpoint_iter: int,
    key_columns: Tuple[str, str] = ("train_silo", "test_design"),
) -> Dict[str, object]:
    """Rebuild one result row from existing test log and roc_prc.csv without GPU inference."""
    eval_dir = cfg.silo_eval_target_abs(train_design, eval_target)
    roc_prc_path = osp.join(eval_dir, "roc_prc.csv")
    log_path = cfg.test_log_abs_path(train_design, eval_target)

    output_text = ""
    if osp.isfile(log_path):
        with open(log_path, "r", encoding="utf-8") as fin:
            output_text = fin.read()

    stdout_metrics = parse_test_stdout(output_text)
    roc_prc_exists = osp.isfile(roc_prc_path)
    csv_metrics = compute_metrics_from_roc_prc_csv(roc_prc_path) if roc_prc_exists else None

    return build_result_record(
        train_design=train_design,
        eval_target=eval_target,
        checkpoint_iter=checkpoint_iter,
        stdout_metrics=stdout_metrics,
        csv_metrics=csv_metrics,
        returncode=None,
        roc_prc_exists=roc_prc_exists,
        key_columns=key_columns,
    )


def _format_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.6f}"
    return str(value)


def load_results_csv(
    csv_path: str,
    columns: Sequence[str] = RESULT_COLUMNS,
) -> Dict[Tuple[str, str], Dict[str, str]]:
    """Load an existing results CSV keyed by (columns[0], columns[1])."""
    records: Dict[Tuple[str, str], Dict[str, str]] = {}
    if not osp.isfile(csv_path):
        return records

    key0, key1 = columns[0], columns[1]
    with open(csv_path, "r", encoding="utf-8", newline="") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            val0 = (row.get(key0) or "").strip()
            val1 = (row.get(key1) or "").strip()
            if not val0 or not val1:
                continue
            records[(val0, val1)] = {col: row.get(col, "") for col in columns}
    return records


def upsert_result_row(
    csv_path: str,
    row: Dict[str, object],
    columns: Sequence[str] = RESULT_COLUMNS,
) -> None:
    """Atomically insert/update one (columns[0], columns[1]) row in the results CSV."""
    key0, key1 = columns[0], columns[1]
    records = load_results_csv(csv_path, columns=columns)
    key = (str(row[key0]), str(row[key1]))
    records[key] = {col: _format_cell(row.get(col)) for col in columns}

    sorted_keys = sorted(
        records.keys(),
        key=lambda k: (k[0], k[1] == ALL_TEST_TARGET, k[1]),
    )

    out_dir = osp.dirname(osp.abspath(csv_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".siloed_results_", suffix=".csv", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=list(columns))
            writer.writeheader()
            for k in sorted_keys:
                writer.writerow(records[k])
        os.replace(tmp_path, csv_path)
    except Exception:
        if osp.exists(tmp_path):
            os.unlink(tmp_path)
        raise
