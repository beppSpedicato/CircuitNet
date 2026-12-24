#!/usr/bin/env python3
"""Translate CircuitNet/drc_prediction RouteNet-style CSVs into FedCircuitNet metadata CSVs.

Reads two-column headerless annotation CSVs (``feature/<stem>.npy,label/<stem>.npy``),
auto-detects N14 vs N28 per row from the filename stem, and outputs CSVs with the
reduced unified schema:

    filename,design_name,clock,utilization

Conversions:
  - N14 (``<design>_freq_<MHz>_mp_<mp>_fpu_<util>_fpa_<ar>_p_<pm>_fi_<fi>``):
      * ``clock``:       ``1000 / freq_mhz`` (converted from MHz to ns)
      * ``utilization``: ``util / 100`` (rate in [0, 1]; pass ``--raw-n14-utilization`` to keep %)
  - N28 (``<id>-<design>-<macros>-c<clk>-u<util>-m<mp>-p<pm>-f<fi>``):
      * ``clock``:       ``clk`` (already in ns)
      * ``utilization``: ``util`` (already a rate in [0, 1])

Pure Python stdlib — no third-party dependencies required.
"""

import argparse
import csv
import os
import os.path as osp
import re
import sys
from typing import List, Tuple

OUTPUT_HEADER = ["filename", "design_name", "clock", "utilization"]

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


def _format_number(value: float) -> str:
    """Format exact integers without '.0', otherwise compact general notation."""
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _parse_stem(
    stem: str,
    src_path: str,
    line_no: int,
    raw_n14_utilization: bool = False,
) -> Tuple[List[str], str]:
    """Parse an N14 or N28 filename stem into ``([filename, design_name, clock, utilization], node)``."""
    m14 = N14_RE.match(stem)
    if m14:
        freq_mhz = float(m14.group("freq_mhz"))
        if freq_mhz <= 0.0:
            raise ValueError(
                f"Non-positive freq_mhz={freq_mhz} in {src_path!r} line {line_no} ({stem!r})"
            )
        clock_ns = 1000.0 / freq_mhz
        util_val = float(m14.group("utilization"))
        if not raw_n14_utilization:
            util_val /= 100.0
        row = [
            stem,
            m14.group("design_name"),
            _format_number(clock_ns),
            _format_number(util_val),
        ]
        return row, "N14"

    m28 = N28_RE.match(stem)
    if m28:
        clock_ns = float(m28.group("clock"))
        util_val = float(m28.group("utilization"))
        row = [
            stem,
            m28.group("design_name"),
            _format_number(clock_ns),
            _format_number(util_val),
        ]
        return row, "N28"

    raise ValueError(
        f"Unrecognized filename format in {src_path!r} line {line_no}: stem={stem!r}"
    )


def translate_csv(
    src_path: str,
    dst_path: str,
    raw_n14_utilization: bool = False,
) -> Tuple[int, int, int]:
    """Translate one RouteNet-style CSV file into a FedCircuitNet metadata CSV."""
    rows: List[List[str]] = []
    n14_count = 0
    n28_count = 0

    with open(src_path, "r", encoding="utf-8") as fin:
        for line_no, raw in enumerate(fin, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 2:
                raise ValueError(
                    f"Malformed row in {src_path!r} line {line_no}: "
                    f"expected 2 comma-separated paths, got {len(parts)} ({line!r})"
                )
            feat_path, lab_path = parts[0].strip(), parts[1].strip()
            feat_stem = osp.splitext(osp.basename(feat_path))[0]
            lab_stem = osp.splitext(osp.basename(lab_path))[0]
            if feat_stem != lab_stem:
                raise ValueError(
                    f"Feature/label stem mismatch in {src_path!r} line {line_no}: "
                    f"{feat_stem!r} != {lab_stem!r}"
                )

            row, node = _parse_stem(
                feat_stem,
                src_path=src_path,
                line_no=line_no,
                raw_n14_utilization=raw_n14_utilization,
            )
            rows.append(row)
            if node == "N14":
                n14_count += 1
            else:
                n28_count += 1

    dst_dir = osp.dirname(dst_path)
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)

    with open(dst_path, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(OUTPUT_HEADER)
        writer.writerows(rows)

    return len(rows), n14_count, n28_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert CircuitNet/drc_prediction RouteNet-style CSV file(s) into "
            "FedCircuitNet metadata CSV file(s) with columns: "
            "filename,design_name,clock,utilization."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to a single RouteNet-style CSV file or a directory of *.csv files (non-recursive).",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help=(
            "Output CSV file path (when --input is a file; if an existing directory, "
            "writes <output>/<basename(input)>) or output directory (when --input is a directory)."
        ),
    )
    parser.add_argument(
        "--raw-n14-utilization",
        action="store_true",
        default=False,
        help="Keep N14 utilization in percent (50..75) instead of dividing by 100 to match N28 [0, 1].",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = args.input
    dst = args.output

    if not osp.exists(src):
        print(f"Error: input path does not exist: {src}", file=sys.stderr)
        sys.exit(1)

    jobs: List[Tuple[str, str]] = []
    if osp.isfile(src):
        if osp.isdir(dst):
            jobs.append((src, osp.join(dst, osp.basename(src))))
        else:
            jobs.append((src, dst))
    elif osp.isdir(src):
        csv_names = sorted(
            name
            for name in os.listdir(src)
            if name.endswith(".csv") and osp.isfile(osp.join(src, name))
        )
        if not csv_names:
            print(f"Error: no top-level *.csv files found in {src}", file=sys.stderr)
            sys.exit(1)
        os.makedirs(dst, exist_ok=True)
        for name in csv_names:
            jobs.append((osp.join(src, name), osp.join(dst, name)))
    else:
        print(f"Error: input path is neither a file nor a directory: {src}", file=sys.stderr)
        sys.exit(1)

    for src_path, dst_path in jobs:
        total, n14, n28 = translate_csv(
            src_path, dst_path, raw_n14_utilization=args.raw_n14_utilization
        )
        print(
            f"{osp.basename(src_path)}: {total} rows (N14={n14}, N28={n28}) -> {dst_path}"
        )


if __name__ == "__main__":
    main()
