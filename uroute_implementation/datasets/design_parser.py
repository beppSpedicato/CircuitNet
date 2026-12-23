"""Pure-stdlib design-name and technology-node parser for CircuitNet samples.

Supported filename conventions (applied to the filename stem without extension):
  - N14-style: ``<design-name>_<other_stuff>`` (separator ``_``, internal ``-``)
  - N28-style: ``<id>-<design-name>-<macro_count>-<other_stuff>``
    where ``id`` is 1-5 digits and ``macro_count`` is a single digit.
"""

import os.path as osp
import re

_N28_DESIGN_RE = re.compile(r"^\d{1,5}-(?P<design>.+?)-\d(?:-|$)")


def extract_design_name(file_path: str) -> str:
    """Extract the design name from a CircuitNet sample path or filename.

    Raises:
        ValueError: If the filename stem does not match either N14 or N28 format.
    """
    stem = osp.splitext(osp.basename(file_path))[0]
    if "_" in stem:
        design = stem.split("_", 1)[0]
        if not design:
            raise ValueError(f"Empty design name parsed from path: {file_path!r}")
        return design
    match = _N28_DESIGN_RE.match(stem)
    if match:
        return match.group("design")
    raise ValueError(
        f"Could not extract design name from path: {file_path!r} (stem={stem!r})"
    )


def extract_tech_node(file_path: str) -> str:
    """Return 'N14' for underscore-separated N14 names and 'N28' otherwise."""
    stem = osp.splitext(osp.basename(file_path))[0]
    if "_" in stem:
        return "N14"
    if _N28_DESIGN_RE.match(stem):
        return "N28"
    raise ValueError(
        f"Could not determine technology node from path: {file_path!r} (stem={stem!r})"
    )
