#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Build one thin unsupported-operator catalog from onnx-tensorrt operators.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from isaac_deploy_trt_plugin.platform_catalog import (
    DEFAULT_OPERATORS_MD_URL,
    load_operators_md,
    normalize_release_tag,
    parse_operators_md,
    sort_release_tags,
)

__all__ = [
    "DEFAULT_OPERATORS_MD_URL",
    "build_catalog",
    "parse_operators_md",
    "write_catalog",
]


def build_catalog(
    *,
    operators_md: Optional[str] = None,
    operators_url: str = DEFAULT_OPERATORS_MD_URL,
    releases: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Return ``{supported_releases, operators_md, onnx_unsupported}``.

    The operator table is platform independent. Releases are recorded as given;
    they do not change the table because operators.md is not versioned per tag.
    """
    doc = load_operators_md(path=operators_md, url=operators_url)
    tags = sort_release_tags(releases or [])
    if not tags and doc.tensorrt_version != "unknown":
        tags = [normalize_release_tag(doc.tensorrt_version)]
    return {
        "supported_releases": tags,
        "operators_md": {
            "tensorrt_version": doc.tensorrt_version,
            "opset_min": doc.opset_min,
            "opset_max": doc.opset_max,
            "source": doc.source,
        },
        "onnx_unsupported": sorted(op.name for op in doc.ops if not op.supported),
    }


def write_catalog(catalog: Dict[str, object], output: Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return output
