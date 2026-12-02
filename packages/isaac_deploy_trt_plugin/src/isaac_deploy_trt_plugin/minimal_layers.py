#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""ONNX operators that any checked-in TensorRT catalog marks unsupported.

The minimal catalog is the default when no TensorRT release is requested. An
operator is unsupported there if at least one release and platform lists it,
so a model that passes is safe on every checked-in target.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from isaac_deploy_trt_plugin.catalog_format import expand_catalog
from isaac_deploy_trt_plugin.catalog_paths import catalog_root

_CATALOG_ROOT = catalog_root()


def _release_sort_key(tag: str) -> tuple:
    parts = []
    for piece in tag.lstrip("vV").replace("-", ".").split("."):
        parts.append(int(piece) if piece.isdigit() else 0)
    return tuple(parts)


def catalog_layer_files(root: Path | None = None) -> List[Path]:
    """Return every platform catalog JSON under ``tensorrt_catalogs``."""
    base = root or _CATALOG_ROOT
    return sorted(base.glob("*/tensorrt_layers_*.json"))


def minimal_catalog_path() -> Path:
    """Checked-in minimal catalog used when no TensorRT version is requested."""
    return _CATALOG_ROOT / "minimal" / "tensorrt_layers.json"


def minimal_unsupported_ops(root: Path | None = None) -> Dict[str, object]:
    """Union the unsupported ONNX operators across every release and platform."""
    files = catalog_layer_files(root)
    if not files:
        raise FileNotFoundError(f"No TensorRT catalogs under {root or _CATALOG_ROOT}")

    # Each release file holds several platforms; the union covers all of them.
    catalogs = [
        view
        for path in files
        for view in expand_catalog(json.loads(path.read_text(encoding="utf-8")))
    ]
    unsupported = set()
    for view in catalogs:
        names = view.get("onnx_unsupported")
        if names is None:
            raise ValueError("Catalog has no onnx_unsupported list")
        unsupported.update(names)

    releases = sorted({
        release
        for payload in catalogs
        for release in (payload.get("supported_releases") or [])
    }, key=_release_sort_key)
    platforms = sorted({
        str(payload.get("platform"))
        for payload in catalogs
        if payload.get("platform")
    })
    # Imported here: tensorrt_onnx_ops imports this module at load time.
    from isaac_deploy_trt_plugin.tensorrt_onnx_ops import is_plugin_replaceable

    names = sorted(unsupported)
    return {
        "kind": "minimal_unsupported_ops",
        "rule": "onnx_unsupported is the union across every tensorrt_catalogs file",
        "releases": releases,
        "platforms": platforms,
        "catalog_count": len(catalogs),
        "onnx_unsupported": names,
        # Subset a TensorRT plugin node can replace (tensor inputs and outputs).
        "plugin_replaceable": [name for name in names if is_plugin_replaceable(name)],
        # Subset that cannot be replaced: sequence, optional and string ops.
        "plugin_blocked": [name for name in names if not is_plugin_replaceable(name)],
    }


def format_minimal_layers(report: Dict[str, object]) -> str:
    """Render the minimal unsupported-op set as plain text."""
    names = report["onnx_unsupported"]
    replaceable = report.get("plugin_replaceable", [])
    blocked = report.get("plugin_blocked", [])
    lines = [
        f"Minimal unsupported ONNX operators: {len(names)}",
        f"releases: {', '.join(report['releases'])}",
        f"platforms: {', '.join(report['platforms'])}",
        f"catalogs: {report['catalog_count']}",
        "",
        f"Replaceable with a plugin node ({len(replaceable)}):",
    ]
    lines.extend(f"  {name}\t{name}_TRT" for name in replaceable)
    lines.append("")
    lines.append(f"Not replaceable, tensor I/O only ({len(blocked)}):")
    lines.extend(f"  {name}" for name in blocked)
    return "\n".join(lines)
