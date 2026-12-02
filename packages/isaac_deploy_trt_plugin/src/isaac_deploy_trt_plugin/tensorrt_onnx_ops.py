#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Thin TensorRT ONNX unsupported-operator catalogs.

A catalog lists only the ONNX operators the TensorRT parser does not support
(``onnx_unsupported``). Any other operator counts as supported. There is no
baked-in operator table: every lookup reads ``tensorrt_catalogs``.

A release catalog holds every platform in one file (see ``catalog_format``).

Kept free of ``onnx`` imports so it runs without the ONNX package installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Tuple

from isaac_deploy_trt_plugin.catalog_format import platform_view
from isaac_deploy_trt_plugin.catalog_paths import catalog_root
from isaac_deploy_trt_plugin.minimal_layers import minimal_catalog_path

_CATALOG_ROOT = catalog_root()

# TensorRT release used when a platform or CUDA version is given without one.
TENSORRT_ONNX_DEFAULT_VERSION = "11.2"

# Platform used when a release is requested without one (matches the CLI default).
DEFAULT_PLATFORM = "x86"

# Operators whose inputs or outputs are not tensors. A plugin node only takes
# tensors, so these stay as detected blockers.
NON_TENSOR_OP_PREFIXES = ("Sequence", "Optional", "String")
NON_TENSOR_OPS = frozenset({"ConcatFromSequence", "SplitToSequence", "RegexFullMatch"})

DEFAULT_PLUGIN_VERSION = "1"
DEFAULT_PLUGIN_NAMESPACE = ""


def is_plugin_replaceable(op_type: str) -> bool:
    """Return whether a plugin node can stand in for ``op_type``."""
    if op_type in NON_TENSOR_OPS:
        return False
    return not op_type.startswith(NON_TENSOR_OP_PREFIXES)


def default_plugin_name(op_type: str) -> str:
    """Default plugin creator name for an unsupported ONNX operator."""
    return f"{op_type}_TRT"


def _release_tag(version: str) -> str:
    cleaned = str(version).strip()
    if cleaned[:1] in "vV" and len(cleaned) > 1 and cleaned[1].isdigit():
        return "v" + cleaned[1:]
    if cleaned[:1].isdigit():
        return "v" + cleaned
    raise ValueError(f"Invalid TensorRT version: {version!r}")


def _cuda_matches(entry: str, requested: str) -> bool:
    want = requested.strip().lower()
    have = entry.strip().lower()
    if have.endswith(".x"):
        return want == have[:-2] or want.startswith(have[:-1])
    return want == have or want.startswith(have + ".")


def _catalog_cuda(path: Path) -> str:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    cuda = catalog.get("cuda")
    return "" if cuda is None else str(cuda)


def resolve_tensorrt_catalog(
    tensorrt: str,
    *,
    platform: str = DEFAULT_PLATFORM,
    cuda: Optional[str] = None,
) -> Path:
    """Return the release catalog file for a TensorRT release.

    ``10.16`` and ``v10.16`` both resolve through ``tensorrt_catalogs/index.json``.
    A patch release such as ``10.16.1`` falls back to ``10.16`` when that
    database exists. ``platform`` must be one of the platforms in that file.
    """
    index_path = _CATALOG_ROOT / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"TensorRT catalog index not found: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    mapping = index.get("release_to_database") or {}
    tag = _release_tag(tensorrt)
    database = mapping.get(tag)
    if database is None:
        parts = tag[1:].split(".")
        if len(parts) >= 3:
            database = mapping.get("v" + ".".join(parts[:2]))
    if database is None:
        prefix = "v" + ".".join(tag[1:].split(".")[:2]) if "." in tag[1:] else tag
        matches = sorted({
            value for key, value in mapping.items()
            if key == prefix or key.startswith(prefix + ".")
        })
        if len(matches) == 1:
            database = matches[0]
        elif not matches:
            known = ", ".join(sorted(mapping))
            raise KeyError(
                f"No ONNX operator catalog for TensorRT {tensorrt!r} "
                f"(known releases: {known})"
            )
        else:
            raise KeyError(
                f"TensorRT {tensorrt!r} matches multiple catalogs {matches}. "
                "Pass a full release such as 10.16 or 11.2."
            )

    directory = _CATALOG_ROOT / str(database)
    if not directory.is_dir():
        # A single-database tree is written flat, without a per-release folder.
        directory = _CATALOG_ROOT
    files = sorted(directory.glob("tensorrt_layers_*.json"))
    if cuda:
        files = [
            path for path in files
            if _cuda_matches(_catalog_cuda(path), cuda)
        ]
    if len(files) == 1:
        path = files[0]
        # Raises KeyError with the platforms the file holds.
        platform_view(json.loads(path.read_text(encoding="utf-8")), platform)
        return path
    if not files:
        raise KeyError(f"No catalog for TensorRT {tensorrt!r} in {directory}")
    raise KeyError(
        f"Multiple catalogs for TensorRT {tensorrt!r}: "
        f"{[path.name for path in files]}. Pass --cuda to select one."
    )


def tensorrt_version_label(
    *,
    tensorrt: Optional[str] = None,
    catalog_path: Optional[str] = None,
) -> str:
    """Release label for a check or optimize run.

    Unspecified runs use the minimal catalog and return ``minimal``.
    A requested release is returned without a leading ``v``.
    """
    if tensorrt:
        text = str(tensorrt).strip()
        if text[:1] in "vV" and len(text) > 1 and text[1].isdigit():
            return text[1:]
        return text
    if catalog_path:
        parent = Path(catalog_path).parent.name
        if parent == "minimal":
            return "minimal"
        if parent[:1] in "vV" and len(parent) > 1 and parent[1].isdigit():
            return parent[1:]
    return "minimal"


def unsupported_ops_from_catalog(payload: Dict[str, object]) -> FrozenSet[str]:
    """Unsupported ONNX operator names in a catalog object.

    Reads ``onnx_unsupported``. A full ``isaac_deploy_trt`` catalog without that
    list is read through its ``onnx_operators`` ``supported`` flags.
    """
    names = payload.get("onnx_unsupported")
    if names is None:
        operators = payload.get("onnx_operators")
        if isinstance(operators, dict) and operators:
            names = [
                name
                for name, info in operators.items()
                if isinstance(info, dict) and not info.get("supported")
            ]
    if names is None:
        raise ValueError("Catalog has no onnx_unsupported list")
    return frozenset(str(name) for name in names)


def select_catalog_view(
    *,
    tensorrt: Optional[str] = None,
    cuda: Optional[str] = None,
    platform: Optional[str] = None,
    catalog: Optional[str] = None,
) -> Tuple[Dict[str, object], str]:
    """Return ``(platform catalog dict, catalog file path)``.

    With no TensorRT version and no catalog file, the minimal catalog is used:
    an operator counts as unsupported when any checked-in release and platform
    lists it. ``--platform`` and ``--cuda`` apply only together with
    ``--tensorrt``. A release without a platform uses ``x86``.
    """
    if catalog:
        path = Path(catalog).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Catalog not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return platform_view(payload, platform), str(path)

    if tensorrt is None:
        path = minimal_catalog_path()
        if not path.is_file():
            raise FileNotFoundError(f"Minimal TensorRT catalog not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload, str(path)

    path = resolve_tensorrt_catalog(tensorrt, platform=platform or DEFAULT_PLATFORM, cuda=cuda)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return platform_view(payload, platform or DEFAULT_PLATFORM), str(path)


def select_unsupported_ops(
    *,
    tensorrt: Optional[str] = None,
    cuda: Optional[str] = None,
    platform: Optional[str] = None,
    catalog: Optional[str] = None,
) -> tuple[FrozenSet[str], Optional[str]]:
    """Return ``(unsupported operator names, catalog path)``."""
    view, path = select_catalog_view(
        tensorrt=tensorrt, cuda=cuda, platform=platform, catalog=catalog
    )
    return unsupported_ops_from_catalog(view), path


def unsupported_onnx_ops(
    tensorrt: Optional[str] = None,
    *,
    cuda: Optional[str] = None,
    platform: Optional[str] = None,
) -> set[str]:
    """Return ONNX op names the selected catalog lists as unsupported."""
    ops, _path = select_unsupported_ops(
        tensorrt=tensorrt, cuda=cuda, platform=platform
    )
    return set(ops)


def _unsupported_row(name: str) -> Dict[str, object]:
    replaceable = is_plugin_replaceable(name)
    return {
        "name": name,
        "surgeon": replaceable,
        "plugin": default_plugin_name(name) if replaceable else None,
    }


def _report(
    names,
    *,
    tensorrt: Optional[str],
    cuda: Optional[str],
    platform: Optional[str],
    catalog: Optional[str],
) -> Dict[str, object]:
    return {
        "tensorrt": tensorrt,
        "cuda": cuda,
        "platform": platform,
        "catalog": catalog,
        "ops": [_unsupported_row(name) for name in sorted(names)],
    }


def unsupported_onnx_op_report(
    tensorrt: Optional[str] = None,
    *,
    cuda: Optional[str] = None,
    platform: Optional[str] = None,
) -> Dict[str, object]:
    """List ONNX operators the selected thin catalog marks unsupported.

    This is the static catalog. It does not query Triton or ONNX Runtime, and it
    does not read a model file.
    """
    view, path = select_catalog_view(
        tensorrt=tensorrt, cuda=cuda, platform=platform
    )
    return _report(
        unsupported_ops_from_catalog(view),
        tensorrt=tensorrt_version_label(tensorrt=tensorrt, catalog_path=path),
        cuda=view.get("cuda"),
        platform=view.get("platform"),
        catalog=path,
    )


def unsupported_onnx_op_report_from_catalog(
    catalog: Dict[str, object],
    platform: Optional[str] = None,
) -> Dict[str, object]:
    """Build the same report from a ``tensorrt_catalogs`` JSON object.

    ``platform`` picks one platform from a combined release catalog.
    """
    view = platform_view(catalog, platform)
    return _report(
        unsupported_ops_from_catalog(view),
        tensorrt=view.get("tensorrt") or catalog.get("tensorrt"),
        cuda=view.get("cuda"),
        platform=view.get("platform"),
        catalog=None,
    )


def load_unsupported_onnx_op_report(
    path: str,
    platform: Optional[str] = None,
) -> Dict[str, object]:
    """Load a catalog JSON and return its unsupported ONNX operators."""
    with open(path, encoding="utf-8") as handle:
        catalog = json.load(handle)
    report = unsupported_onnx_op_report_from_catalog(catalog, platform)
    report["catalog"] = path
    return report


def format_unsupported_onnx_op_report(report: Dict[str, object]) -> str:
    """Render an unsupported-op report as plain text."""
    header = f"TensorRT {report.get('tensorrt')}"
    if report.get("cuda"):
        header += f" CUDA {report['cuda']}"
    if report.get("platform"):
        header += f" ({report['platform']})"
    lines = [header]
    if report.get("catalog"):
        lines.append(f"catalog: {report['catalog']}")
    ops = report["ops"]
    lines.append(f"{len(ops)} ONNX operators marked unsupported")
    lines.append("A plugin column names the TensorRT plugin node that replaces the op.")
    for row in ops:
        parts = [row["name"]]
        if row.get("plugin"):
            parts.append(f"plugin {row['plugin']}")
        else:
            parts.append("no plugin (non-tensor operator)")
        lines.append("\t".join(parts))
    return "\n".join(lines)
