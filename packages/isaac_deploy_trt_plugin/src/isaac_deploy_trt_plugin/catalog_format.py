#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Read thin catalog files in both layouts.

Combined (checked-in) layout: one file per TensorRT release holds every
platform. The shared ``onnx_unsupported`` list applies to each platform, and a
platform gets its own list only when it differs::

    {
      "cuda": "13.2",
      "supported_releases": ["v11.0", "v11.1", "v11.2"],
      "onnx_unsupported": ["AffineGrid", "..."],
      "platforms": {
        "x86":  {"tensorrt": "..."},
        "orin": {"tensorrt": "...", "onnx_unsupported": ["..."]}
      }
    }

Per-platform layout (older output, and ``--catalog`` inputs): one file per
platform with ``platform`` and ``onnx_unsupported`` at the top level.

This module has no package imports, so every catalog reader can use it.
"""

from __future__ import annotations

from typing import Dict, List, Optional


def is_combined(payload: Dict[str, object]) -> bool:
    """Whether ``payload`` is the combined one-file-per-release layout."""
    return isinstance(payload.get("platforms"), dict)


def platform_names(payload: Dict[str, object]) -> List[str]:
    if is_combined(payload):
        return list(payload["platforms"])  # type: ignore[index]
    platform = payload.get("platform")
    return [str(platform)] if platform else []


def platform_view(
    payload: Dict[str, object],
    platform: Optional[str] = None,
) -> Dict[str, object]:
    """Return one platform as a flat catalog dict.

    The result has ``cuda``, ``platform``, ``tensorrt``, ``supported_releases``
    and ``onnx_unsupported``, the same keys as a per-platform file.

    ``platform=None`` picks the only platform in a per-platform file, or
    ``x86`` in a combined file.
    """
    if not is_combined(payload):
        view = dict(payload)
        if platform is not None and view.get("platform") not in (None, platform):
            raise KeyError(
                f"catalog is for platform {view.get('platform')!r}, not {platform!r}"
            )
        return view

    platforms: Dict[str, object] = payload["platforms"]  # type: ignore[assignment]
    name = platform or "x86"
    if name not in platforms:
        raise KeyError(
            f"No platform {name!r} in catalog (have {', '.join(sorted(platforms))})"
        )
    entry = platforms[name] or {}
    names = entry.get("onnx_unsupported", payload.get("onnx_unsupported"))
    if names is None:
        raise ValueError(f"Catalog has no onnx_unsupported list for {name!r}")
    return {
        "cuda": payload.get("cuda"),
        "platform": name,
        "tensorrt": entry.get("tensorrt"),
        "supported_releases": list(payload.get("supported_releases") or []),
        "onnx_unsupported": list(names),
    }


def expand_catalog(payload: Dict[str, object]) -> List[Dict[str, object]]:
    """Every platform in ``payload`` as a flat catalog dict."""
    return [platform_view(payload, name) for name in platform_names(payload)]


def build_combined(catalogs: List[Dict[str, object]]) -> Dict[str, object]:
    """Combine per-platform catalogs into one release-level catalog.

    The shared list is the one most platforms agree on. Ties go to the first
    platform in ``catalogs``. Only platforms that differ from it keep their own
    ``onnx_unsupported``.
    """
    if not catalogs:
        raise ValueError("no platform catalogs to combine")
    first = catalogs[0]
    lists: Dict[str, tuple] = {}
    for catalog in catalogs:
        lists[str(catalog["platform"])] = tuple(catalog["onnx_unsupported"])

    counts: Dict[tuple, int] = {}
    for names in lists.values():
        counts[names] = counts.get(names, 0) + 1
    shared = max(counts, key=lambda names: (counts[names], -_first_index(names, lists)))

    platforms: Dict[str, object] = {}
    for catalog in catalogs:
        name = str(catalog["platform"])
        entry: Dict[str, object] = {"tensorrt": catalog.get("tensorrt")}
        if lists[name] != shared:
            entry["onnx_unsupported"] = list(lists[name])
        platforms[name] = entry

    return {
        "cuda": first.get("cuda"),
        "supported_releases": list(first.get("supported_releases") or []),
        "onnx_unsupported": list(shared),
        "platforms": platforms,
    }


def _first_index(names: tuple, lists: Dict[str, tuple]) -> int:
    for index, value in enumerate(lists.values()):
        if value == names:
            return index
    return len(lists)
