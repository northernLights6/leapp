#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Generate thin TensorRT unsupported-op catalogs for CUDA 13.2 platforms.

A catalog is one small JSON object per platform. It keeps only what detection
needs: the CUDA version, platform key, a TensorRT label, the releases it covers,
and ``onnx_unsupported``, the sorted ONNX operator names the TensorRT parser
does not support. Supported operators, dtype tables, native layer tables,
header enumerations, notes, and Markdown copies are not stored.

ONNX operator coverage comes from the public ONNX-TensorRT matrix (same parser
across platforms). A platform overlay marks an operator unsupported when every
dtype the parser lists for it is unavailable on that hardware.

This is not a live engine-build guarantee.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from isaac_deploy_trt_plugin.catalog_format import build_combined, expand_catalog

DEFAULT_OPERATORS_MD_URL = (
    "https://raw.githubusercontent.com/onnx/onnx-tensorrt/main/docs/operators.md"
)

# CUDA 13.2 is the toolkit this catalog targets. TensorRT *packages* may still
# be labeled cuda-13.3 while remaining compatible with CUDA 13.x.
TARGET_CUDA = "13.2"

TYPE_ALIASES = {
    "FLOAT32": "FP32",
    "FLOAT": "FP32",
    "FLOAT16": "FP16",
    "BFLOAT16": "BF16",
    "DOUBLE": "FP64",
}

KNOWN_DTYPES = {
    "FP32", "FP16", "BF16", "FP8", "FP4", "FP64",
    "INT8", "INT4", "INT32", "INT64", "UINT8", "BOOL", "TF32",
}

# Integer/bool network types stay available on every platform.
_ALWAYS_AVAILABLE = {"INT32", "INT64", "UINT8", "BOOL"}

_DGX_PRECISIONS = [
    "FP32", "TF32", "FP16", "BF16", "FP8", "FP4", "INT8", "INT4",
    "INT32", "INT64", "UINT8", "BOOL", "FP64",
]
_JETSON_PRECISIONS = [
    "FP32", "TF32", "FP16", "BF16", "FP8", "FP4", "INT8", "INT4",
    "INT32", "INT64", "UINT8", "BOOL",
]


@dataclass(frozen=True)
class PlatformSpec:
    """CUDA 13.2 target overlay."""

    name: str
    cuda: str
    tensorrt: str
    gpu_precisions: Sequence[str]


PLATFORMS: Dict[str, PlatformSpec] = {
    "x86": PlatformSpec(
        name="x86",
        cuda=TARGET_CUDA,
        tensorrt="TensorRT 10.13+ or 11.x (11.2.1 packages built against CUDA 13.3, compatible with CUDA 13.x)",
        gpu_precisions=_DGX_PRECISIONS,
    ),
    "orin": PlatformSpec(
        name="orin",
        cuda=TARGET_CUDA,
        tensorrt="TensorRT 10.x from JetPack (TensorRT 11.2.1 does not support JetPack)",
        gpu_precisions=["FP32", "TF32", "FP16", "INT8", "INT32", "INT64", "UINT8", "BOOL"],
    ),
    "thor": PlatformSpec(
        name="thor",
        cuda=TARGET_CUDA,
        tensorrt="TensorRT 10.13–10.15.x from JetPack (not TensorRT 11.2.1)",
        gpu_precisions=_JETSON_PRECISIONS,
    ),
    "dgx": PlatformSpec(
        name="dgx",
        cuda=TARGET_CUDA,
        tensorrt="TensorRT 10.15+ (Spark/GB10) or TensorRT 11.x on DGX B200-class x86",
        gpu_precisions=_DGX_PRECISIONS,
    ),
    "noble": PlatformSpec(
        name="noble",
        cuda=TARGET_CUDA,
        tensorrt="TensorRT 10.13+ or 11.x (11.2.1 packages built against CUDA 13.3, compatible with CUDA 13.x)",
        gpu_precisions=_DGX_PRECISIONS,
    ),
    "noble-fastos": PlatformSpec(
        name="noble-fastos",
        cuda=TARGET_CUDA,
        tensorrt="TensorRT 10.15.x from FastOS (not TensorRT 11.x)",
        gpu_precisions=_JETSON_PRECISIONS,
    ),
    "noble-jetpack": PlatformSpec(
        name="noble-jetpack",
        cuda=TARGET_CUDA,
        tensorrt="TensorRT 10.16.x from JetPack 7.2 (not TensorRT 11.x)",
        gpu_precisions=_JETSON_PRECISIONS,
    ),
}

# Isaac ROS / Isaac Debian pocket names are the default generate targets.
DEFAULT_PLATFORMS = ("noble", "noble-fastos", "noble-jetpack")
PLATFORM_ALIASES = {
    "amd64": "noble",
    "x86_64": "noble",
    "linux-x86": "noble",
    "spark": "noble-fastos",
    "fastos": "noble-fastos",
    "dgx-spark": "noble-fastos",
    "jetpack": "noble-jetpack",
    "jetson": "noble-jetpack",
    "jp7": "noble-jetpack",
}


def resolve_platform_name(name: str) -> str:
    """Map aliases (amd64, spark, jetson) onto catalog keys."""
    cleaned = name.strip().lower().replace("_", "-")
    return PLATFORM_ALIASES.get(cleaned, cleaned)


def normalize_release_tag(tag: str) -> str:
    """Normalize a TensorRT GitHub release ref (``11.2`` -> ``v11.2``)."""
    cleaned = str(tag).strip()
    if not cleaned:
        raise ValueError("Empty TensorRT release tag")
    if cleaned in {"main", "master", "HEAD"} or re.fullmatch(r"[0-9a-fA-F]{7,40}", cleaned):
        return cleaned
    if cleaned[0] in "vV" and len(cleaned) > 1 and cleaned[1].isdigit():
        return "v" + cleaned[1:]
    if cleaned[0].isdigit():
        return "v" + cleaned
    return cleaned


def _release_sort_key(tag: str) -> tuple:
    body = normalize_release_tag(tag).lstrip("vV")
    parts = []
    for piece in re.split(r"[.-]", body):
        parts.append(int(piece) if piece.isdigit() else 0)
    return tuple(parts)


def sort_release_tags(tags: Iterable[str]) -> List[str]:
    unique: List[str] = []
    seen = set()
    for tag in tags:
        normalized = normalize_release_tag(tag)
        if normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return sorted(unique, key=_release_sort_key)


@dataclass
class OnnxOpRow:
    name: str
    supported: bool
    types: List[str]


@dataclass
class OperatorsDoc:
    tensorrt_version: str
    opset_min: int
    opset_max: int
    source: str
    ops: List[OnnxOpRow]


def parse_types(cell: str) -> List[str]:
    if not cell or not cell.strip():
        return []
    parts = []
    for part in cell.split(","):
        token = part.strip().upper().replace(" ", "")
        parts.append(TYPE_ALIASES.get(token, token))
    return [part for part in parts if part in KNOWN_DTYPES]


def parse_operators_md(text: str, *, source: str = "operators.md") -> OperatorsDoc:
    """Parse the ONNX-TensorRT operators.md support table."""
    version = "unknown"
    opset_min, opset_max = 9, 24
    header = re.search(
        r"TensorRT\s+([0-9.]+)\s+supports operators in the inclusive range of opset\s+(\d+)\s+to opset\s+(\d+)",
        text,
        re.IGNORECASE,
    )
    if header:
        version = header.group(1)
        opset_min = int(header.group(2))
        opset_max = int(header.group(3))

    ops: List[OnnxOpRow] = []
    in_table = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("## ") and "Operator Support Matrix" in line:
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells or cells[0] in {"Operator", ""}:
            continue
        if set(cells[0]) <= {"-", ":"}:
            continue
        name = cells[0]
        if not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", name):
            continue
        supported_cell = cells[1] if len(cells) > 1 else "N"
        ops.append(
            OnnxOpRow(
                name=name,
                supported=supported_cell.upper().startswith("Y"),
                types=parse_types(cells[2] if len(cells) > 2 else ""),
            )
        )

    if not ops:
        raise ValueError(f"No operator rows parsed from {source}")
    return OperatorsDoc(
        tensorrt_version=version,
        opset_min=opset_min,
        opset_max=opset_max,
        source=source,
        ops=ops,
    )


def load_operators_md(
    *,
    path: Optional[str] = None,
    url: str = DEFAULT_OPERATORS_MD_URL,
) -> OperatorsDoc:
    if path:
        text = Path(path).read_text(encoding="utf-8")
        return parse_operators_md(text, source=path)
    with urllib.request.urlopen(url, timeout=60) as response:
        text = response.read().decode("utf-8")
    return parse_operators_md(text, source=url)


def unsupported_for_platform(doc: OperatorsDoc, platform: PlatformSpec) -> List[str]:
    """Sorted operators the parser lacks, plus ops whose dtypes are all unavailable."""
    available = set(platform.gpu_precisions) | _ALWAYS_AVAILABLE
    names = set()
    for op in doc.ops:
        if not op.supported:
            names.add(op.name)
        elif op.types and not any(dtype in available for dtype in op.types):
            names.add(op.name)
    return sorted(names)


def build_platform_catalog(
    doc: OperatorsDoc,
    platform: PlatformSpec,
    *,
    supported_releases: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Thin catalog for one platform."""
    return {
        "cuda": platform.cuda,
        "platform": platform.name,
        "tensorrt": platform.tensorrt,
        "supported_releases": list(supported_releases or []),
        "onnx_unsupported": unsupported_for_platform(doc, platform),
    }


def thin_from_fat(fat: Dict[str, object]) -> Dict[str, object]:
    """Reduce a full ``isaac_deploy_trt`` platform catalog to the thin format."""
    if "onnx_unsupported" in fat:
        unsupported = list(fat["onnx_unsupported"])
    else:
        operators = fat.get("onnx_operators") or {}
        unsupported = [
            name
            for name, info in operators.items()
            if isinstance(info, dict) and not info.get("supported")
        ]
    return {
        "cuda": fat.get("cuda"),
        "platform": fat.get("platform"),
        "tensorrt": fat.get("tensorrt"),
        "supported_releases": list(fat.get("supported_releases") or []),
        "onnx_unsupported": sorted(unsupported),
    }


def catalog_stem(catalog: Dict[str, object]) -> str:
    """File stem of the combined release catalog for ``catalog``'s CUDA version."""
    cuda = str(catalog["cuda"]).replace(".", "")
    return f"tensorrt_layers_cuda{cuda}"


def write_catalogs(
    output_dir: Path,
    catalogs: Iterable[Dict[str, object]],
    *,
    extra_index: Optional[Dict[str, object]] = None,
) -> List[Path]:
    """Write one combined catalog for all platforms, plus ``index.json``."""
    catalog_list = list(catalogs)
    if not catalog_list:
        raise ValueError("no platform catalogs to write")
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = build_combined(catalog_list)
    path = output_dir / f"{catalog_stem(catalog_list[0])}.json"
    path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    written: List[Path] = [path]
    index: Dict[str, object] = {
        "cuda": TARGET_CUDA,
        "platforms": [catalog["platform"] for catalog in catalog_list],
        "supported_releases": list(combined["supported_releases"]),
        "files": [path.name],
    }
    if extra_index:
        index.update(extra_index)
    index_path = output_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    written.append(index_path)
    return written


def _write_databases(
    output_dir: Path,
    databases: Sequence[Dict[str, object]],
) -> List[Path]:
    """Write databases under ``output_dir`` and the top-level release index."""
    written: List[Path] = []
    if len(databases) == 1:
        database = databases[0]
        extra = {
            "databases": [
                {
                    "id": database["id"],
                    "supported_releases": database["supported_releases"],
                }
            ],
            "release_to_database": {
                tag: database["id"] for tag in database["supported_releases"]
            },
        }
        return write_catalogs(output_dir, database["catalogs"], extra_index=extra)
    release_to_db: Dict[str, str] = {}
    db_index = []
    for database in databases:
        subdir = output_dir / str(database["id"])
        written.extend(write_catalogs(subdir, database["catalogs"]))
        db_index.append(
            {
                "id": database["id"],
                "supported_releases": database["supported_releases"],
                "dir": database["id"],
            }
        )
        for tag in database["supported_releases"]:
            release_to_db[tag] = database["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "cuda": TARGET_CUDA,
                "databases": db_index,
                "release_to_database": release_to_db,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    written.append(index_path)
    return written


def generate(
    *,
    platforms: Sequence[str] = DEFAULT_PLATFORMS,
    operators_md: Optional[str] = None,
    operators_url: str = DEFAULT_OPERATORS_MD_URL,
    output_dir: Optional[Path] = None,
    releases: Sequence[str] = (),
) -> Dict[str, object]:
    """Build thin catalogs, one database directory per requested release."""
    platforms = [resolve_platform_name(name) for name in platforms]
    unknown = [name for name in platforms if name not in PLATFORMS]
    if unknown:
        raise ValueError(f"Unknown platforms {unknown}; choose from {sorted(PLATFORMS)}")
    tags = sort_release_tags(releases) if releases else []
    doc = load_operators_md(path=operators_md, url=operators_url)
    groups: List[Optional[str]] = list(tags) if tags else [None]

    databases = []
    for tag in groups:
        supported = [tag] if tag else []
        if not supported and doc.tensorrt_version != "unknown":
            supported = [normalize_release_tag(doc.tensorrt_version)]
        db_id = supported[-1] if supported else "untagged"
        databases.append(
            {
                "id": db_id,
                "supported_releases": supported,
                "catalogs": [
                    build_platform_catalog(
                        doc, PLATFORMS[name], supported_releases=supported
                    )
                    for name in platforms
                ],
            }
        )

    written: List[Path] = []
    if output_dir is not None and databases:
        written = _write_databases(Path(output_dir), databases)

    primary = databases[-1] if databases else None
    return {
        "doc": {
            "tensorrt_version": doc.tensorrt_version,
            "opset_min": doc.opset_min,
            "opset_max": doc.opset_max,
            "source": doc.source,
            "op_count": len(doc.ops),
        },
        "catalogs": primary["catalogs"] if primary else [],
        "databases": databases,
        "written": [str(path) for path in written],
    }


def thin_catalog_dir(
    source_dir: Path,
    output_dir: Path,
    *,
    releases: Sequence[str] = (),
) -> Dict[str, object]:
    """Thin an existing ``isaac_deploy_trt`` catalog tree.

    Keeps the databases that cover ``releases`` (all databases when empty).
    Each kept database keeps its directory name and ``supported_releases``.
    """
    source_dir = Path(source_dir)
    index_path = source_dir / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Catalog index not found: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    mapping = index.get("release_to_database") or {}
    entries = {entry["id"]: entry for entry in index.get("databases") or []}
    if releases:
        wanted = []
        for tag in sort_release_tags(releases):
            database = mapping.get(tag)
            if database is None:
                raise KeyError(
                    f"No database for {tag!r} in {index_path} "
                    f"(known releases: {', '.join(sorted(mapping))})"
                )
            if database not in wanted:
                wanted.append(database)
    else:
        wanted = list(entries)

    databases = []
    for database_id in wanted:
        entry = entries[database_id]
        directory = source_dir / str(entry.get("dir") or database_id)
        catalogs = [
            thin_from_fat(view)
            for path in sorted(directory.glob("tensorrt_layers_*.json"))
            for view in expand_catalog(json.loads(path.read_text(encoding="utf-8")))
        ]
        if not catalogs:
            raise FileNotFoundError(f"No platform catalogs in {directory}")
        databases.append(
            {
                "id": database_id,
                "supported_releases": list(entry.get("supported_releases") or []),
                "catalogs": catalogs,
            }
        )
    written = _write_databases(Path(output_dir), databases)
    return {"databases": databases, "written": [str(path) for path in written]}
