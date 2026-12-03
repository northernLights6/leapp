#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Build a LEAPP export dir whose ONNX files are TensorRT-legal drop-ins.

Keeps original filenames, graph I/O, pipeline YAML, and ``*.onnx.data``
siblings so Isaac Deploy / Triton can consume the bundle without renaming
models. Graphs that need GraphSurgeon (UINT8 Cast, Resize antialias, rank-9
Reshape) are rewritten; others are copied byte-for-byte.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import onnx
import yaml

from isaac_deploy_trt_plugin.prepare import (
    copy_external_data,
    external_data_locations,
    is_onnx_export,
    needs_tensorrt_rewrite,
    surgeon_ops_for_target,
)
from isaac_deploy_trt_plugin.surgery import (
    apply_tensorrt_rewrites,
    graph_io_signature,
    load_graph,
    save_graph,
)
from isaac_deploy_trt_plugin.validate import check_onnx_ops_against_tensorrt

logger = logging.getLogger(__name__)


_SKIP_ONNX_SUFFIXES = ("_trt.onnx",)


def _emit(level: str, message: str) -> None:
    """Log through LEAPP when it is installed, otherwise the package logger."""
    try:
        from leapp.utils.logging import _get_logger
    except ImportError:
        getattr(logger, level)(message)
        return
    getattr(_get_logger(), level)(message)


def log_tensorrt_blockers(onnx_path: str, result) -> None:
    """Write TensorRT catalog failures to the log, not the YAML.

    When LEAPP is installed, the message goes to its ``log.txt``. Otherwise it
    uses this package's standard logger.
    """
    blockers = list(getattr(result, "unsupported_ops", []) or [])
    blockers.extend(
        f"unknown:{name}" for name in (getattr(result, "unknown_ops", []) or [])
    )
    for error in getattr(result, "errors", []) or []:
        if str(error).startswith("ONNX ops not "):
            continue
        blockers.append(str(error))
    if not blockers:
        return
    _emit(
        "warning",
        f"tensorrt_blockers {os.path.basename(onnx_path)}: {', '.join(blockers)}",
    )


@dataclass
class AlignedOnnxResult:
    """One ONNX file in an aligned TensorRT LEAPP bundle."""

    filename: str
    rewritten: bool
    rewritten_nodes: List[str] = field(default_factory=list)
    md5sum: str = ""
    sha256sum: str = ""
    optimization: bool = False
    tensorrt_version: str = "minimal"


@dataclass
class AlignedBundleResult:
    """Result of ``align_leapp_export_for_tensorrt``."""

    output_dir: str
    models: List[AlignedOnnxResult] = field(default_factory=list)
    yaml_paths: List[str] = field(default_factory=list)
    staging_dir: Optional[str] = None


def _file_hashes(path: str) -> tuple[str, str]:
    with open(path, "rb") as handle:
        data = handle.read()
    return hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()


def _copy_with_external_data(src_onnx: str, dst_onnx: str) -> None:
    """Link unchanged ONNX (and ``*.data``) into the aligned dir."""
    src_onnx = os.path.abspath(src_onnx)
    if os.path.lexists(dst_onnx):
        os.remove(dst_onnx)
    os.symlink(src_onnx, dst_onnx)
    src_dir = os.path.dirname(src_onnx)
    dst_dir = os.path.dirname(dst_onnx)
    stem = os.path.basename(src_onnx)
    for name in os.listdir(src_dir):
        if not (name.startswith(stem + ".") or name == stem + ".data"):
            continue
        dst_data = os.path.join(dst_dir, name)
        if os.path.lexists(dst_data):
            os.remove(dst_data)
        os.symlink(os.path.join(src_dir, name), dst_data)


def _save_rewritten(
    graph,
    src_onnx: str,
    dst_onnx: str,
) -> None:
    """Save a rewritten graph and copy any external weight files it still names."""
    save_graph(graph, dst_onnx)
    copy_external_data(src_onnx, dst_onnx)


def _yaml_model_files(export_dir: str) -> Optional[tuple[List[str], List[str]]]:
    """Return ``(onnx filenames, other model filenames)`` listed by YAML.

    ``None`` means the directory has no YAML model section, so callers may
    scan for ``*.onnx``. An empty ONNX list means the YAML exists and its
    models use other backends.
    """
    onnx_names: List[str] = []
    other_names: List[str] = []
    found = False
    for filename in sorted(os.listdir(export_dir)):
        if not filename.endswith((".yaml", ".yml")):
            continue
        path = os.path.join(export_dir, filename)
        with open(path, "r", encoding="utf-8") as handle:
            spec = yaml.safe_load(handle) or {}
        models = spec.get("models") or {}
        if not isinstance(models, dict):
            continue
        for model_cfg in models.values():
            params = (model_cfg or {}).get("parameters") or {}
            model_path = params.get("model_path")
            if not model_path:
                continue
            found = True
            name = os.path.basename(str(model_path))
            if is_onnx_export(params):
                onnx_names.append(name)
            else:
                other_names.append(name)
    if not found:
        return None
    return list(dict.fromkeys(onnx_names)), list(dict.fromkeys(other_names))


def _update_yaml_parameters(
    yaml_path: str,
    hashes_by_filename: Dict[str, tuple[str, str]],
    trt_compatible_by_filename: Dict[str, tuple[bool, str]],
) -> None:
    with open(yaml_path, "r", encoding="utf-8") as handle:
        spec = yaml.safe_load(handle) or {}
    models = spec.get("models")
    if not isinstance(models, dict):
        return
    changed = False
    for model_cfg in models.values():
        params = (model_cfg or {}).get("parameters") or {}
        model_path = params.get("model_path")
        if not model_path:
            continue
        filename = os.path.basename(str(model_path))
        if filename in hashes_by_filename:
            md5sum, sha256sum = hashes_by_filename[filename]
            if params.get("md5sum") != md5sum or params.get("sha256sum") != sha256sum:
                params["md5sum"] = md5sum
                params["sha256sum"] = sha256sum
                changed = True
        if filename in trt_compatible_by_filename:
            for key in (
                "tensorrt_compatible",
                "tensorrt_blockers",
                "optimization",
                "tensorrt_version",
            ):
                if key in params:
                    del params[key]
                    changed = True
    if not changed:
        return
    with open(yaml_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(spec, handle, sort_keys=False)


def align_leapp_export_for_tensorrt(
    export_dir: str,
    output_dir: str,
    *,
    tensorrt: Optional[str] = None,
    plugins: Optional[Mapping[str, Any]] = None,
) -> AlignedBundleResult:
    """Write a sibling LEAPP dir with TensorRT-legal ONNX and aligned YAML.

    Filenames stay ``preprocess_video.onnx``, ``backbone.onnx``, etc. Graph I/O
    signatures are checked against the source models so Triton bindings still
    match. ``*_trt.onnx`` sidecars in the source dir are skipped.
    """
    export_dir = os.path.abspath(export_dir)
    output_dir = os.path.abspath(output_dir)
    if os.path.abspath(export_dir) == output_dir:
        raise ValueError("output_dir must be different from export_dir")
    os.makedirs(output_dir, exist_ok=True)

    classified = _yaml_model_files(export_dir)
    if classified is not None:
        onnx_names, other_names = classified
        onnx_files = [
            os.path.join(export_dir, name)
            for name in onnx_names
            if os.path.isfile(os.path.join(export_dir, name))
        ]
        for name in other_names:
            src_other = os.path.join(export_dir, name)
            if not os.path.isfile(src_other):
                continue
            shutil.copy2(src_other, os.path.join(output_dir, name))
            _emit("info", f"Copied {name} unchanged (backend is not ONNX)")
    else:
        onnx_files = [
            os.path.join(export_dir, name)
            for name in sorted(os.listdir(export_dir))
            if name.endswith(".onnx")
            and not any(name.endswith(suffix) for suffix in _SKIP_ONNX_SUFFIXES)
        ]

    result = AlignedBundleResult(output_dir=output_dir)
    hashes: Dict[str, tuple[str, str]] = {}
    trt_compatible: Dict[str, tuple[bool, str]] = {}
    surgeon_ops, _catalog = surgeon_ops_for_target(tensorrt=tensorrt, plugins=plugins)

    for src in onnx_files:
        filename = os.path.basename(src)
        dst = os.path.join(output_dir, filename)
        source_model = onnx.load(src, load_external_data=False)
        source_io = graph_io_signature(source_model)

        if not needs_tensorrt_rewrite(source_model, surgeon_ops=surgeon_ops):
            _copy_with_external_data(src, dst)
            _emit("info", f"Copied {filename} (already TensorRT-aligned I/O)")
            rewritten_nodes: List[str] = []
        else:
            graph = load_graph(src)
            rewritten_nodes = apply_tensorrt_rewrites(
                graph, surgeon_ops=surgeon_ops, plugins=plugins
            )
            _save_rewritten(graph, src, dst)
            aligned = onnx.load(dst, load_external_data=False)
            aligned_io = graph_io_signature(aligned)
            if aligned_io != source_io:
                raise RuntimeError(
                    f"TensorRT rewrite changed graph I/O for {filename}: "
                    f"{source_io} -> {aligned_io}"
                )
            _emit(
                "info",
                f"Rewrote {filename} for TensorRT ({len(rewritten_nodes)} node(s))",
            )

        md5sum, sha256sum = _file_hashes(dst)
        if rewritten_nodes:
            hashes[filename] = (md5sum, sha256sum)
        catalog = check_onnx_ops_against_tensorrt(dst, tensorrt=tensorrt)
        log_tensorrt_blockers(dst, catalog)
        version = catalog.tensorrt_version or "minimal"
        trt_compatible[filename] = (bool(catalog.ok), version)
        result.models.append(
            AlignedOnnxResult(
                filename=filename,
                rewritten=bool(rewritten_nodes),
                rewritten_nodes=rewritten_nodes,
                md5sum=md5sum,
                sha256sum=sha256sum,
                optimization=bool(catalog.ok),
                tensorrt_version=version,
            )
        )

    for filename in os.listdir(export_dir):
        if not filename.endswith((".yaml", ".yml")):
            continue
        src_yaml = os.path.join(export_dir, filename)
        dst_yaml = os.path.join(output_dir, filename)
        shutil.copy2(src_yaml, dst_yaml)
        _update_yaml_parameters(dst_yaml, hashes, trt_compatible)
        result.yaml_paths.append(dst_yaml)

    return result


def _checksums_by_filename(export_dir: str) -> Dict[str, tuple[str, str]]:
    checksums: Dict[str, tuple[str, str]] = {}
    for filename in os.listdir(export_dir):
        if not filename.endswith((".yaml", ".yml")):
            continue
        path = os.path.join(export_dir, filename)
        with open(path, "r", encoding="utf-8") as handle:
            spec = yaml.safe_load(handle) or {}
        models = spec.get("models")
        if not isinstance(models, dict):
            continue
        for model_cfg in models.values():
            params = (model_cfg or {}).get("parameters") or {}
            model_path = params.get("model_path")
            if not model_path:
                continue
            checksums[os.path.basename(str(model_path))] = (
                params.get("md5sum"),
                params.get("sha256sum"),
            )
    return checksums


def _restore_skipped_checksums(
    yaml_path: str,
    original_checksums: Dict[str, tuple[str, str]],
    skip_filenames: set[str],
) -> None:
    """Put compile-time checksums back for ONNX files that were not published."""
    if not skip_filenames:
        return
    with open(yaml_path, "r", encoding="utf-8") as handle:
        spec = yaml.safe_load(handle) or {}
    models = spec.get("models")
    if not isinstance(models, dict):
        return
    changed = False
    for model_cfg in models.values():
        params = (model_cfg or {}).get("parameters") or {}
        model_path = params.get("model_path")
        if not model_path:
            continue
        filename = os.path.basename(str(model_path))
        if filename not in skip_filenames or filename not in original_checksums:
            continue
        md5sum, sha256sum = original_checksums[filename]
        if params.get("md5sum") != md5sum or params.get("sha256sum") != sha256sum:
            params["md5sum"] = md5sum
            params["sha256sum"] = sha256sum
            changed = True
    if changed:
        with open(yaml_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(spec, handle, sort_keys=False)


def install_aligned_export(
    export_dir: str,
    staging_dir: str,
    result: AlignedBundleResult,
    skip_filenames: Optional[set[str]] = None,
) -> None:
    """Copy a staged TensorRT export onto ``export_dir``.

    ``skip_filenames`` stay as they were in ``export_dir``. Their YAML
    checksums are put back to the compile-time values so a rejected rewrite
    does not advertise the hash of a file that is no longer on disk.
    """
    export_dir = os.path.abspath(export_dir)
    staging_dir = os.path.abspath(staging_dir)
    skipped = set(skip_filenames or ())
    original_checksums = _checksums_by_filename(export_dir)
    for name in os.listdir(staging_dir):
        src = os.path.join(staging_dir, name)
        dst = os.path.join(export_dir, name)
        if os.path.islink(src) or not os.path.isfile(src):
            continue
        if name in skipped:
            continue
        if name.endswith((".yaml", ".yml")):
            _restore_skipped_checksums(src, original_checksums, skipped)
        shutil.copy2(src, dst)
    result.output_dir = export_dir
    result.yaml_paths = [
        os.path.join(export_dir, os.path.basename(path))
        for path in result.yaml_paths
    ]


def _iter_nodes(graph: onnx.GraphProto) -> Iterator[onnx.NodeProto]:
    """Yield every node of ``graph`` and of its nested subgraphs."""
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.HasField("g"):
                yield from _iter_nodes(attr.g)
            for subgraph in attr.graphs:
                yield from _iter_nodes(subgraph)


def revert_plugin_nodes(rewritten: onnx.ModelProto, original: onnx.ModelProto) -> int:
    """Put plugin nodes in ``rewritten`` back to the ops they replaced, in place.

    A plugin replacement keeps the node's inputs and outputs and only changes
    ``op_type`` (and adds plugin attributes), so each plugin node is found by
    its first output tensor name in ``original``. Its ``op_type`` is restored and
    every attribute the original node did not have is dropped. Other rewrites
    (UINT8 Cast, Resize antialias, Reshape rank) are left in place.

    Returns the number of restored nodes. The result runs in ONNX Runtime,
    which cannot load the plugin ops. Only the plugin nodes themselves go
    unchecked by that run.
    """
    originals: Dict[str, onnx.NodeProto] = {}
    for node in _iter_nodes(original.graph):
        if node.output and node.output[0]:
            originals[node.output[0]] = node
    restored = 0
    for node in _iter_nodes(rewritten.graph):
        if not node.output or node.output[0] not in originals:
            continue
        source = originals[node.output[0]]
        if source.op_type == node.op_type or source.domain != node.domain:
            continue
        keep = {attr.name for attr in source.attribute}
        kept = [attr for attr in node.attribute if attr.name in keep]
        del node.attribute[:]
        node.attribute.extend(kept)
        node.op_type = source.op_type
        restored += 1
    return restored


def _link_or_copy(src: str, dst: str) -> None:
    """Hardlink ``src`` at ``dst``, or copy it when linking is not possible.

    ONNX Runtime refuses symlinked external data, so a real file entry is
    needed. A hardlink avoids copying large weights.
    """
    real = os.path.realpath(src)
    if not os.path.isfile(real):
        raise FileNotFoundError(f"External data file is missing: {src}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(real, dst)
    except OSError:
        shutil.copy2(real, dst)


def stage_validation_models(
    export_dir: str,
    staging_dir: str,
    filenames: Sequence[str],
) -> List[str]:
    """Return runnable paths to validate the staged files in ``filenames``.

    A staged file with plugin nodes cannot be loaded by ONNX Runtime. For such a
    file this writes a copy under ``<staging_dir>/_validate`` with the plugin
    nodes put back to their original ops (found in the compiled file in
    ``export_dir``), and returns that copy. Other files are returned as staged.
    The copy keeps the filename, so callers can still match it to its node, and
    links the external weights next to it. ``install_aligned_export`` only
    copies top-level files, so this directory is never installed. It is removed
    with the staging directory.
    """
    paths: List[str] = []
    validate_dir = os.path.join(staging_dir, "_validate")
    for filename in filenames:
        staged = os.path.join(staging_dir, filename)
        original = os.path.join(export_dir, filename)
        if not os.path.isfile(original):
            paths.append(staged)
            continue
        rewritten = onnx.load(staged, load_external_data=False)
        restored = revert_plugin_nodes(
            rewritten, onnx.load(original, load_external_data=False)
        )
        if not restored:
            paths.append(staged)
            continue
        os.makedirs(validate_dir, exist_ok=True)
        target = os.path.join(validate_dir, filename)
        onnx.save(rewritten, target)
        for location in sorted(external_data_locations(rewritten)):
            if os.path.isabs(location):
                continue
            _link_or_copy(
                os.path.join(staging_dir, location),
                os.path.join(validate_dir, location),
            )
        _emit(
            "info",
            f"Validating {filename} with {restored} plugin node(s) restored to "
            "their original ops. The plugin nodes themselves are not run.",
        )
        paths.append(target)
    return paths


def rewrite_leapp_export_for_tensorrt(
    export_dir: str,
    *,
    tensorrt: Optional[str] = None,
    commit: bool = True,
    plugins: Optional[Mapping[str, Any]] = None,
) -> AlignedBundleResult:
    """Apply TensorRT GraphSurgeon rewrites in place under ``export_dir``.

    Uses a temporary sibling directory so graph I/O and YAML checksums stay
    aligned, then copies rewritten ONNX / YAML back onto the compiled graph.
    Unchanged ONNX files are left as they were.

    ``commit=False`` leaves the rewritten files in ``result.staging_dir`` so
    the caller can reject a numerical mismatch before replacing the original
    ONNX. The caller deletes that directory.
    """
    export_dir = os.path.abspath(export_dir)
    tmp_dir = tempfile.mkdtemp(prefix=".leapp_trt_opt_", dir=export_dir)
    keep_staging = False
    try:
        result = align_leapp_export_for_tensorrt(
            export_dir,
            tmp_dir,
            tensorrt=tensorrt,
            plugins=plugins,
        )
        if not commit:
            result.output_dir = tmp_dir
            result.staging_dir = tmp_dir
            keep_staging = True
            return result
        install_aligned_export(export_dir, tmp_dir, result)
        return result
    finally:
        if not keep_staging:
            shutil.rmtree(tmp_dir, ignore_errors=True)
