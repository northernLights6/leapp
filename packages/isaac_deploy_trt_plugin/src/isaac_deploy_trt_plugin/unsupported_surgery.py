#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Replace TensorRT-unsupported ONNX ops with drop-in plugin nodes.

A replaced node keeps its name, inputs, outputs, and original attributes. Only
the ``op_type`` changes, to a TensorRT plugin creator name (``<Op>_TRT`` by
default), and ``plugin_version`` / ``plugin_namespace`` are added. TensorRT's
ONNX parser then resolves the node to the registered plugin of that name.

Operators with non-tensor inputs or outputs (sequence, optional, string) cannot
become a plugin node. They stay in the graph and are still reported as blockers.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence, Union

from isaac_deploy_trt_plugin.surgery import GraphLike, NodeLike
from isaac_deploy_trt_plugin.tensorrt_onnx_ops import (
    DEFAULT_PLUGIN_NAMESPACE,
    DEFAULT_PLUGIN_VERSION,
    default_plugin_name,
    is_plugin_replaceable,
)
from isaac_deploy_trt_plugin.tensorrt_plugin_replace import TrtPluginSpec

logger = logging.getLogger(__name__)

PluginMap = Mapping[str, Union[str, TrtPluginSpec]]

_ONNX_DOMAINS = (None, "", "ai.onnx")


def parse_plugin_option(text: str) -> tuple[str, TrtPluginSpec]:
    """Parse ``Op=Name[:version[:namespace]]`` (the ``--plugin`` CLI value)."""
    op, sep, rest = text.partition("=")
    op = op.strip()
    if not sep or not op or not rest.strip():
        raise ValueError(
            f"Invalid --plugin {text!r}; expected Op=Name[:version[:namespace]]"
        )
    parts = rest.split(":")
    if len(parts) > 3 or not parts[0].strip():
        raise ValueError(
            f"Invalid --plugin {text!r}; expected Op=Name[:version[:namespace]]"
        )
    name = parts[0].strip()
    version = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    namespace = parts[2].strip() if len(parts) > 2 else None
    return op, TrtPluginSpec(name=name, version=version, namespace=namespace)


def plugin_map_from_options(options: Optional[Sequence[str]]) -> Dict[str, TrtPluginSpec]:
    """Build the per-op plugin map from repeated ``--plugin`` values."""
    plugins: Dict[str, TrtPluginSpec] = {}
    for option in options or ():
        op, spec = parse_plugin_option(option)
        plugins[op] = spec
    return plugins


def _normalize(plugin: Union[str, TrtPluginSpec]) -> TrtPluginSpec:
    return plugin if isinstance(plugin, TrtPluginSpec) else TrtPluginSpec(name=plugin)


def plugin_spec_for_op(
    op_type: str,
    plugins: Optional[PluginMap] = None,
) -> TrtPluginSpec:
    """Plugin spec for ``op_type``: the explicit mapping, else ``<Op>_TRT``."""
    if plugins and op_type in plugins:
        spec = _normalize(plugins[op_type])
    else:
        spec = TrtPluginSpec(name=default_plugin_name(op_type))
    if spec.version is None:
        spec = TrtPluginSpec(
            name=spec.name,
            attrs=dict(spec.attrs),
            version=DEFAULT_PLUGIN_VERSION,
            namespace=spec.namespace,
            node_name=spec.node_name,
        )
    if spec.namespace is None:
        spec = TrtPluginSpec(
            name=spec.name,
            attrs=dict(spec.attrs),
            version=spec.version,
            namespace=DEFAULT_PLUGIN_NAMESPACE,
            node_name=spec.node_name,
        )
    return spec


def _is_onnx_domain(node: NodeLike) -> bool:
    return getattr(node, "domain", None) in _ONNX_DOMAINS


def replace_node_with_plugin_op(node: NodeLike, spec: TrtPluginSpec) -> None:
    """Swap ``node`` to the plugin op in place, keeping its attributes."""
    node.op = spec.name
    node.attrs.update(spec.onnx_attrs())
    if spec.node_name:
        node.name = spec.node_name


def rewrite_unsupported_onnx_ops(
    graph: GraphLike,
    ops: Optional[Sequence[str]] = None,
    plugins: Optional[PluginMap] = None,
) -> List[str]:
    """Replace TensorRT-unsupported ops with drop-in plugin nodes.

    ``ops`` limits the replacement to those operator names. ``None`` uses every
    operator the minimal catalog lists as unsupported. Operators named in
    ``plugins`` are always replaced, using that plugin. Non-tensor operators are
    skipped unless ``plugins`` names them explicitly.

    Returns the names of the replaced nodes.
    """
    if ops is None:
        from isaac_deploy_trt_plugin.tensorrt_onnx_ops import select_unsupported_ops

        names, _catalog = select_unsupported_ops()
        targets = {op for op in names if is_plugin_replaceable(op)}
    else:
        targets = {op for op in ops if is_plugin_replaceable(op)}
    explicit = set(plugins or ())
    targets |= explicit

    rewritten: List[str] = []
    replaced: Counter = Counter()
    for index, node in enumerate(list(graph.nodes)):
        if node.op not in targets or not _is_onnx_domain(node):
            continue
        original = node.op
        spec = plugin_spec_for_op(original, plugins)
        replace_node_with_plugin_op(node, spec)
        rewritten.append(node.name or f"{original}_{index}")
        replaced[(original, spec.name)] += 1
        logger.debug("Replaced ONNX op %r with plugin %r", original, spec.name)
    if rewritten:
        # Do not claim the ops are unsupported: ``ops`` and ``plugins`` can force
        # the replacement of ops that TensorRT already supports.
        summary = ", ".join(
            f"{op}->{plugin} x{count}" for (op, plugin), count in sorted(replaced.items())
        )
        logger.info("Replaced %d node(s) with TensorRT plugins: %s", len(rewritten), summary)
    return rewritten
