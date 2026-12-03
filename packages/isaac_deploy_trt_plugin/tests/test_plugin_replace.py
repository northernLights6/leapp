#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Drop-in TensorRT plugin replacement of catalog-unsupported ONNX ops."""

from __future__ import annotations

import os
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper

from isaac_deploy_trt_plugin import surgery as ogs
from isaac_deploy_trt_plugin.cli import main
from isaac_deploy_trt_plugin.prepare import needs_tensorrt_rewrite, rewrite_onnx_file
from isaac_deploy_trt_plugin.tensorrt_plugin_replace import (
    TrtPluginSpec,
    replace_layers_by_op_with_trt_plugin,
)
from isaac_deploy_trt_plugin.unsupported_surgery import (
    parse_plugin_option,
    plugin_map_from_options,
    rewrite_unsupported_onnx_ops,
)
from isaac_deploy_trt_plugin.validate import check_onnx_ops_against_tensorrt


def _model(nodes, inputs=("x",), outputs=("y",), dtype=TensorProto.FLOAT):
    graph = helper.make_graph(
        nodes=nodes,
        name="g",
        inputs=[helper.make_tensor_value_info(name, dtype, [2]) for name in inputs],
        outputs=[helper.make_tensor_value_info(name, dtype, [2]) for name in outputs],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _shift_model():
    node = helper.make_node(
        "BitShift", ["x", "z"], ["y"], name="shift0", direction="LEFT"
    )
    return _model([node], inputs=("x", "z"), dtype=TensorProto.INT32)


class _GraphSurgeonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            ogs._gs()
        except ImportError:
            raise unittest.SkipTest("onnx-graphsurgeon not installed")


class PluginReplacementTests(_GraphSurgeonTest):
    def test_node_becomes_default_plugin_and_keeps_everything_else(self):
        graph = ogs.load_graph(_shift_model())
        self.assertEqual(rewrite_unsupported_onnx_ops(graph), ["shift0"])
        node = graph.nodes[0]
        self.assertEqual(node.op, "BitShift_TRT")
        self.assertEqual(node.name, "shift0")
        self.assertEqual([t.name for t in node.inputs], ["x", "z"])
        self.assertEqual([t.name for t in node.outputs], ["y"])
        self.assertEqual(node.attrs["direction"], "LEFT")
        self.assertEqual(node.attrs["plugin_version"], "1")
        self.assertEqual(node.attrs["plugin_namespace"], "")

    def test_replacement_is_idempotent(self):
        graph = ogs.load_graph(_shift_model())
        rewrite_unsupported_onnx_ops(graph)
        self.assertEqual(rewrite_unsupported_onnx_ops(graph), [])
        self.assertEqual(graph.nodes[0].op, "BitShift_TRT")

    def test_supported_ops_are_left_alone(self):
        model = _model([helper.make_node("Abs", ["x"], ["y"], name="abs0")])
        graph = ogs.load_graph(model)
        self.assertEqual(rewrite_unsupported_onnx_ops(graph), [])
        self.assertEqual(graph.nodes[0].op, "Abs")

    def test_ops_argument_limits_the_replacement(self):
        graph = ogs.load_graph(_shift_model())
        self.assertEqual(rewrite_unsupported_onnx_ops(graph, ops=frozenset()), [])
        self.assertEqual(graph.nodes[0].op, "BitShift")
        self.assertEqual(rewrite_unsupported_onnx_ops(graph, ops=["BitShift"]), ["shift0"])

    def test_log_reports_ops_and_does_not_claim_unsupported(self):
        logger_name = "isaac_deploy_trt_plugin.unsupported_surgery"

        graph = ogs.load_graph(_shift_model())
        with self.assertLogs(logger_name, level="INFO") as logs:
            rewrite_unsupported_onnx_ops(graph)
        self.assertEqual(
            logs.output,
            [f"INFO:{logger_name}:Replaced 1 node(s) with TensorRT plugins: "
             "BitShift->BitShift_TRT x1"],
        )

        # Forcing a TensorRT-supported op must not be described as unsupported.
        model = _model([
            helper.make_node("Abs", ["x"], ["a"], name="abs0"),
            helper.make_node("Abs", ["a"], ["y"], name="abs1"),
        ])
        graph = ogs.load_graph(model)
        with self.assertLogs(logger_name, level="INFO") as logs:
            rewrite_unsupported_onnx_ops(graph, plugins={"Abs": "MyAbs"})
        message = logs.records[0].getMessage()
        self.assertIn("Abs->MyAbs x2", message)
        self.assertNotIn("unsupported", message.lower())

    def test_custom_plugin_name_version_namespace_and_attrs(self):
        graph = ogs.load_graph(_shift_model())
        plugins = {
            "BitShift": TrtPluginSpec(
                name="MyShift", attrs={"extra": 3}, version="2", namespace="ns"
            )
        }
        rewrite_unsupported_onnx_ops(graph, plugins=plugins)
        node = graph.nodes[0]
        self.assertEqual(node.op, "MyShift")
        self.assertEqual(node.attrs["direction"], "LEFT")
        self.assertEqual(node.attrs["extra"], 3)
        self.assertEqual(node.attrs["plugin_version"], "2")
        self.assertEqual(node.attrs["plugin_namespace"], "ns")

    def test_plugin_name_string_gets_default_version_and_namespace(self):
        graph = ogs.load_graph(_shift_model())
        rewrite_unsupported_onnx_ops(graph, plugins={"BitShift": "MyShift"})
        node = graph.nodes[0]
        self.assertEqual(node.op, "MyShift")
        self.assertEqual(node.attrs["plugin_version"], "1")
        self.assertEqual(node.attrs["plugin_namespace"], "")

    def test_explicit_plugin_replaces_op_missing_from_catalog(self):
        model = _model([helper.make_node("Abs", ["x"], ["y"], name="abs0")])
        graph = ogs.load_graph(model)
        self.assertEqual(
            rewrite_unsupported_onnx_ops(graph, plugins={"Abs": "FastAbs_TRT"}),
            ["abs0"],
        )
        self.assertEqual(graph.nodes[0].op, "FastAbs_TRT")

    def test_non_tensor_ops_are_not_replaced(self):
        node = helper.make_node("SequenceAt", ["x", "i"], ["y"], name="seq0")
        graph = ogs.load_graph(_model([node], inputs=("x", "i")))
        self.assertEqual(rewrite_unsupported_onnx_ops(graph, ops=["SequenceAt"]), [])
        self.assertEqual(graph.nodes[0].op, "SequenceAt")

    def test_other_domains_are_not_replaced(self):
        node = helper.make_node(
            "BitShift", ["x", "z"], ["y"], name="shift0", domain="com.example"
        )
        model = _model([node], inputs=("x", "z"), dtype=TensorProto.INT32)
        model.opset_import.append(helper.make_opsetid("com.example", 1))
        graph = ogs.load_graph(model)
        self.assertEqual(rewrite_unsupported_onnx_ops(graph), [])
        self.assertEqual(graph.nodes[0].op, "BitShift")

    def test_unnamed_node_is_reported_with_a_fallback_name(self):
        node = helper.make_node("BitShift", ["x", "z"], ["y"], direction="LEFT")
        graph = ogs.load_graph(_model([node], inputs=("x", "z")))
        names = rewrite_unsupported_onnx_ops(graph)
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].startswith("BitShift_"))

    def test_generic_layer_replace_can_keep_attrs(self):
        graph = ogs.load_graph(_shift_model())
        replace_layers_by_op_with_trt_plugin(graph, "BitShift", "MyShift", keep_attrs=True)
        self.assertEqual(graph.nodes[0].attrs["direction"], "LEFT")
        graph = ogs.load_graph(_shift_model())
        replace_layers_by_op_with_trt_plugin(graph, "BitShift", "MyShift")
        self.assertNotIn("direction", graph.nodes[0].attrs)


class PluginOptionTests(unittest.TestCase):
    def test_parse_plugin_option(self):
        op, spec = parse_plugin_option("Bernoulli=MyBernoulli")
        self.assertEqual((op, spec.name, spec.version, spec.namespace), ("Bernoulli", "MyBernoulli", None, None))
        op, spec = parse_plugin_option("Bernoulli=MyBernoulli:3:ns")
        self.assertEqual((spec.version, spec.namespace), ("3", "ns"))
        _op, spec = parse_plugin_option("Bernoulli=MyBernoulli::ns")
        self.assertEqual((spec.version, spec.namespace), (None, "ns"))

    def test_parse_plugin_option_rejects_bad_values(self):
        for text in ("Bernoulli", "=Name", "Op=", "Op=A:1:b:c"):
            with self.assertRaises(ValueError, msg=text):
                parse_plugin_option(text)

    def test_plugin_map_from_options(self):
        plugins = plugin_map_from_options(["A=PA", "B=PB:2"])
        self.assertEqual(set(plugins), {"A", "B"})
        self.assertEqual(plugin_map_from_options(None), {})


class EndToEndTests(_GraphSurgeonTest):
    def _write(self, tmp: str) -> str:
        path = os.path.join(tmp, "in.onnx")
        onnx.save(_shift_model(), path)
        return path

    def test_check_flags_then_optimize_clears(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._write(tmp)
            dst = os.path.join(tmp, "out.onnx")
            before = check_onnx_ops_against_tensorrt(src)
            self.assertEqual(before.unsupported_ops, ["BitShift"])
            self.assertTrue(needs_tensorrt_rewrite(onnx.load(src)))

            result = rewrite_onnx_file(src, dst)
            after = check_onnx_ops_against_tensorrt(dst)
            out = onnx.load(dst)
        self.assertTrue(result.rewritten)
        self.assertEqual(result.rewritten_nodes, ["shift0"])
        self.assertTrue(after.ok)
        self.assertEqual([n.op_type for n in out.graph.node], ["BitShift_TRT"])
        self.assertEqual([i.name for i in out.graph.input], ["x", "z"])
        self.assertEqual([o.name for o in out.graph.output], ["y"])
        attrs = {a.name for a in out.graph.node[0].attribute}
        self.assertEqual(attrs, {"direction", "plugin_version", "plugin_namespace"})

    def test_model_without_unsupported_ops_is_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.onnx")
            onnx.save(_model([helper.make_node("Abs", ["x"], ["y"])]), src)
            dst = os.path.join(tmp, "out.onnx")
            result = rewrite_onnx_file(src, dst)
            self.assertFalse(result.rewritten)
            self.assertTrue(os.path.isfile(dst))

    def test_rewrite_uses_selected_release_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._write(tmp)
            result = rewrite_onnx_file(
                src, os.path.join(tmp, "out.onnx"), tensorrt="10.16", platform="thor"
            )
        self.assertTrue(result.rewritten)
        self.assertIn("v10.16", result.catalog_path)

    def test_catalog_without_the_op_skips_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._write(tmp)
            catalog = os.path.join(tmp, "catalog.json")
            with open(catalog, "w", encoding="utf-8") as handle:
                handle.write('{"onnx_unsupported": ["Bernoulli"]}')
            result = rewrite_onnx_file(
                src, os.path.join(tmp, "out.onnx"), catalog=catalog
            )
        self.assertFalse(result.rewritten)

    def test_cli_optimize_with_custom_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._write(tmp)
            dst = os.path.join(tmp, "out.onnx")
            code = main([
                "optimize", src, "-o", dst, "--plugin", "BitShift=MyShift:2:ns",
            ])
            bad = main([
                "optimize", src, "-o", os.path.join(tmp, "bad.onnx"), "--plugin", "oops",
            ])
            node = onnx.load(dst).graph.node[0]
        self.assertEqual(code, 0)
        self.assertEqual(node.op_type, "MyShift")
        attrs = {a.name: a for a in node.attribute}
        self.assertEqual(attrs["plugin_version"].s, b"2")
        self.assertEqual(attrs["plugin_namespace"].s, b"ns")
        self.assertEqual(attrs["direction"].s, b"LEFT")
        self.assertEqual(bad, 2)


class MergeTests(_GraphSurgeonTest):
    def _pipeline(self, tmp: str) -> str:
        import yaml

        onnx.save(_shift_model(), os.path.join(tmp, "m.onnx"))
        spec = {
            "models": {
                "m": {
                    "inputs": [
                        {"name": "x", "dtype": "int32", "shape": [2]},
                        {"name": "z", "dtype": "int32", "shape": [2]},
                    ],
                    "outputs": [{"name": "y", "dtype": "int32", "shape": [2]}],
                    "parameters": {"model_path": "m.onnx", "backend": "onnx"},
                }
            },
            "pipeline": {
                "data_flow": {},
                "feedback_flow": {},
                "inputs": {"m": ["x", "z"]},
                "outputs": {"m": ["y"]},
            },
        }
        path = os.path.join(tmp, "exported.yaml")
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(spec, handle)
        return path

    def test_merge_optimize_replaces_with_plugin(self):
        from isaac_deploy_trt_plugin.pipeline_merge import merge_leapp_onnx_pipeline

        with tempfile.TemporaryDirectory() as tmp:
            result = merge_leapp_onnx_pipeline(self._pipeline(tmp), optimize=True)
            plain = merge_leapp_onnx_pipeline(self._pipeline(tmp), optimize=False)
            custom = merge_leapp_onnx_pipeline(
                self._pipeline(tmp), optimize=True, plugins={"BitShift": "MyShift"}
            )
        self.assertEqual(result.rewritten_models, ["m"])
        self.assertEqual([n.op_type for n in result.model.graph.node], ["BitShift_TRT"])
        self.assertEqual([n.op_type for n in plain.model.graph.node], ["BitShift"])
        self.assertEqual([n.op_type for n in custom.model.graph.node], ["MyShift"])

    def test_cli_merge_pipeline_accepts_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "merged.onnx")
            code = main([
                "merge-pipeline", self._pipeline(tmp), "-o", out,
                "--optimize", "--plugin", "BitShift=MyShift",
            ])
            node = onnx.load(out).graph.node[0]
        self.assertEqual(code, 0)
        self.assertEqual(node.op_type, "MyShift")


if __name__ == "__main__":
    unittest.main()
