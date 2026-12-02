#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests for listing ONNX operators the thin TensorRT catalog marks unsupported."""

from __future__ import annotations

import json
import unittest

from isaac_deploy_trt_plugin.minimal_layers import _CATALOG_ROOT
from isaac_deploy_trt_plugin.tensorrt_onnx_ops import (
    format_unsupported_onnx_op_report,
    is_plugin_replaceable,
    load_unsupported_onnx_op_report,
    unsupported_onnx_op_report,
)

_CATALOG = _CATALOG_ROOT / "v11.2" / "tensorrt_layers_cuda132.json"


class UnsupportedOpsTests(unittest.TestCase):
    def test_report_includes_known_unsupported_op(self):
        report = unsupported_onnx_op_report()
        names = [row["name"] for row in report["ops"]]
        self.assertIn("AffineGrid", names)
        self.assertNotIn("Add", names)
        affine = next(row for row in report["ops"] if row["name"] == "AffineGrid")
        self.assertTrue(affine["surgeon"])
        self.assertEqual(affine["plugin"], "AffineGrid_TRT")
        self.assertEqual(report["tensorrt"], "minimal")

    def test_non_tensor_ops_have_no_plugin(self):
        report = unsupported_onnx_op_report()
        rows = {row["name"]: row for row in report["ops"]}
        for name in rows:
            self.assertEqual(rows[name]["surgeon"], is_plugin_replaceable(name))
        self.assertTrue(
            any(not row["surgeon"] and row["plugin"] is None for row in rows.values())
        )

    def test_release_and_platform_selection(self):
        report = unsupported_onnx_op_report("10.16", platform="thor")
        self.assertEqual(report["tensorrt"], "10.16")
        self.assertEqual(report["platform"], "thor")
        self.assertIn("v10.16", report["catalog"])

    def test_text_report_lists_unsupported_ops(self):
        text = format_unsupported_onnx_op_report(unsupported_onnx_op_report())
        self.assertIn("AffineGrid", text)
        self.assertIn("marked unsupported", text)
        self.assertIn("AffineGrid_TRT", text)

    def test_catalog_json(self):
        report = load_unsupported_onnx_op_report(str(_CATALOG))
        names = [row["name"] for row in report["ops"]]
        self.assertIn("Unique", names)
        self.assertEqual(report["platform"], "x86")
        encoded = json.dumps(report)
        self.assertIn("DynamicQuantizeLinear", encoded)

    def test_plugin_replaceable_rules(self):
        self.assertTrue(is_plugin_replaceable("AffineGrid"))
        self.assertTrue(is_plugin_replaceable("BitwiseAnd"))
        for name in ("SequenceAt", "OptionalHasElement", "StringNormalizer",
                     "ConcatFromSequence", "SplitToSequence", "RegexFullMatch"):
            self.assertFalse(is_plugin_replaceable(name), name)


if __name__ == "__main__":
    unittest.main()
