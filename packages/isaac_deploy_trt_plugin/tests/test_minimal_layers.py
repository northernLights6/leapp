#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests for the union of checked-in thin TensorRT catalogs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from isaac_deploy_trt_plugin.cli import main
from isaac_deploy_trt_plugin.minimal_layers import (
    _CATALOG_ROOT,
    catalog_layer_files,
    minimal_unsupported_ops,
)

_CHECKED_IN = _CATALOG_ROOT / "minimal" / "tensorrt_layers.json"
_KEPT_DATABASES = {"v10.15", "v10.16", "v11.2"}


class MinimalCatalogTests(unittest.TestCase):
    def test_catalog_is_thin(self):
        directories = {path.parent.name for path in catalog_layer_files()}
        self.assertEqual(directories, _KEPT_DATABASES)
        # One combined file per release, not one per platform.
        self.assertEqual(len(catalog_layer_files()), 3)
        for path in catalog_layer_files():
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(payload),
                {"cuda", "supported_releases", "onnx_unsupported", "platforms"},
            )
            self.assertEqual(set(payload["platforms"]), {"x86", "orin", "thor", "dgx"})
            self.assertLess(path.stat().st_size, 4096)

    def test_union_covers_every_catalog(self):
        report = minimal_unsupported_ops()
        union = set(report["onnx_unsupported"])
        for path in catalog_layer_files():
            payload = json.loads(path.read_text(encoding="utf-8"))
            for name in payload["platforms"]:
                platform_ops = payload["platforms"][name].get(
                    "onnx_unsupported", payload["onnx_unsupported"]
                )
                self.assertLessEqual(set(platform_ops), union)
        self.assertIn("AffineGrid", union)
        self.assertNotIn("Add", union)
        self.assertEqual(report["catalog_count"], 12)
        self.assertEqual(report["platforms"], ["dgx", "orin", "thor", "x86"])
        self.assertEqual(report["releases"][0], "v10.15")
        self.assertEqual(report["releases"][-1], "v11.2")

    def test_replaceable_and_blocked_partition_the_union(self):
        report = minimal_unsupported_ops()
        replaceable = set(report["plugin_replaceable"])
        blocked = set(report["plugin_blocked"])
        self.assertEqual(replaceable | blocked, set(report["onnx_unsupported"]))
        self.assertFalse(replaceable & blocked)
        self.assertIn("AffineGrid", replaceable)
        self.assertIn("SequenceAt", blocked)
        self.assertIn("StringSplit", blocked)

    def test_checked_in_catalog_matches_union(self):
        report = minimal_unsupported_ops()
        checked = json.loads(_CHECKED_IN.read_text(encoding="utf-8"))
        self.assertEqual(checked, report)

    def test_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "minimal.json"
            code = main(["minimal-layers", "-o", str(path)])
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(payload["kind"], "minimal_unsupported_ops")
        self.assertIn("AffineGrid", payload["onnx_unsupported"])


if __name__ == "__main__":
    unittest.main()
