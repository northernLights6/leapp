#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from isaac_deploy_trt_plugin.catalog import build_catalog, write_catalog

SAMPLE_OPERATORS_MD = """
# Supported ONNX Operators

TensorRT 11.2 supports operators in the inclusive range of opset 9 to opset 24.

## Operator Support Matrix

| Operator | Supported | Supported Types | Restrictions |
|---------------------------|------------|-----------------|------------------------------------------------------------------------------------------------------------------------|
| Abs | Y | FP32, FP16, BF16, INT32, INT64 |
| AffineGrid | N |
| Bernoulli | N |
"""


class TestThinCatalog(unittest.TestCase):
    def _md(self, tmp: str) -> str:
        path = Path(tmp) / "operators.md"
        path.write_text(SAMPLE_OPERATORS_MD, encoding="utf-8")
        return str(path)

    def test_catalog_lists_only_unsupported_ops(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = build_catalog(operators_md=self._md(tmp))
        self.assertEqual(catalog["onnx_unsupported"], ["AffineGrid", "Bernoulli"])
        self.assertEqual(catalog["supported_releases"], ["v11.2"])
        self.assertNotIn("onnx_operators", catalog)
        self.assertNotIn("nvinfer", catalog)
        json.dumps(catalog)

    def test_releases_are_normalized_and_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = build_catalog(
                operators_md=self._md(tmp),
                releases=["11.2", "v11.1"],
            )
        self.assertEqual(catalog["supported_releases"], ["v11.1", "v11.2"])

    def test_write_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = build_catalog(operators_md=self._md(tmp))
            path = write_catalog(catalog, Path(tmp) / "sub" / "catalog.json")
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded, catalog)


if __name__ == "__main__":
    unittest.main()
