#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests for CUDA 13.2 thin TensorRT unsupported-op catalog generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from isaac_deploy_trt_plugin.cli import main
from isaac_deploy_trt_plugin.platform_catalog import (
    DEFAULT_PLATFORMS,
    PLATFORMS,
    generate,
    parse_operators_md,
    resolve_platform_name,
    thin_catalog_dir,
    thin_from_fat,
)


SAMPLE_OPERATORS_MD = """
# Supported ONNX Operators

TensorRT 11.2 supports operators in the inclusive range of opset 9 to opset 24.

## Operator Support Matrix

| Operator | Supported | Supported Types | Restrictions |
|---------------------------|------------|-----------------|------------------------------------------------------------------------------------------------------------------------|
| Abs | Y | FP32, FP16, BF16, INT32, INT64 |
| Attention | Y | FP32, FP16, BF16, INT8, FP8 | Q, K, V must be 4D |
| AffineGrid | N |
| Conv | Y | FP32, FP16, BF16 |
| DequantizeLinear | Y | INT8, FP8, FP4, INT4 | x_zero_point must be zero |
| DynamicQuantizeLinear | N | Not supported. TensorRT IDynamicQuantize can be composed from ONNX local functions.
| Fp4Only | Y | FP4 |
| Relu | Y | FP32, FP16, BF16 |
| Xor | Y | BOOL
"""


def _write_md(tmp: str) -> str:
    path = Path(tmp) / "operators.md"
    path.write_text(SAMPLE_OPERATORS_MD, encoding="utf-8")
    return str(path)


class TestGenerateThinCatalogs(unittest.TestCase):
    def test_parse_operators_md(self):
        doc = parse_operators_md(SAMPLE_OPERATORS_MD, source="sample")
        self.assertEqual(doc.tensorrt_version, "11.2")
        self.assertEqual(doc.opset_min, 9)
        self.assertEqual(doc.opset_max, 24)
        by_name = {op.name: op for op in doc.ops}
        self.assertTrue(by_name["Abs"].supported)
        self.assertIn("BF16", by_name["Abs"].types)
        self.assertFalse(by_name["AffineGrid"].supported)
        self.assertTrue(by_name["Xor"].supported)
        self.assertEqual(by_name["Xor"].types, ["BOOL"])

    def test_platform_overlay_marks_ops_without_available_dtypes(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = generate(
                platforms=["orin", "thor", "x86", "dgx"],
                operators_md=_write_md(tmp),
                output_dir=Path(tmp) / "out",
            )
        by_platform = {c["platform"]: c for c in result["catalogs"]}
        base = {"AffineGrid", "DynamicQuantizeLinear"}
        # Orin has no FP4 kernels, so an FP4-only operator becomes unsupported.
        self.assertEqual(set(by_platform["orin"]["onnx_unsupported"]), base | {"Fp4Only"})
        self.assertEqual(set(by_platform["thor"]["onnx_unsupported"]), base)
        self.assertEqual(set(by_platform["x86"]["onnx_unsupported"]), base)
        self.assertEqual(set(by_platform["dgx"]["onnx_unsupported"]), base)
        self.assertEqual(by_platform["x86"]["supported_releases"], ["v11.2"])

    def test_catalog_has_only_the_thin_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = generate(
                platforms=["x86"],
                operators_md=_write_md(tmp),
            )
        self.assertEqual(
            set(result["catalogs"][0]),
            {"cuda", "platform", "tensorrt", "supported_releases", "onnx_unsupported"},
        )

    def test_writes_json_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            generate(
                platforms=["orin"],
                operators_md=_write_md(tmp),
                output_dir=out,
            )
            self.assertTrue((out / "tensorrt_layers_cuda132.json").is_file())
            self.assertFalse(list(out.glob("*.md")))

    def test_platform_keys(self):
        self.assertEqual(
            set(PLATFORMS),
            {"x86", "orin", "thor", "dgx", "noble", "noble-fastos", "noble-jetpack"},
        )
        self.assertEqual(DEFAULT_PLATFORMS, ("noble", "noble-fastos", "noble-jetpack"))
        self.assertEqual(resolve_platform_name("amd64"), "noble")
        self.assertEqual(resolve_platform_name("spark"), "noble-fastos")
        self.assertEqual(resolve_platform_name("jetson"), "noble-jetpack")

    def test_isaac_debian_platforms_write_hyphenated_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = generate(
                platforms=["jetson", "spark", "amd64"],
                operators_md=_write_md(tmp),
                output_dir=out,
            )
            names = {c["platform"] for c in result["catalogs"]}
            self.assertEqual(names, {"noble", "noble-fastos", "noble-jetpack"})
            combined = json.loads(
                (out / "tensorrt_layers_cuda132.json").read_text(encoding="utf-8")
            )
            self.assertEqual(set(combined["platforms"]), names)

    def test_each_release_gets_its_own_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = generate(
                platforms=["x86"],
                operators_md=_write_md(tmp),
                output_dir=out,
                releases=["v10.16", "v11.2"],
            )
            self.assertEqual(len(result["databases"]), 2)
            by_id = {db["id"]: db for db in result["databases"]}
            self.assertEqual(by_id["v10.16"]["supported_releases"], ["v10.16"])
            self.assertEqual(by_id["v11.2"]["supported_releases"], ["v11.2"])
            self.assertTrue((out / "v10.16" / "tensorrt_layers_cuda132.json").is_file())
            self.assertTrue((out / "v11.2" / "tensorrt_layers_cuda132.json").is_file())
            index = json.loads((out / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(index["release_to_database"]["v10.16"], "v10.16")

    def test_cli_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            code = main([
                "generate",
                "--operators-md", _write_md(tmp),
                "--platforms", "x86,orin",
                "-o", str(out),
            ])
            self.assertEqual(code, 0)
            self.assertTrue((out / "tensorrt_layers_cuda132.json").is_file())


class TestThinFromFat(unittest.TestCase):
    FAT = {
        "cuda": "13.2",
        "platform": "x86",
        "tensorrt": "TensorRT 11.2",
        "supported_releases": ["v11.2"],
        "nvinfer": {"data_types": ["kFLOAT"]},
        "tensorrt_layers": {"CONVOLUTION": {"gpu": True}},
        "onnx_operators": {
            "Abs": {"supported": True, "types": ["FP32"]},
            "Bernoulli": {"supported": False},
            "AffineGrid": {"supported": False},
        },
    }

    def test_thin_from_fat_keeps_only_unsupported(self):
        thin = thin_from_fat(self.FAT)
        self.assertEqual(
            thin,
            {
                "cuda": "13.2",
                "platform": "x86",
                "tensorrt": "TensorRT 11.2",
                "supported_releases": ["v11.2"],
                "onnx_unsupported": ["AffineGrid", "Bernoulli"],
            },
        )

    def test_thin_from_fat_prefers_explicit_list(self):
        fat = dict(self.FAT, onnx_unsupported=["Zed", "Alpha"])
        self.assertEqual(thin_from_fat(fat)["onnx_unsupported"], ["Alpha", "Zed"])

    def _fat_tree(self, root: Path) -> Path:
        databases = []
        mapping = {}
        for db_id, releases in (("v10.15", ["v10.15"]), ("v11.2", ["v11.1", "v11.2"]), ("v9.0", ["v9.0"])):
            directory = root / db_id
            directory.mkdir(parents=True)
            catalog = dict(self.FAT, supported_releases=releases)
            (directory / "tensorrt_layers_cuda132_x86.json").write_text(
                json.dumps(catalog), encoding="utf-8"
            )
            databases.append({"id": db_id, "supported_releases": releases, "dir": db_id})
            mapping.update({release: db_id for release in releases})
        (root / "index.json").write_text(
            json.dumps(
                {"cuda": "13.2", "databases": databases, "release_to_database": mapping}
            ),
            encoding="utf-8",
        )
        return root

    def test_thin_catalog_dir_keeps_only_requested_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self._fat_tree(Path(tmp) / "fat")
            out = Path(tmp) / "thin"
            result = thin_catalog_dir(source, out, releases=["v10.15", "v11.2"])
            index = json.loads((out / "index.json").read_text(encoding="utf-8"))
            kept = sorted(path.name for path in out.iterdir() if path.is_dir())
            thin = json.loads(
                (out / "v11.2" / "tensorrt_layers_cuda132.json").read_text(encoding="utf-8")
            )
        self.assertEqual([db["id"] for db in result["databases"]], ["v10.15", "v11.2"])
        self.assertEqual(kept, ["v10.15", "v11.2"])
        self.assertEqual(index["release_to_database"]["v11.1"], "v11.2")
        self.assertNotIn("v9.0", index["release_to_database"])
        self.assertEqual(thin["onnx_unsupported"], ["AffineGrid", "Bernoulli"])
        self.assertNotIn("onnx_operators", thin)

    def test_thin_catalog_dir_rejects_unknown_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self._fat_tree(Path(tmp) / "fat")
            with self.assertRaises(KeyError):
                thin_catalog_dir(source, Path(tmp) / "thin", releases=["v1.0"])

    def test_cli_thin(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self._fat_tree(Path(tmp) / "fat")
            out = Path(tmp) / "thin"
            code = main(["thin", str(source), "-o", str(out), "--releases", "v10.15,v11.2"])
            bad = main(["thin", str(source), "-o", str(out), "--releases", "v1.0"])
            self.assertEqual(code, 0)
            self.assertTrue((out / "v10.15" / "tensorrt_layers_cuda132.json").is_file())
            self.assertFalse((out / "v9.0").exists())
        self.assertEqual(bad, 2)

    def test_single_release_is_written_flat(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self._fat_tree(Path(tmp) / "fat")
            out = Path(tmp) / "thin"
            thin_catalog_dir(source, out, releases=["v10.15"])
            index = json.loads((out / "index.json").read_text(encoding="utf-8"))
            self.assertTrue((out / "tensorrt_layers_cuda132.json").is_file())
        self.assertEqual(index["release_to_database"], {"v10.15": "v10.15"})


if __name__ == "__main__":
    unittest.main()
