#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Combined one-file-per-release catalog layout."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from isaac_deploy_trt_plugin.catalog_format import (
    build_combined,
    expand_catalog,
    is_combined,
    platform_view,
)
from isaac_deploy_trt_plugin.generate_cmd import run_generate
from isaac_deploy_trt_plugin.platform_catalog import generate
from isaac_deploy_trt_plugin.tensorrt_onnx_ops import (
    select_unsupported_ops,
    unsupported_onnx_op_report,
)
from test_generate_catalogs import SAMPLE_OPERATORS_MD


def _platform(name: str, ops, tensorrt: str = "TensorRT 11.2") -> dict:
    return {
        "cuda": "13.2",
        "platform": name,
        "tensorrt": tensorrt,
        "supported_releases": ["v11.2"],
        "onnx_unsupported": list(ops),
    }


class BuildCombinedTests(unittest.TestCase):
    def test_identical_platforms_share_one_list(self):
        combined = build_combined([
            _platform("x86", ["A", "B"]),
            _platform("orin", ["A", "B"]),
        ])
        self.assertEqual(combined["onnx_unsupported"], ["A", "B"])
        self.assertEqual(
            combined["platforms"],
            {"x86": {"tensorrt": "TensorRT 11.2"}, "orin": {"tensorrt": "TensorRT 11.2"}},
        )
        self.assertEqual(
            set(combined), {"cuda", "supported_releases", "onnx_unsupported", "platforms"}
        )

    def test_differing_platform_keeps_its_own_list(self):
        combined = build_combined([
            _platform("x86", ["A", "B"]),
            _platform("thor", ["A", "B"]),
            _platform("orin", ["A", "B", "FP4Op"]),
        ])
        self.assertEqual(combined["onnx_unsupported"], ["A", "B"])
        self.assertNotIn("onnx_unsupported", combined["platforms"]["x86"])
        self.assertEqual(
            combined["platforms"]["orin"]["onnx_unsupported"], ["A", "B", "FP4Op"]
        )

    def test_majority_list_is_the_shared_one(self):
        combined = build_combined([
            _platform("x86", ["A"]),
            _platform("orin", ["A", "X"]),
            _platform("thor", ["A", "X"]),
            _platform("dgx", ["A", "X"]),
        ])
        self.assertEqual(combined["onnx_unsupported"], ["A", "X"])
        self.assertEqual(combined["platforms"]["x86"]["onnx_unsupported"], ["A"])

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            build_combined([])


class ReadCombinedTests(unittest.TestCase):
    COMBINED = build_combined([
        _platform("x86", ["A", "B"]),
        _platform("orin", ["A", "B", "C"]),
    ])

    def test_is_combined(self):
        self.assertTrue(is_combined(self.COMBINED))
        self.assertFalse(is_combined(_platform("x86", ["A"])))

    def test_minimal_list_is_not_mistaken_for_combined(self):
        # The minimal catalog has a list of platform names, not a mapping.
        self.assertFalse(is_combined({"platforms": ["x86"], "onnx_unsupported": []}))

    def test_platform_view_picks_override_and_falls_back_to_shared(self):
        orin = platform_view(self.COMBINED, "orin")
        x86 = platform_view(self.COMBINED, "x86")
        self.assertEqual(orin["onnx_unsupported"], ["A", "B", "C"])
        self.assertEqual(x86["onnx_unsupported"], ["A", "B"])
        self.assertEqual(orin["platform"], "orin")
        self.assertEqual(orin["supported_releases"], ["v11.2"])

    def test_default_platform_is_x86(self):
        self.assertEqual(platform_view(self.COMBINED)["platform"], "x86")

    def test_unknown_platform_is_rejected(self):
        with self.assertRaises(KeyError) as ctx:
            platform_view(self.COMBINED, "dgx")
        self.assertIn("orin", str(ctx.exception))

    def test_expand_catalog_returns_every_platform(self):
        views = expand_catalog(self.COMBINED)
        self.assertEqual([v["platform"] for v in views], ["x86", "orin"])
        self.assertEqual(views[1]["onnx_unsupported"], ["A", "B", "C"])

    def test_legacy_per_platform_file_is_unchanged(self):
        legacy = _platform("orin", ["A"])
        self.assertEqual(expand_catalog(legacy), [legacy])
        with self.assertRaises(KeyError):
            platform_view(legacy, "x86")


class CombinedOnDiskTests(unittest.TestCase):
    def _md(self, tmp: str) -> str:
        path = Path(tmp) / "operators.md"
        path.write_text(SAMPLE_OPERATORS_MD, encoding="utf-8")
        return str(path)

    def test_generate_writes_one_combined_file_with_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            generate(
                platforms=["x86", "orin", "thor"],
                operators_md=self._md(tmp),
                output_dir=out,
                releases=["v11.2"],
            )
            # A single release is written flat, without a v11.2/ folder.
            files = sorted(p.name for p in out.glob("tensorrt_layers_*.json"))
            payload = json.loads(
                (out / "tensorrt_layers_cuda132.json").read_text(encoding="utf-8")
            )
        self.assertEqual(files, ["tensorrt_layers_cuda132.json"])
        self.assertEqual(set(payload["platforms"]), {"x86", "orin", "thor"})
        # Orin has no FP4 kernels, so only its list carries the FP4-only op.
        self.assertIn("Fp4Only", payload["platforms"]["orin"]["onnx_unsupported"])
        self.assertNotIn("onnx_unsupported", payload["platforms"]["x86"])
        self.assertNotIn("Fp4Only", payload["onnx_unsupported"])

    def test_select_uses_platform_override_from_a_catalog_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            generate(
                platforms=["x86", "orin"],
                operators_md=self._md(tmp),
                output_dir=out,
                releases=["v11.2"],
            )
            catalog = str(out / "tensorrt_layers_cuda132.json")
            orin, _ = select_unsupported_ops(catalog=catalog, platform="orin")
            x86, _ = select_unsupported_ops(catalog=catalog, platform="x86")
        self.assertIn("Fp4Only", orin)
        self.assertNotIn("Fp4Only", x86)
        self.assertEqual(orin - x86, {"Fp4Only"})

    def test_cli_generate_one_file_per_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            import argparse

            args = argparse.Namespace(
                output=str(out),
                platforms="x86,orin",
                operators_md=self._md(tmp),
                operators_url="unused",
                releases="v10.16,v11.2",
                print_summary=False,
            )
            self.assertEqual(run_generate(args), 0)
            files = sorted(str(p.relative_to(out)) for p in out.rglob("tensorrt_layers_*.json"))
        self.assertEqual(
            files,
            ["v10.16/tensorrt_layers_cuda132.json", "v11.2/tensorrt_layers_cuda132.json"],
        )

    def test_report_names_the_platform_it_was_asked_for(self):
        report = unsupported_onnx_op_report("11.2", platform="thor")
        self.assertEqual(report["platform"], "thor")
        self.assertEqual(report["tensorrt"], "11.2")


if __name__ == "__main__":
    unittest.main()
