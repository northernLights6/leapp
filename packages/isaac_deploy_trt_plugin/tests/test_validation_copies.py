#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Validation copies: plugin nodes restored to their original ops.

ONNX Runtime cannot load a TensorRT plugin node, so a file with plugin nodes is
checked on a copy whose plugin nodes are back to the ops they replaced.
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.external_data_helper import convert_model_to_external_data

from isaac_deploy_trt_plugin.prepare import rewrite_onnx_file
from isaac_deploy_trt_plugin.tensorrt_leapp_bundle import (
    AlignedBundleResult,
    install_aligned_export,
    revert_plugin_nodes,
    stage_validation_models,
)

X = np.array([1, 2, 3, 4], dtype=np.uint32)
S = np.array([1, 1, 2, 2], dtype=np.uint32)
EXPECTED = np.array([2, 4, 12, 16], dtype=np.uint32)


def _bitshift_model(external_shift: bool = False) -> onnx.ModelProto:
    inputs = [helper.make_tensor_value_info("x", TensorProto.UINT32, [4])]
    initializers = []
    if external_shift:
        initializers.append(numpy_helper.from_array(S, name="s"))
    else:
        inputs.append(helper.make_tensor_value_info("s", TensorProto.UINT32, [4]))
    graph = helper.make_graph(
        nodes=[
            helper.make_node("BitShift", ["x", "s"], ["h"], name="shift0", direction="LEFT"),
            helper.make_node("Identity", ["h"], ["y"], name="id0"),
        ],
        name="g",
        inputs=inputs,
        outputs=[helper.make_tensor_value_info("y", TensorProto.UINT32, [4])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    if external_shift:
        convert_model_to_external_data(
            model, all_tensors_to_one_file=True, location="m.onnx.data", size_threshold=0
        )
    return model


def _save(model: onnx.ModelProto, path: str) -> None:
    onnx.save(model, path)


def _run(path: str, external_shift: bool):
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    feed = {"x": X} if external_shift else {"x": X, "s": S}
    return session.run(["y"], feed)[0]


def _have_ort() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


class TestRevertPluginNodes(unittest.TestCase):
    def _rewritten(self, tmp: str, **kwargs):
        src = os.path.join(tmp, "orig.onnx")
        dst = os.path.join(tmp, "plugin.onnx")
        _save(_bitshift_model(), src)
        rewrite_onnx_file(src, dst, **kwargs)
        return onnx.load(src), onnx.load(dst)

    def test_default_plugin_is_restored_with_original_attributes(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, rewritten = self._rewritten(tmp)
            self.assertEqual(
                [n.op_type for n in rewritten.graph.node], ["BitShift_TRT", "Identity"]
            )
            self.assertEqual(revert_plugin_nodes(rewritten, original), 1)
            node = rewritten.graph.node[0]
            self.assertEqual(node.op_type, "BitShift")
            self.assertEqual([a.name for a in node.attribute], ["direction"])
            self.assertEqual(node.attribute[0].s, b"LEFT")
            onnx.checker.check_model(rewritten)

    def test_custom_plugin_name_is_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, rewritten = self._rewritten(tmp, plugins={"BitShift": "MyShift"})
            self.assertEqual(rewritten.graph.node[0].op_type, "MyShift")
            self.assertEqual(revert_plugin_nodes(rewritten, original), 1)
            self.assertEqual(rewritten.graph.node[0].op_type, "BitShift")

    def test_model_without_plugin_nodes_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "orig.onnx")
            _save(_bitshift_model(), src)
            original = onnx.load(src)
            rewritten = onnx.load(src)
            self.assertEqual(revert_plugin_nodes(rewritten, original), 0)
            self.assertEqual(rewritten.SerializeToString(), original.SerializeToString())

    @unittest.skipUnless(_have_ort(), "onnxruntime is not installed")
    def test_restored_model_matches_original_numerically(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, rewritten = self._rewritten(tmp)
            revert_plugin_nodes(rewritten, original)
            restored = os.path.join(tmp, "restored.onnx")
            _save(rewritten, restored)
            np.testing.assert_array_equal(_run(restored, False), EXPECTED)
            np.testing.assert_array_equal(
                _run(restored, False), _run(os.path.join(tmp, "orig.onnx"), False)
            )


class TestStageValidationModels(unittest.TestCase):
    def _dirs(self, tmp: str):
        export = os.path.join(tmp, "export")
        staging = os.path.join(export, ".staging")
        os.makedirs(staging)
        return export, staging

    def test_plugin_file_gets_a_restored_copy_and_other_files_pass_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            export, staging = self._dirs(tmp)
            _save(_bitshift_model(), os.path.join(export, "shift.onnx"))
            rewrite_onnx_file(
                os.path.join(export, "shift.onnx"), os.path.join(staging, "shift.onnx")
            )
            # a second file with nothing to restore
            plain = helper.make_model(
                helper.make_graph(
                    [helper.make_node("Abs", ["a"], ["b"], name="abs0")],
                    "plain",
                    [helper.make_tensor_value_info("a", TensorProto.FLOAT, [2])],
                    [helper.make_tensor_value_info("b", TensorProto.FLOAT, [2])],
                ),
                opset_imports=[helper.make_opsetid("", 18)],
            )
            _save(plain, os.path.join(export, "plain.onnx"))
            _save(plain, os.path.join(staging, "plain.onnx"))

            paths = stage_validation_models(export, staging, ["shift.onnx", "plain.onnx"])

            self.assertEqual(paths[1], os.path.join(staging, "plain.onnx"))
            self.assertEqual(paths[0], os.path.join(staging, "_validate", "shift.onnx"))
            self.assertEqual(os.path.basename(paths[0]), "shift.onnx")
            self.assertEqual(
                [n.op_type for n in onnx.load(paths[0]).graph.node], ["BitShift", "Identity"]
            )
            # the staged file that gets installed still holds the plugin node
            self.assertEqual(
                onnx.load(os.path.join(staging, "shift.onnx")).graph.node[0].op_type,
                "BitShift_TRT",
            )
            if _have_ort():
                np.testing.assert_array_equal(_run(paths[0], False), EXPECTED)

    @unittest.skipUnless(_have_ort(), "onnxruntime is not installed")
    def test_external_weights_are_available_to_the_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            export, staging = self._dirs(tmp)
            _save(_bitshift_model(external_shift=True), os.path.join(export, "shift.onnx"))
            rewrite_onnx_file(
                os.path.join(export, "shift.onnx"), os.path.join(staging, "shift.onnx")
            )
            (path,) = stage_validation_models(export, staging, ["shift.onnx"])
            data = os.path.join(os.path.dirname(path), "m.onnx.data")
            self.assertTrue(os.path.isfile(data))
            # ONNX Runtime refuses symlinked external data
            self.assertFalse(os.path.islink(data))
            np.testing.assert_array_equal(_run(path, True), EXPECTED)

    def test_validation_directory_is_not_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            export, staging = self._dirs(tmp)
            _save(_bitshift_model(), os.path.join(export, "shift.onnx"))
            rewrite_onnx_file(
                os.path.join(export, "shift.onnx"), os.path.join(staging, "shift.onnx")
            )
            stage_validation_models(export, staging, ["shift.onnx"])
            self.assertTrue(os.path.isdir(os.path.join(staging, "_validate")))
            install_aligned_export(export, staging, AlignedBundleResult(output_dir=export))
            self.assertFalse(os.path.exists(os.path.join(export, "_validate")))
            # the installed file is the plugin version
            self.assertEqual(
                onnx.load(os.path.join(export, "shift.onnx")).graph.node[0].op_type,
                "BitShift_TRT",
            )


if __name__ == "__main__":
    unittest.main()
