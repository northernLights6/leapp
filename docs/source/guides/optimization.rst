============
Optimization
============

TensorRT compatibility passes run after the graph is compiled. They live in
the ``isaac_deploy_trt_plugin`` package, not in the LEAPP tracing code. After
``compile_graph()``, optimize the exported ONNX files in place with:

.. code-block:: python

   leapp.compile_graph()
   leapp.optimize_graph(trt_compatible=True)

``optimize_graph()`` edits only the ONNX files it changes, updates their YAML
checksums, and leaves graph input and output names, dtypes, and shapes
unchanged. ``compile_graph()`` never runs these passes.

Install the package first (from the LEAPP repository root):

.. code-block:: bash

   pip install -e ./packages/isaac_deploy_trt_plugin

If it is missing, ``optimize_graph(trt_compatible=True)`` stops with an
``ImportError`` that gives this command.

What the pass changes
=====================

For each exported ONNX file, the pass applies these rewrites:

* UINT8 intermediate ``Cast`` nodes are changed to INT32.
* ``Resize`` nodes with ``antialias != 0`` are set to ``antialias=0``.
* ``Reshape`` nodes with rank above 8 drop extent-1 axes and remap the
  following ``Transpose`` permutations.
* Each ONNX operator that the catalog marks unsupported is replaced by a
  **drop-in TensorRT plugin node**.

A plugin replacement keeps the node name, inputs, outputs, and original
attributes. Only ``op_type`` changes, and two attributes are added:

.. code-block:: text

   BitShift(x, z) {direction="LEFT"}
     -> BitShift_TRT(x, z) {direction="LEFT", plugin_version="1", plugin_namespace=""}

TensorRT resolves ``BitShift_TRT`` to a plugin creator with that name. **You
provide the plugin implementation and register it with TensorRT.** LEAPP only
rewrites the ONNX. ``optimize_graph()`` always uses the default ``<Op>_TRT``
names. To choose other names, use the ``--plugin`` option of the CLI or the
Python API described in the package README.

Operators with non-tensor inputs or outputs cannot become plugin nodes. These
are ``Sequence*``, ``Optional*``, ``String*``, ``ConcatFromSequence``,
``SplitToSequence``, and ``RegexFullMatch``. A model that contains one of them
is reported as not TensorRT-compatible, and its catalog failures are logged.

Choosing the catalog
====================

The catalog lists the ONNX operators that TensorRT does not support. It is
selected by ``trt_version``:

* With no ``trt_version``, the **minimal catalog** is used. Its
  ``onnx_unsupported`` list is the union across every checked-in TensorRT
  release and platform, so a model that passes it is safe on all of them.
* With ``trt_version``, for example ``"10.16"``, that release's catalog is used.
  The release tag ``"v10.16"`` also works. Passing ``"10.16.1"`` falls back to
  the ``10.16`` catalog.

The checked-in catalogs are ``v10.15``, ``v10.16``, and ``v11.2`` (the last
also covers ``v11.0`` and ``v11.1``). Each release is one combined JSON file
that holds every platform. The platform is ``x86`` by default for these
calls. Platform-specific overrides exist in the catalog format, but all
platforms share the same list today.

Validation
==========

When a file changes, ``optimize_graph()`` reruns it with the captured trace
inputs and compares its outputs with the captured trace outputs. The defaults
are ``rtol=1e-3`` and ``atol=1e-5``, which match ``compile_graph()``.

* Pass ``rtol``, ``atol``, or ``strict=False`` to change the check.
* Pass ``validate=False`` to skip it.
* If a rewritten file fails the check, that file and its YAML checksum are put
  back to the compiled original. Other files that pass are kept. With
  ``strict=True`` (the default), the call then raises.

ONNX Runtime cannot load a TensorRT plugin node, so a file that contains plugin
nodes is checked on a copy. In that copy each plugin node is put back to the
operator it replaced, which the rewrite makes possible because it keeps every
attribute. The check covers the rest of the rewritten graph. **It does not cover
the plugin nodes themselves.** Only TensorRT can run those, so test them with
your plugin implementation. The file that is installed keeps the plugin nodes.
Without this step, any file with a plugin node would fail validation and be
rolled back.

Captured trace values exist only in the Python process that ran
``compile_graph()``. Run ``optimize_graph()`` in that same process, or pass
``validate=False``. Without captured values, a model is skipped with a warning.

Return value
============

``optimize_graph()`` returns a dict. When every optimized ONNX file is
supported by the selected catalog, the dict contains the release labels:

.. code-block:: python

   leapp.optimize_graph(trt_compatible=True)                  # {"trt_compatible": ["minimal"]}
   leapp.optimize_graph(trt_compatible=True, trt_version="10.16")  # {"trt_compatible": ["10.16"]}

If any model is not supported, the ``trt_compatible`` key is omitted. The
result is returned by the call and is not written into model parameters.

"Compatible" means the graph parses once the plugin nodes are registered with
TensorRT. LEAPP does not check the plugin registry.

Calling ``optimize_graph()`` without any option logs a warning and returns
``{}``.

Logs and blockers
=================

Catalog failures are not written into the YAML. Each model with a failure gets
one log line in LEAPP's log:

.. code-block:: text

   tensorrt_blockers <model.onnx>: <op names>

For each changed model, ``optimize_graph()`` also removes any older
``tensorrt_compatible``, ``tensorrt_blockers``, ``optimization``, or
``tensorrt_version`` parameter from the YAML, so the file does not keep stale
results.

Pipelines that mix backends are supported. Non-ONNX model files (for example
TorchScript or exported programs) are copied through unchanged. Files named
``*_trt.onnx`` in the export directory are skipped.

Command line
============

The same passes are available without LEAPP, for example on an export
directory produced earlier:

.. code-block:: bash

   isaac_deploy_trt_plugin check --onnx-dir path/to/export_dir --strict
   isaac_deploy_trt_plugin check --onnx-dir path/to/export_dir --tensorrt 10.16 --platform orin --strict
   isaac_deploy_trt_plugin optimize-dir path/to/export_dir -o path/to/export_dir_trt
   isaac_deploy_trt_plugin optimize IN.onnx -o OUT.onnx --plugin BitShift=MyBitShift
   isaac_deploy_trt_plugin merge-pipeline path/to/export.yaml -o pipeline.onnx --optimize
   isaac_deploy_trt_plugin unsupported-ops
   isaac_deploy_trt_plugin minimal-layers

``check --build`` also runs a TensorRT parse and build (this requires the
``tensorrt`` Python package). ``check --strict`` exits non-zero when a catalog
or build check fails.

The minimal catalog file is
``packages/isaac_deploy_trt_plugin/tensorrt_catalogs/minimal/tensorrt_layers.json``.
Run ``isaac_deploy_trt_plugin minimal-layers`` to print the operators it lists,
split into those that a plugin can replace and those that cannot.
