# isaac_deploy_trt_plugin

Standalone GraphSurgeon toolkit that applies the same TensorRT ONNX optimizations
used in LEAPP, without depending on LEAPP export/tracing. It is the **plugin**
sibling of `isaac_deploy_trt`: same commands, same layout, but a thinner
catalog and a drop-in TensorRT plugin node in place of each unsupported layer.

Given an ONNX file (or a directory of them), it:

1. Detects TensorRT-hostile patterns, including ONNX ops the thin catalog lists
   as unsupported
2. Rewrites them in-graph, swapping each unsupported op for a plugin node
3. **Keeps graph input/output names, dtypes, and shapes** so Triton / DAG
   bindings do not need renaming

This repo **does not download models**. Point the CLI at ONNX you already have
(for GR00T Apple PnP, that is typically a Hugging Face LEAPP export dir).

It does **not** freeze GR00T backbone grid tensors or build `.plan` files.
Use ``merge-pipeline`` (below) to inline a LEAPP DAG for one Isaac
``TensorRTNode``. That is not a substitute for ``trtexec``.

## Rewrites

The first three rows match the TensorRT optimize pass in LEAPP.

| Pattern | Change |
|---|---|
| Intermediate `Cast` to UINT8 | Cast to INT32 instead |
| `Resize` with `antialias != 0` | Set `antialias=0` |
| `Reshape` to rank > 8 | Drop extent-1 axes; remap following `Transpose` perms |
| Any op in the catalog's `onnx_unsupported` list | Same node, `op_type` swapped to a plugin (`<Op>_TRT`) |

### Drop-in plugin replacement

A node whose `op_type` is in `onnx_unsupported` keeps its **name, inputs,
outputs, and original attributes**. Only `op_type` changes, to the plugin
creator name, and two attributes are added:

```
BitShift(x, z) {direction="LEFT"}
  -> BitShift_TRT(x, z) {direction="LEFT", plugin_version="1", plugin_namespace=""}
```

TensorRT's ONNX parser resolves the node to the registered plugin creator of
that name. **You supply the plugin implementation.** This tool only rewrites
the ONNX. Override the plugin per op with `--plugin`:

```bash
isaac_deploy_trt_plugin optimize IN.onnx -o OUT.onnx \
  --plugin BitShift=MyBitShift:2:my_namespace
```

`OP=NAME[:VERSION[:NAMESPACE]]` repeats for several ops, and it also replaces
`OP` when the catalog does not list it as unsupported.

Operators with non-tensor inputs or outputs (`Sequence*`, `Optional*`,
`String*`, `ConcatFromSequence`, `SplitToSequence`, `RegexFullMatch`) cannot
become a plugin node. They stay in the graph and `check` still reports them.

Graphs without those patterns are **copied** (plus `.onnx.data` sidecars). Output
must be a different path than the input.

This tree lives under `packages/isaac_deploy_trt_plugin`, parallel to
`packages/leapp-visualization`. It keeps its own `pyproject.toml` so it can be
installed on its own; LEAPP still imports it as `isaac_deploy_trt_plugin`.

## Install

From the LEAPP repository root:

```bash
pip install -e ./packages/isaac_deploy_trt_plugin
# or with tests:
pip install -e "./packages/isaac_deploy_trt_plugin[dev]"
```

---

## Commands

### Optimize one file

```bash
isaac_deploy_trt_plugin optimize IN.onnx -o OUT.onnx

# TensorRT 10.16, Jetson Orin catalog
isaac_deploy_trt_plugin optimize IN.onnx -o OUT.onnx --tensorrt 10.16 --platform orin
```

Example (the only Apple PnP node that currently needs surgery):

```bash
isaac_deploy_trt_plugin optimize \
  /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx/preprocess_video.onnx \
  -o /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx_surgeon/preprocess_video.onnx
```

### Optimize a directory into another folder

Copies every `*.onnx` (and matching `.onnx.data`) into `-o`. Only graphs that
hit the three patterns above are edited.

`-o` **must not** be the input directory.

```bash
isaac_deploy_trt_plugin optimize-dir INPUT_DIR -o OUTPUT_DIR --tensorrt 10.16 --platform orin
```

``--tensorrt`` and ``--platform`` select the operator catalog, the same way
they do for ``check``. Plugin replacement runs only for operators that
catalog marks unsupported. UINT8 Cast, Resize antialias, and Reshape rank
edits still run. ``--platform`` is ``x86``, ``orin``, ``thor``, or ``dgx``, and applies with ``--tensorrt``.
Omitting ``--tensorrt`` uses the minimal catalog, the operators unsupported
on any checked-in TensorRT release. ``merge-pipeline --optimize`` uses that
same default.

GR00T Apple PnP LEAPP pack:

```bash
isaac_deploy_trt_plugin optimize-dir \
  /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx \
  -o /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx_surgeon
```

For `nvidia/GR00T-N1.7-ApplePnP-V1` as exported today:

| File | Surgeon |
|---|---|
| `preprocess_video.onnx` | optimize (UINT8 Cast, Resize antialias, rank-9 Reshape) |
| `preprocess_state.onnx` | copy |
| `backbone.onnx` | copy |
| `action_head.onnx` | copy |
| `decode_action.onnx` | copy |

YAML (`exported_leapp.yaml`) is **not** copied by `optimize-dir`. Copy it
yourself if you need a full deploy tree.

### List ONNX operators TensorRT does not support

Prints the thin catalog (derived from onnx-tensorrt `operators.md`). No ONNX
file and no Triton / ONNX Runtime install. With no flags this is the minimal
catalog. `check`, `optimize`, and `merge-pipeline --optimize` use the minimal
catalog unless `--tensorrt` or `--catalog` is set. Each row shows the plugin
name that replaces the op.

```bash
isaac_deploy_trt_plugin unsupported-ops
isaac_deploy_trt_plugin unsupported-ops --json
isaac_deploy_trt_plugin unsupported-ops --tensorrt 10.16 --platform thor
isaac_deploy_trt_plugin unsupported-ops \
  --catalog tensorrt_catalogs/v11.2/tensorrt_layers_cuda132.json
```

Standalone script (same flags):

```bash
python scripts/list_unsupported_onnx_ops.py
```

### Check ONNX ops against the catalog

Static check: ops in the graph vs the thin unsupported-op catalog.
Detection still runs on the ONNX file. A node is flagged when its `op_type`
is listed unsupported; an op the catalog does not list counts as supported.
Does **not** optimize files. With no version flag, the minimal catalog is used:
an operator counts as unsupported when any checked-in TensorRT release or
platform lists it. `--tensorrt` loads that release from
`tensorrt_catalogs/` (`10.16` and `v10.16` both work). `--platform` selects
`x86`, `orin`, `thor`, or `dgx` for that release. `--catalog` points at one JSON
file and replaces the version flags.

Does **not** catch UINT8 Cast / Resize antialias / rank-9 Reshape. Those only
show up with TensorRT parse (`--build`) or `trtexec`.

```bash
# one file
isaac_deploy_trt_plugin check --onnx PATH.onnx

# every .onnx in a folder
isaac_deploy_trt_plugin check --onnx-dir DIR

# exit 1 if any file fails the catalog check
isaac_deploy_trt_plugin check --onnx-dir DIR --strict

# also TensorRT parse/build (needs TensorRT installed)
isaac_deploy_trt_plugin check --onnx-dir DIR --build

# TensorRT 10.16 catalog, Jetson Orin overlay
isaac_deploy_trt_plugin check --onnx PATH.onnx --tensorrt 10.16 --platform orin --strict
```

Examples:

```bash
isaac_deploy_trt_plugin check --onnx-dir \
  /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx

isaac_deploy_trt_plugin check --onnx-dir \
  /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx_surgeon \
  --strict
```

### Merge a LEAPP DAG into one ONNX file (TensorRTNode, no Triton)

Isaac ROS ``TensorRTNode`` loads a **single** engine. LEAPP export is still
one ONNX per node. This inlines ``pipeline.data_flow`` (fan-out included) into
one graph. ``feedback_flow`` tensors stay as extra I/O (previous tick).
Colliding input/output names rename the input to ``_in_<name>``.

Weights stay external; ``.onnx.data`` files are **symlinked** next to the
merged protobuf (does not load the 6 GB GR00T backbone into RAM). Tools that
refuse linked data files, such as `onnx.checker.check_model(path)`, need real
copies of the `.onnx.data` files next to the merged model.

The merged graph declares one opset, the highest of its parts. A part that was
exported at a lower opset is converted to it first with
`onnx.version_converter`, so its nodes keep their meaning. Without that, for
example, `ReduceMean` nodes from an opset-17 part (`axes` as an attribute)
would be invalid in an opset-18 graph. This works on the protobuf only and
does not load the weights. If the converter cannot handle a part, the merge
logs a warning and keeps that part as it was.

```bash
isaac_deploy_trt_plugin merge-pipeline EXPORTED.yaml -o pipeline.onnx
```

``--optimize`` applies the GraphSurgeon TensorRT edits to each subgraph before
merge (needed if you have not already run ``optimize-dir``). With no
``--tensorrt`` flag it uses the minimal catalog, the same default as
``check`` and ``optimize``.

``--model-dir`` defaults to the YAML directory. ``--yaml-out`` overrides the
sibling ``pipeline.yaml`` (TensorRTNode ``input_tensor_names`` /
``output_tensor_names``).

Standalone script (same flags after the YAML path):

```bash
python scripts/merge_pipeline.py EXPORTED.yaml -o pipeline.onnx --optimize
```

GR00T Apple PnP (rewritten video preprocess + merge):

```bash
isaac_deploy_trt_plugin merge-pipeline \
  /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx/exported_leapp.yaml \
  --model-dir /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_onnx \
  -o /mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_pipeline/pipeline.onnx \
  --optimize
```

Then build the engine on the target GPU:

```bash
trtexec \
  --onnx=/mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_pipeline/pipeline.onnx \
  --saveEngine=/mnt/sdb2/workspaces/leapp/gr00t-leapp-export/apple_pnp_pipeline/pipeline.plan \
  --fp16 --memPoolSize=workspace:8192 --skipInference
```

Pass ``engine_file_path`` plus the name lists from ``pipeline.yaml`` into
``TensorRTNode``. This path is Triton-free.

Prefer a **frozen-grid** backbone export if TensorRT classifies
``image_grid_thw`` as a shape tensor (Triton TRT backend also rejects that;
``TensorRTNode`` is different, but freezing still avoids a bad binding).

Do not run this merge on a small machine if you intend to *inline* every
weight into one file; this implementation does not do that. ``trtexec`` on
the full GR00T DAG still needs a large workspace.

### Build one thin catalog from operators.md

```bash
isaac_deploy_trt_plugin catalog --operators-md operators.md \
  --releases v11.2,v11.1 -o trt_catalog.json
```

### Generate per-release / per-platform catalogs

Writes JSON under `-o`, one database directory per release tag. Platform
overlays are **not** a live GPU query. The same generator is available as
`generate-tensorrt-plugin-catalogs`.

Default platforms are Isaac Debian pockets:

| Key | Isaac dist | Hardware |
|---|---|---|
| `noble` | `noble` | Ubuntu 24.04 amd64 dGPU (same overlay as `x86`) |
| `noble-fastos` | `noble-fastos` | DGX Spark / FastOS ARM (not JetPack) |
| `noble-jetpack` | `noble-jetpack` | Jetson Orin + Thor / JetPack 7.2, TensorRT 10.16 |

SKU overlays `x86`, `orin`, `thor`, `dgx` still work (`orin` is Orin-accurate;
`noble-jetpack` is the union pocket and keeps Thor dtypes). Aliases: `amd64` →
`noble`, `spark` → `noble-fastos`, `jetson`/`jp7` → `noble-jetpack`.

```bash
isaac_deploy_trt_plugin generate -o tensorrt_catalogs --print-summary \
  --platforms noble,noble-fastos,noble-jetpack \
  --releases v10.15,v10.16,v11.2
```

### Thin catalogs

The catalog is thinner in two ways:

- **Only unsupported op names.** Each release holds a single
  `onnx_unsupported` list. The per-op type tables, restrictions, NvInfer
  data types, and native `tensorrt_layers` of `isaac_deploy_trt` are gone,
  as are the Markdown copies.
- **Only a few recent releases.** The checked-in set is `v10.15`, `v10.16`,
  and `v11.2` (which also covers `v11.0` and `v11.1`), on `x86`, `orin`,
  `thor`, and `dgx`.

Each release is one combined file that holds every platform. The shared
`onnx_unsupported` list applies to each platform. A platform gets its own list
only when it differs, which the generator checks automatically:

```
tensorrt_catalogs/index.json                       # release_to_database
tensorrt_catalogs/v11.2/tensorrt_layers_cuda132.json
tensorrt_catalogs/minimal/tensorrt_layers.json
```

```json
{
  "cuda": "13.2",
  "supported_releases": ["v11.0", "v11.1", "v11.2"],
  "onnx_unsupported": ["AffineGrid", "Bernoulli", "BitShift", "..."],
  "platforms": {
    "dgx":  {"tensorrt": "TensorRT 10.15+ (Spark/GB10) or TensorRT 11.x on DGX B200-class x86"},
    "orin": {"tensorrt": "TensorRT 10.x from JetPack (TensorRT 11.2.1 does not support JetPack)"},
    "thor": {"tensorrt": "TensorRT 10.13-10.15.x from JetPack (not TensorRT 11.2.1)"},
    "x86":  {"tensorrt": "TensorRT 10.13+ or 11.x (11.2.1 packages built against CUDA 13.3, compatible with CUDA 13.x)"}
  }
}
```

A platform entry gets its own `onnx_unsupported` list only when it differs from
the shared one. Today no platform differs, so every entry has only a
`tensorrt` description. `--platform` picks an entry from `platforms` (default
`x86`).

Look up a GitHub tag in `release_to_database`, then open that directory.
A platform marks an op unsupported when `operators.md` lists it `N`, or when
every dtype it lists is unavailable on that platform (for example FP4-only on
Orin). Files written in the older one-file-per-platform layout still load
through `--catalog`.

Re-thin an existing `isaac_deploy_trt` catalog tree to chosen releases:

```bash
isaac_deploy_trt_plugin thin ../isaac_deploy_trt/tensorrt_catalogs \
  -o tensorrt_catalogs --releases v10.15,v10.16,v11.2
```

The minimal catalog is `tensorrt_catalogs/minimal/tensorrt_layers.json`.
It is the default for `check`, `optimize`, `optimize-dir`, and
`merge-pipeline --optimize` when `--tensorrt` is omitted. Its
`onnx_unsupported` is the **union** across every checked-in release and
platform. It is split into two lists:

- `plugin_replaceable`: ops a plugin node can replace (tensor inputs and outputs).
- `plugin_blocked`: sequence, optional and string ops that stay unsupported.

```bash
isaac_deploy_trt_plugin minimal-layers
isaac_deploy_trt_plugin minimal-layers -o tensorrt_catalogs/minimal/tensorrt_layers.json
```

There are no public `v11.3` / `v11.4` tags. Latest OSS 11.x tags are `v11.0`,
`v11.1`, `v11.2`.

---

## Python

These helpers are what `optimize` and `optimize-dir` call.

```python
from isaac_deploy_trt_plugin import rewrite_onnx_file, rewrite_directory

rewrite_onnx_file("preprocess_video.onnx", "preprocess_video_trt.onnx")
rewrite_directory("in_dir", "out_dir")

# choose the plugin for one op
rewrite_onnx_file("in.onnx", "out.onnx", plugins={"BitShift": "MyBitShift"})
```

## Use with LEAPP

The LEAPP tracing package runs the same rewrites on an exported graph. After
`compile_graph()`:

```python
import leapp

leapp.compile_graph()
leapp.optimize_graph(trt_compatible=True)                      # minimal catalog
leapp.optimize_graph(trt_compatible=True, trt_version="10.16") # one release
```

`optimize_graph()` uses the default `<Op>_TRT` plugin names. To choose other
names, use the CLI `--plugin` option or the Python `plugins=` argument above.

Its numerical check runs in ONNX Runtime, which cannot load plugin nodes. A file
with plugin nodes is therefore checked on a copy where each plugin node is back
to the op it replaced. That covers the rest of the graph but not the plugin
nodes themselves, which only TensorRT can run.
The full workflow, validation, and return value are in
[`docs/source/guides/optimization.rst`](../../docs/source/guides/optimization.rst).
```

## What this is not

- Not a Hugging Face downloader (source ONNX stays in the export dir)
- Not a substitute for `trtexec` (always build-check on the target GPU)
- Not Isaac ROS / Triton launch (`merge-pipeline` only writes ONNX + YAML)

## Origin

Based on the TensorRT ONNX preparation in NVIDIA LEAPP
(`leapp.backends.onnx_graph_surgery` / `align_leapp_export_for_tensorrt`),
Apache-2.0. Unsupported ops are handled by plugin replacement here, not the
decompositions used there.
