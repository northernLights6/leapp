#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""List ONNX operators the thin TensorRT catalog marks unsupported.

Kept free of ``onnx`` imports so it runs without the ONNX package installed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaac_deploy_trt_plugin.tensorrt_onnx_ops import (
    format_unsupported_onnx_op_report,
    load_unsupported_onnx_op_report,
    unsupported_onnx_op_report,
)


def add_unsupported_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tensorrt",
        default=None,
        help=(
            "TensorRT release for the catalog (for example 10.16 or 11.2). "
            "Default: the minimal catalog, operators unsupported in any release."
        ),
    )
    parser.add_argument(
        "--platform",
        default=None,
        help="Platform for a --tensorrt release: x86, orin, thor, or dgx (default: x86)",
    )
    parser.add_argument(
        "--cuda",
        default=None,
        help="CUDA version used to pick a catalog with --tensorrt (for example 13.2)",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="Catalog JSON (tensorrt_catalogs/...json) instead of a release lookup",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON",
    )


def run_unsupported(args: argparse.Namespace) -> int:
    if args.catalog:
        path = os.path.abspath(os.path.expanduser(args.catalog))
        if not os.path.isfile(path):
            print(f"error: catalog not found: {path}", file=sys.stderr)
            return 2
        try:
            report = load_unsupported_onnx_op_report(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        try:
            report = unsupported_onnx_op_report(
                args.tensorrt,
                cuda=args.cuda,
                platform=args.platform,
            )
        except (KeyError, FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_unsupported_onnx_op_report(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="List ONNX operators the thin TensorRT catalog marks unsupported",
    )
    add_unsupported_arguments(parser)
    return run_unsupported(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
