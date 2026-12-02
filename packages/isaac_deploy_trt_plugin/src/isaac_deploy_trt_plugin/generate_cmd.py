#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""CLI helpers for generating thin TensorRT unsupported-op catalogs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaac_deploy_trt_plugin.platform_catalog import (
    DEFAULT_OPERATORS_MD_URL,
    DEFAULT_PLATFORMS,
    TARGET_CUDA,
    generate,
    resolve_platform_name,
    thin_catalog_dir,
)


def add_generate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-o",
        "--output",
        default="tensorrt_catalogs",
        help="Directory for per-platform JSON catalogs",
    )
    parser.add_argument(
        "--platforms",
        default=",".join(DEFAULT_PLATFORMS),
        help="Comma-separated subset: noble,noble-fastos,noble-jetpack "
        "(SKU aliases: x86,orin,thor,dgx)",
    )
    parser.add_argument(
        "--operators-md",
        default=None,
        help="Local onnx-tensorrt docs/operators.md (skip network fetch)",
    )
    parser.add_argument(
        "--operators-url",
        default=DEFAULT_OPERATORS_MD_URL,
        help="operators.md URL used when --operators-md is omitted",
    )
    parser.add_argument(
        "--releases",
        default=None,
        help=(
            "Comma-separated NVIDIA/TensorRT GitHub tags (v11.2,v10.16). "
            "Each tag gets its own database directory."
        ),
    )
    parser.add_argument(
        "--print-summary",
        action="store_true",
        help="Print unsupported counts to stdout",
    )


def run_generate(args: argparse.Namespace) -> int:
    platforms = [
        resolve_platform_name(name)
        for name in args.platforms.split(",")
        if name.strip()
    ]
    releases = []
    if args.releases:
        releases = [name.strip() for name in args.releases.split(",") if name.strip()]
    try:
        result = generate(
            platforms=platforms,
            operators_md=args.operators_md,
            operators_url=args.operators_url,
            output_dir=Path(args.output),
            releases=releases,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.print_summary:
        print(json.dumps(result["doc"], indent=2))
        for database in result.get("databases") or []:
            print(
                f"database {database['id']}: "
                f"supported_releases={database['supported_releases']}"
            )
        for catalog in result["catalogs"]:
            print(
                f"{catalog['platform']}: "
                f"{len(catalog['onnx_unsupported'])} unsupported ONNX ops"
            )
        for path in result["written"]:
            print(path)
    return 0


def add_thin_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "source",
        help="Existing isaac_deploy_trt tensorrt_catalogs directory (with index.json)",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Directory for the thin catalogs",
    )
    parser.add_argument(
        "--releases",
        default=None,
        help=(
            "Comma-separated releases to keep (for example v10.15,v10.16,v11.2). "
            "Each keeps the whole database that covers it. Default: all."
        ),
    )


def run_thin(args: argparse.Namespace) -> int:
    releases = []
    if args.releases:
        releases = [name.strip() for name in args.releases.split(",") if name.strip()]
    try:
        result = thin_catalog_dir(
            Path(args.source),
            Path(args.output),
            releases=releases,
        )
    except (KeyError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for database in result["databases"]:
        print(
            f"database {database['id']}: "
            f"supported_releases={database['supported_releases']}, "
            f"{len(database['catalogs'])} platform file(s)"
        )
    print(f"wrote {len(result['written'])} file(s) to {Path(args.output).resolve()}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Generate thin TensorRT unsupported-op catalogs for CUDA {TARGET_CUDA} "
            f"({', '.join(DEFAULT_PLATFORMS)})"
        ),
    )
    add_generate_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_generate(parse_args(argv))
