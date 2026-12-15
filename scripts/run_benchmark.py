
"""Prepare and run reproducible QA experiments."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys

from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import (
    PackageNotFoundError,
    version,
)
from pathlib import Path

from fairtrust_rag.advanced_pipeline import (
    AdvancedFairTrustRAG,
)
from fairtrust_rag.benchmark import (
    run_case,
    summarize_benchmark,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.benchmark_converters import (
    convert_hotpotqa,
    convert_squad_v2,
    read_jsonl,
    sample_cases,
    write_jsonl,
)
from fairtrust_rag.dataset_splitter import (
    split_dataset,
    summarize_splits,
)
from fairtrust_rag.pipeline import FairTrustRAG


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def write_json(path, payload):

    with Path(path).open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def environment_metadata():

    packages = {}

    for package in (
        "sentence-transformers",
        "transformers",
        "torch",
        "numpy",
    ):

        try:

            packages[package] = version(package)

        except PackageNotFoundError:

            packages[package] = None

    try:

        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()

        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
            ).strip()
        )

    except (OSError, subprocess.SubprocessError):

        revision = None
        dirty = None

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git_revision": revision,
        "working_tree_dirty": dirty,
    }


def prepare(args):

    raw = Path(args.raw)

    hotpot_path = (
        raw / "hotpot_dev_distractor_v1.json"
    )

    squad_path = raw / "dev-v2.0.json"

    hotpot = convert_hotpotqa(
        hotpot_path
    )

    squad = convert_squad_v2(
        squad_path
    )

    cases = sample_cases(
        hotpot,
        squad,
        hotpot_count=args.hotpot_count,
        squad_count=args.squad_count,
        seed=args.seed,
    )

    splits = split_dataset(
        cases,
        seed=args.seed,
    )

    output = Path(args.output)

    # A new directory for every dataset version.
    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    for name, records in splits.items():

        write_jsonl(
            output / f"{name}.jsonl",
            records,
        )

    manifest = {
        "seed": args.seed,

        "official_source_splits": (
            "public development sets"
        ),

        "evaluation_protocol": (
            "isolated supplied context"
        ),

        "source_files": {
            hotpot_path.name: sha256_file(hotpot_path),
            squad_path.name: sha256_file(squad_path),
        },

        "split_files": {
            f"{name}.jsonl": sha256_file(
                output / f"{name}.jsonl"
            )
            for name in splits
        },

        "summary": summarize_splits(splits),
    }

    write_json(
        output / "manifest.json",
        manifest,
    )

    print(
        json.dumps(
            manifest,
            indent=2,
        )
    )


def run(args):

    settings = Settings.from_json(
        args.config
    )

    cases = read_jsonl(args.dataset)

    if args.limit is not None:

        if args.limit < 1:
            raise ValueError("--limit must be positive")

        cases = cases[:args.limit]

    if not cases:
        raise ValueError("No benchmark questions")

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = output.with_suffix(
        ".summary.json"
    )

    if output.exists() or summary_path.exists():
        raise FileExistsError(
            f"Benchmark output already exists: {output}"
        )

    pipeline_class = (
        AdvancedFairTrustRAG
        if args.pipeline == "advanced"
        else FairTrustRAG
    )

    pipeline = pipeline_class(settings)

    results = []

    with output.open(
        "x",
        encoding="utf-8",
    ) as handle:

        for index, case in enumerate(cases, 1):

            result = run_case(
                pipeline,
                case,
            )

            results.append(result)

            handle.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )

            handle.flush()

            print(
                f"{index}/{len(cases)} "
                f"{case['case_id']}: "
                f"{result['decision']}"
            )

    grouped = defaultdict(list)

    for row in results:

        grouped[row["source_dataset"]].append(row)

    summary = {
        "pipeline": args.pipeline,

        "settings": asdict(settings),

        "dataset_path": args.dataset,

        "dataset_sha256": sha256_file(
            args.dataset
        ),

        "environment": environment_metadata(),

        "case_ids": [
            row["case_id"]
            for row in results
        ],

        "summary": summarize_benchmark(results),

        "by_dataset": {
            name: summarize_benchmark(rows)
            for name, rows in grouped.items()
        },
    }

    write_json(
        summary_path,
        summary,
    )

    print("\nBENCHMARK SUMMARY")

    print(
        json.dumps(
            summary["summary"],
            indent=2,
        )
    )

    print(f"\nResults: {output}")

    print(f"Summary: {summary_path}")


def main():

    parser = argparse.ArgumentParser(
        description="FairTrust-RAG benchmark runner"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    prepare_parser = commands.add_parser("prepare")

    prepare_parser.add_argument(
        "--raw",
        default="data/raw",
    )

    prepare_parser.add_argument(
        "--output",
        required=True,
    )

    prepare_parser.add_argument(
        "--hotpot-count",
        type=int,
        default=500,
    )

    prepare_parser.add_argument(
        "--squad-count",
        type=int,
        default=500,
    )

    prepare_parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    prepare_parser.set_defaults(
        handler=prepare
    )

    run_parser = commands.add_parser("run")

    run_parser.add_argument(
        "--dataset",
        required=True,
    )

    run_parser.add_argument(
        "--config",
        default="configs/default.json",
    )

    run_parser.add_argument(
        "--pipeline",
        choices=["baseline", "advanced"],
        default="advanced",
    )

    run_parser.add_argument(
        "--output",
        required=True,
    )

    run_parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    run_parser.set_defaults(
        handler=run
    )

    args = parser.parse_args()

    args.handler(args)


if __name__ == "__main__":
    main()
