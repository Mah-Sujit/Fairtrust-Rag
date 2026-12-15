
"""Prepare leakage-controlled datasets and run research ablations."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
import urllib.request

from dataclasses import asdict
from pathlib import Path

from fairtrust_rag.benchmark import (
    reset_corpus,
    reference_metrics,
    evidence_metrics,
)
from fairtrust_rag.benchmark_converters import (
    convert_hotpotqa,
    convert_squad_v2,
    question_key,
    read_jsonl,
    write_jsonl,
    sample_cases,
)
from fairtrust_rag.chunking_ablation import (
    reset_sentence_corpus,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.dataset_splitter import (
    split_dataset,
    summarize_splits,
    validate_splits,
)
from fairtrust_rag.models import Chunk, SearchResult
from fairtrust_rag.research_metrics import summarize_results
from fairtrust_rag.research_pipeline import (
    ResearchFairTrustRAG,
    VARIANTS,
)


def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("x", encoding="utf-8") as handle:

        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def case_keys(case):

    return {
        "id:" + case["case_id"],

        "question:" + question_key(case["question"]),

        *(
            "group:" + key
            for key in case["split_group_keys"]
        ),
    }


def prepare(args):

    raw = Path(args.raw)

    pilot = Path(args.pilot)

    output = Path(args.output)

    if output.exists():

        raise ValueError(
            f"Output directory already exists: {output}"
        )

    excluded = set()

    pilot_hashes = {}

    # Exclude all pilot partitions, not only the
    # ten questions used in early experiments.
    for name in ("train", "validation", "test"):

        path = pilot / f"{name}.jsonl"

        if not path.is_file():

            raise ValueError(
                f"Missing pilot partition: {path}"
            )

        pilot_hashes[name] = sha256_file(path)

        for row in read_jsonl(path):

            excluded.update(
                case_keys(row)
            )

    hotpot_path = (
        raw / "hotpot_dev_distractor_v1.json"
    )

    squad_path = raw / "dev-v2.0.json"

    hotpot = convert_hotpotqa(hotpot_path)

    squad = convert_squad_v2(squad_path)

    clean_hotpot = [
        case for case in hotpot
        if not case_keys(case) & excluded
    ]

    clean_squad = [
        case for case in squad
        if not case_keys(case) & excluded
    ]

    selected = sample_cases(
        clean_hotpot,
        clean_squad,
        hotpot_count=args.hotpot_count,
        squad_count=args.squad_count,
        seed=args.seed,
    )

    splits = split_dataset(
        selected,
        seed=args.seed,
    )

    validate_splits(splits)

    if any(
        case_keys(case) & excluded

        for records in splits.values()

        for case in records
    ):

        raise ValueError("Pilot overlap detected")

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    hashes = {}

    for name, records in splits.items():

        path = output / f"{name}.jsonl"

        write_jsonl(
            path,
            records,
        )

        hashes[name] = sha256_file(path)

    manifest = {
        "schema": "fairtrust_research_dataset_v1",

        "seed": args.seed,

        "pilot_hashes": pilot_hashes,

        "raw_sha256": {
            hotpot_path.name: sha256_file(hotpot_path),
            squad_path.name: sha256_file(squad_path),
        },

        "excluded_hotpot_cases": (
            len(hotpot) - len(clean_hotpot)
        ),

        "excluded_squad_cases": (
            len(squad) - len(clean_squad)
        ),

        "split_sha256": hashes,

        "split_counts": {
            name: len(rows)
            for name, rows in splits.items()
        },

        "summary": summarize_splits(splits),
    }

    write_json(
        output / "manifest.json",
        manifest,
    )

    print(json.dumps(manifest, indent=2))


def source_fingerprint():

    package = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "fairtrust_rag"
    )

    digest = hashlib.sha256()

    for path in sorted(package.rglob("*.py")):

        digest.update(
            str(path.relative_to(package)).encode()
        )

        digest.update(b"\0")

        digest.update(path.read_bytes())

        digest.update(b"\0")

    digest.update(
        Path(__file__).read_bytes()
    )

    return digest.hexdigest()


def package_versions():

    versions = {}

    for name in (
        "torch",
        "transformers",
        "sentence-transformers",
        "numpy",
    ):

        try:

            versions[name] = (
                importlib.metadata.version(name)
            )

        except importlib.metadata.PackageNotFoundError:

            versions[name] = None

    return versions


def git_revision():

    try:

        return {
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                text=True,
            ).strip(),

            "dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    text=True,
                ).strip()
            ),
        }

    except (
        OSError,
        subprocess.SubprocessError,
    ):

        return {
            "revision": None,
            "dirty": None,
        }


def ollama_digests(settings, judge_model):

    url = settings.ollama_url.rstrip("/") + "/api/tags"

    with urllib.request.urlopen(
        url,
        timeout=30,
    ) as response:

        payload = json.loads(
            response.read().decode("utf-8")
        )

    available = {
        item["name"]: item.get("digest")

        for item in payload.get("models", [])

        if "name" in item
    }

    required = (
        settings.ollama_model,
        judge_model,
    )

    if any(
        not available.get(model)
        for model in required
    ):

        raise ValueError(
            "Required Ollama models are not available"
        )

    return {
        model: available[model]
        for model in required
    }


def signature(
    pipeline,
    source_sha,
    models,
    versions,
):

    data = {
        "schema": "fairtrust_research_v1",

        "variant": pipeline.variant,

        "settings": asdict(pipeline.settings),

        "judge_model": pipeline.judge_model,

        "atomic_enabled": (
            pipeline.atomic_decomposition_enabled
        ),

        "source_sha256": source_sha,

        "ollama_digests": models,

        "package_versions": versions,
    }

    return hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def make_evidence(identifier, text):

    return SearchResult(
        chunk=Chunk(
            chunk_id=identifier,
            document_id=identifier,
            text=text,
            source="synthetic_control",
        ),
        score=1.0,
    )


def run_controls(pipeline):

    contradiction_controls = [
        (
            "same_subject_negation",
            "Alice Morgan is a doctor.",
            "Alice Morgan is not a doctor.",
            "contradicted",
        ),
        (
            "different_birth_year",
            "Alice Morgan was born in 1985.",
            "Alice Morgan was born in 1990.",
            "contradicted",
        ),
        (
            "different_subject",
            "Alice Morgan is a doctor.",
            "Daniel Brooks is a lawyer.",
            "supported",
        ),
        (
            "different_time",
            "In 2010, Alice Morgan was a student.",
            "In 2020, Alice Morgan was a doctor.",
            "supported",
        ),
        (
            "pronoun_same_subject",
            "Alice Morgan is a doctor.",
            "Alice Morgan works at a school. "
            "She is not a doctor.",
            "contradicted",
        ),
        (
            "pronoun_different_subject",
            "Alice Morgan is a doctor.",
            "Emily Clarke works at a school. "
            "She is not a doctor.",
            "supported",
        ),
    ]

    results = []

    for name, claim, other, expected in contradiction_controls:

        evidence = [
            make_evidence("c1", claim),

            make_evidence("c2", other),
        ]

        result = pipeline.verifier.verify(
            [claim],
            evidence,
        )[0]

        results.append({
            "name": name,

            "component": "claim_verifier",

            "expected": expected,

            "observed": result.status,

            "correct": result.status == expected,
        })

    if pipeline.use_independent_checks:

        quality_controls = [
            (
                "correct_answer",
                "When did Atlas open?",
                "Atlas opened in 2010.",
                "Atlas opened in 2010.",
                True,
            ),
            (
                "unsupported_premise",
                "Apart from its mathematics school, "
                "what other school does Atlas operate?",
                "Atlas operates a computing school.",
                "Atlas operates a computing school "
                "and an engineering school.",
                False,
            ),
            (
                "incomplete_answer",
                "In which city and year did Atlas open?",
                "Atlas opened in 2010.",
                "Atlas opened in London in 2010.",
                False,
            ),
        ]

        for name, question, answer, text, expected in quality_controls:

            checks = (
                pipeline.independent_evaluator.evaluate(
                    question=question,

                    answer=answer,

                    direct_answer=None,

                    citations=["c1"],

                    evidence=[
                        make_evidence("c1", text)
                    ],
                )
            )

            valid = all(
                check.valid
                for check in checks.values()
            )

            observed = all(
                check.valid and check.passed
                for check in checks.values()
            )

            results.append({
                "name": name,

                "component": "independent_checks",

                "expected": expected,

                "observed": observed,

                "correct": valid and observed == expected,

                "checks": {
                    key: check.to_dict()
                    for key, check in checks.items()
                },
            })

    return results


def run_case(
    pipeline,
    case,
    configuration_signature,
):

    start = time.perf_counter()

    if pipeline.variant == "character_chunks":

        indexed = reset_corpus(
            pipeline,
            case["contexts"],
        )

    else:

        indexed = reset_sentence_corpus(
            pipeline,
            case["contexts"],
        )

    indexing_ms = (
        time.perf_counter() - start
    ) * 1000

    start = time.perf_counter()

    report = pipeline.ask(
        case["question"]
    ).to_dict()

    inference_ms = (
        time.perf_counter() - start
    ) * 1000

    return {
        **report,

        "case_id": case["case_id"],

        "source_dataset": case["source_dataset"],

        "experimental_split": case["experimental_split"],

        "split_group_keys": case["split_group_keys"],

        "contexts": case["contexts"],

        "supporting_documents": case["supporting_documents"],

        "reference_answers": case["reference_answers"],

        "expected_decision": case["expected_decision"],

        "configuration_signature": configuration_signature,

        "indexed_chunks": indexed,

        "indexing_latency_ms": indexing_ms,

        "inference_latency_ms": inference_ms,

        "error_label": None,

        "label_source": None,

        **reference_metrics(
            report["answer"],
            case["reference_answers"],
        ),

        **evidence_metrics(
            report["retrieved"],
            case["supporting_documents"],
        ),
    }


def validate_frozen_run(args, dataset, cases):

    if args.split == "train":

        return None

    if args.limit is not None:

        raise ValueError(
            "Evaluate the complete holdout partition"
        )

    if not args.freeze:

        raise ValueError(
            "Validation/test requires --freeze "
            "with a completed training experiment"
        )

    manifest_path = dataset.parent / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if (
        manifest.get("schema")
        != "fairtrust_research_dataset_v1"

        or manifest["split_sha256"][args.split]
        != sha256_file(dataset)
    ):

        raise ValueError(
            "Holdout dataset manifest mismatch"
        )

    frozen = json.loads(
        Path(args.freeze).read_text(
            encoding="utf-8"
        )
    )

    if frozen.get("experimental_split") != "train":

        raise ValueError(
            "Freeze file must be a training experiment"
        )

    training_variants = frozen["results"]

    if not training_variants:

        raise ValueError("Empty freeze file")

    first = next(iter(training_variants.values()))

    training_keys = set()

    for row in first:

        training_keys.update(case_keys(row))

    if any(
        case_keys(case) & training_keys
        for case in cases
    ):

        raise ValueError(
            "Training/holdout overlap detected"
        )

    return frozen


def run(args):

    output = Path(args.output)

    if output.exists():

        raise ValueError(
            f"Output already exists: {output}"
        )

    dataset = Path(args.dataset)

    cases = read_jsonl(dataset)

    if args.limit is not None:

        if args.limit < 1:
            raise ValueError("Invalid case limit")

        cases = cases[:args.limit]

    if not cases:

        raise ValueError("No benchmark cases")

    if any(
        case["experimental_split"] != args.split
        for case in cases
    ):

        raise ValueError("Incorrect dataset partition")

    validate_splits({
        args.split: cases
    })

    frozen = validate_frozen_run(
        args,
        dataset,
        cases,
    )

    settings = Settings.from_json(args.config)

    if (
        not settings.conflict_detection_enabled
        or not settings.citation_verification_enabled
        or settings.verification_provider != "nli"
    ):

        raise ValueError(
            "Required reliability gates are disabled"
        )

    variants = list(dict.fromkeys(args.variants))

    versions = package_versions()

    source_sha = source_fingerprint()

    models = ollama_digests(
        settings,
        args.judge_model,
    )

    results = {}

    controls = {}

    signatures = {}

    for variant in variants:

        print(f"\n{'=' * 70}")

        print("VARIANT:", variant)

        pipeline = ResearchFairTrustRAG(
            settings=settings,

            variant=variant,

            judge_model=args.judge_model,
        )

        config_signature = signature(
            pipeline,
            source_sha,
            models,
            versions,
        )

        if frozen is not None:

            if (
                frozen["configuration_signatures"].get(
                    variant
                )
                != config_signature
            ):

                raise ValueError(
                    f"Frozen configuration changed: {variant}"
                )

        signatures[variant] = config_signature

        controls[variant] = run_controls(pipeline)

        print(
            "Controls:",
            sum(
                row["correct"]
                for row in controls[variant]
            ),

            "/",

            len(controls[variant]),
        )

        rows = []

        for index, case in enumerate(cases, start=1):

            row = run_case(
                pipeline,
                case,
                config_signature,
            )

            rows.append(row)

            print(
                f"{index}/{len(cases)}",
                row["decision"],
                case["case_id"],
            )

        results[variant] = rows

        print(
            json.dumps(
                summarize_results(rows),
                indent=2,
            )
        )

        del pipeline

    comparison = {
        variant: summarize_results(rows)

        for variant, rows in results.items()
    }

    payload = {
        "experiment": "fairtrust_research_ablation_v1",

        "experiment_only": True,

        "experimental_split": args.split,

        "dataset": str(dataset),

        "dataset_sha256": sha256_file(dataset),

        "source_sha256": source_sha,

        "model_digests": models,

        "package_versions": versions,

        "platform": platform.platform(),

        "git": git_revision(),

        "configuration_signatures": signatures,

        "settings": asdict(settings),

        "judge_model": args.judge_model,

        "controls": controls,

        "comparison": comparison,

        "results": results,
    }

    write_json(output, payload)

    print("\nRESEARCH SUMMARY")

    print(json.dumps(comparison, indent=2))

    print(f"\nSaved to: {output}")


def main():

    parser = argparse.ArgumentParser(
        description="FairTrust-RAG research experiments"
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
        "--pilot",
        default="data/benchmarks/pilot_100",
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

    run_parser = commands.add_parser("run")

    run_parser.add_argument(
        "--config",
        default="configs/qwen.json",
    )

    run_parser.add_argument(
        "--judge-model",
        default="llama3.2:3b",
    )

    run_parser.add_argument(
        "--dataset",
        required=True,
    )

    run_parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="train",
    )

    run_parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=["full", "previous_pipeline"],
    )

    run_parser.add_argument(
        "--limit",
        type=int,
    )

    run_parser.add_argument(
        "--freeze",
    )

    run_parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    if args.command == "prepare":

        prepare(args)

    else:

        run(args)


if __name__ == "__main__":

    main()
