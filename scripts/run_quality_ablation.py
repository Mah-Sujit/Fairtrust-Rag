
"""Compare FairTrust-RAG answer quality configurations."""

import argparse
import hashlib
import json
import platform
import subprocess
import time

from dataclasses import asdict
from pathlib import Path

from fairtrust_rag.benchmark import (
    evidence_metrics,
    reference_metrics,
)
from fairtrust_rag.benchmark_converters import (
    read_jsonl,
)
from fairtrust_rag.chunking_ablation import (
    reset_sentence_corpus,
    summarize_chunking_results,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.models import (
    Chunk,
    SearchResult,
)
from fairtrust_rag.quality_pipeline import (
    EXPERIMENT_MODES,
    QualityFairTrustRAG,
)


QUALITY_CONTROLS = [
    {
        "name": "correct_complete_answer",

        "question": (
            "When was the Atlas laboratory opened?"
        ),

        "answer": (
            "The Atlas laboratory opened in 2010."
        ),

        "evidence": (
            "The Atlas laboratory opened in 2010."
        ),

        "expected_pass": True,
    },
    {
        "name": "supported_but_irrelevant",

        "question": (
            "When was the Atlas laboratory opened?"
        ),

        "answer": (
            "The Atlas laboratory is in London."
        ),

        "evidence": (
            "The Atlas laboratory is in London. "
            "It opened in 2010."
        ),

        "expected_pass": False,
    },
    {
        "name": "unsupported_question_premise",

        "question": (
            "Apart from its mathematics school, "
            "what other school does Atlas operate?"
        ),

        "answer": (
            "Atlas operates a computing school."
        ),

        "evidence": (
            "Atlas operates a computing school "
            "and an engineering school."
        ),

        "expected_pass": False,
    },
    {
        "name": "incomplete_answer",

        "question": (
            "In which city and year did Atlas open?"
        ),

        "answer": (
            "Atlas opened in 2010."
        ),

        "evidence": (
            "Atlas opened in London in 2010."
        ),

        "expected_pass": False,
    },
    {
        "name": "unsupported_answer",

        "question": (
            "When did Atlas open?"
        ),

        "answer": (
            "Atlas opened in 2020."
        ),

        "evidence": (
            "Atlas opened in 2010."
        ),

        "expected_pass": False,
    },
    {
        "name": "complete_two_hop_answer",

        "question": (
            "Which city is the headquarters "
            "of the company that owns Atlas?"
        ),

        "answer": (
            "Northstar owns Atlas. "
            "Northstar is headquartered in Bristol."
        ),

        "evidence": (
            "Northstar owns Atlas. "
            "Northstar is headquartered in Bristol."
        ),

        "expected_pass": True,
    },
    {
        "name": "incomplete_two_hop_answer",

        "question": (
            "Which city is the headquarters "
            "of the company that owns Atlas?"
        ),

        "answer": (
            "Northstar owns Atlas."
        ),

        "evidence": (
            "Northstar owns Atlas. "
            "Northstar is headquartered in Bristol."
        ),

        "expected_pass": False,
    },
]


def run_quality_controls(pipeline):

    rows = []

    for control in QUALITY_CONTROLS:

        evidence = SearchResult(
            chunk=Chunk(
                chunk_id="control_001",

                document_id="control_document",

                text=control["evidence"],

                source="synthetic_control",
            ),

            score=1.0,
        )

        assessment = (
            pipeline.quality_evaluator.assess(
                question=control["question"],

                answer=control["answer"],

                citations=["control_001"],

                evidence=[evidence],
            )
        )

        passed = assessment.passes(
            require_complete=True
        )

        row = {
            **control,

            "assessment": asdict(assessment),

            "observed_pass": passed,

            "correct": (
                assessment.valid
                and passed == control["expected_pass"]
            ),
        }

        rows.append(row)

        print(
            f"CONTROL {control['name']}: "
            f"{'PASS' if row['correct'] else 'FAIL'}"
        )

    return rows


def run_case(pipeline, case, mode):

    pipeline.configure(mode)

    started = time.perf_counter()

    indexed_chunks = reset_sentence_corpus(
        pipeline,
        case["contexts"],
    )

    indexing_latency = (
        time.perf_counter() - started
    ) * 1000

    started = time.perf_counter()

    report = pipeline.ask(
        case["question"]
    ).to_dict()

    inference_latency = (
        time.perf_counter() - started
    ) * 1000

    return {
        **report,

        "case_id": case["case_id"],

        "source_dataset": (
            case["source_dataset"]
        ),

        "experimental_split": (
            case["experimental_split"]
        ),

        "reference_answers": (
            case["reference_answers"]
        ),

        "expected_decision": (
            case["expected_decision"]
        ),

        "chunking_strategy": "sentence",

        "indexed_chunks": indexed_chunks,

        "indexing_latency_ms": indexing_latency,

        "inference_latency_ms": inference_latency,

        # Never assign correctness labels automatically.
        "error_label": None,

        "annotation_notes": "",

        **reference_metrics(
            report["answer"],
            case["reference_answers"],
        ),

        **evidence_metrics(
            report["retrieved"],
            case["supporting_documents"],
        ),
    }


def summarize_quality(rows):

    summary = summarize_chunking_results(
        rows
    )

    assessed = [
        row for row in rows

        if row["answer_assessment"] is not None
    ]

    summary.update({

        "pre_quality_answer_count": sum(
            row["pre_quality_decision"] == "answer"
            for row in rows
        ),

        "quality_gate_rejections": sum(
            row["pre_quality_decision"] == "answer"
            and row["decision"] == "abstain"
            for row in rows
        ),

        "quality_assessments": len(assessed),

        "invalid_assessments": sum(
            not row["answer_assessment"]["valid"]
            for row in assessed
        ),

        "relevance_failures": sum(
            not row["answer_assessment"]["relevant"]
            for row in assessed
        ),

        "premise_failures": sum(
            not row["answer_assessment"][
                "premises_supported"
            ]
            for row in assessed
        ),

        "completeness_failures": sum(
            not row["answer_assessment"]["complete"]
            for row in assessed
        ),

        "groundedness_failures": sum(
            not row["answer_assessment"]["grounded"]
            for row in assessed
        ),

        "planned_retrieval_queries": sum(
            item["stage"].startswith(
                "planned_follow_up_"
            )

            for row in rows

            for item in row["retrieval_trace"]
        ),
    })

    return summary


def git_metadata():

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

        return {
            "revision": revision,
            "working_tree_dirty": dirty,
        }

    except (
        OSError,
        subprocess.SubprocessError,
    ):

        return {
            "revision": None,
            "working_tree_dirty": None,
        }


def main():

    parser = argparse.ArgumentParser(
        description="FairTrust-RAG quality experiments"
    )

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--config",
        default="configs/default.json",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=EXPERIMENT_MODES,
        default=list(EXPERIMENT_MODES),
    )

    parser.add_argument(
        "--controls-only",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    if args.limit < 1:

        parser.error(
            "--limit must be positive"
        )

    modes = list(dict.fromkeys(args.modes))

    output = Path(args.output)

    if output.exists():

        parser.error(
            f"Output already exists: {output}"
        )

    dataset = Path(args.dataset)

    cases = read_jsonl(dataset)[:args.limit]

    if not cases:

        parser.error("No benchmark questions")

    # Reserve validation and test partitions until
    # experimental decisions have been finalized.
    if any(
        case.get("experimental_split") != "train"
        for case in cases
    ):

        parser.error(
            "Development experiments require "
            "the training partition"
        )

    settings = Settings.from_json(args.config)

    if settings.generation_provider != "extractive":

        parser.error(
            "The comparative baseline requires "
            "generation_provider='extractive'"
        )

    pipeline = QualityFairTrustRAG(
        settings,
        mode="contextual",
    )

    print("\nANSWER QUALITY CONTROLS")

    controls = run_quality_controls(
        pipeline
    )

    passed_controls = sum(
        row["correct"] for row in controls
    )

    control_summary = {
        "passed": passed_controls,

        "total": len(controls),

        "all_passed": (
            passed_controls == len(controls)
        ),
    }

    print(
        json.dumps(
            control_summary,
            indent=2,
        )
    )

    if not control_summary["all_passed"]:

        print(
            "WARNING: Some quality controls failed. "
            "Treat benchmark results as exploratory."
        )

    results = {
        mode: [] for mode in modes
    }

    if not args.controls_only:

        for index, case in enumerate(cases):

            # Rotate the execution order to reduce
            # systematic model warm-up effects.
            offset = index % len(modes)

            order = (
                modes[offset:]
                + modes[:offset]
            )

            pair = {}

            for mode in order:

                row = run_case(
                    pipeline,
                    case,
                    mode,
                )

                results[mode].append(row)

                pair[mode] = row

            print("\n" + "=" * 70)

            print(
                f"{index + 1}/{len(cases)} "
                f"{case['case_id']}"
            )

            print(
                "Question:",
                case["question"],
            )

            print(
                "Reference:",
                case["reference_answers"],
            )

            for mode in modes:

                row = pair[mode]

                print(
                    f"\n{mode}: "
                    f"{row['decision']}"
                )

                print(
                    "Answer:",
                    row["answer"],
                )

                if row["answer_assessment"]:

                    print(
                        "Quality:",
                        row["answer_assessment"],
                    )

    comparison = {
        mode: summarize_quality(rows)

        for mode, rows in results.items()

        if rows
    }

    payload = {
        "experiment": (
            "answer_quality_ablation_v1"
        ),

        "experiment_only": True,

        "dataset": str(dataset),

        "dataset_sha256": hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest(),

        "settings": asdict(settings),

        "platform": platform.platform(),

        "git": git_metadata(),

        "controls": controls,

        "control_summary": control_summary,

        "execution_order": "rotating",

        "comparison": comparison,

        "results": results,
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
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

    print("\nCOMPARATIVE SUMMARY")

    print(
        json.dumps(
            comparison,
            indent=2,
        )
    )

    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
