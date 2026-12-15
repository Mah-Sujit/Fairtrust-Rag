
"""Diagnose generation and verification failures."""

import argparse
import hashlib
import json
import time

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from fairtrust_rag.benchmark import (
    reference_metrics,
    evidence_metrics,
)
from fairtrust_rag.benchmark_converters import (
    read_jsonl,
)
from fairtrust_rag.chunking_ablation import (
    reset_sentence_corpus,
)
from fairtrust_rag.claims import (
    AtomicAnswerGenerator,
    AtomicClaimDecomposer,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.evidence_anchored import (
    EvidenceAnchoredGenerator,
)
from fairtrust_rag.generation import AnswerGenerator
from fairtrust_rag.local_json import OllamaJSON
from fairtrust_rag.quality_pipeline import (
    QualityFairTrustRAG,
)
from fairtrust_rag.reasoning import BridgeAnswerGenerator
from fairtrust_rag.verification import (
    NLIEvidenceVerifier,
    extract_claims,
)


class RecordingClient:

    def __init__(self, client):

        self.client = client

        self.records = []

    def request(self, system, payload):

        record = {
            "system": system,

            "input": payload,
        }

        self.records.append(record)

        try:

            result = self.client.request(
                system,
                payload,
            )

        except Exception as exc:

            record["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

            raise

        record["output"] = result

        return result


class RecordingGenerator(AnswerGenerator):

    def __init__(self, generator):

        self.generator = generator

        self.candidates = []

    def generate(self, question, evidence):

        candidate = self.generator.generate(
            question,
            evidence,
        )

        self.candidates.append(
            asdict(candidate)
        )

        return candidate


def classify_stage(report, candidate):

    if report.decision == "show_conflict":
        return "evidence_conflict"

    if report.decision == "answer":
        return "accepted"

    if candidate is None:
        return "before_generation"

    if not candidate["text"].strip():
        return "empty_generation"

    if not candidate["citations"]:
        return "missing_citations"

    if report.reason.startswith(
        "The answer failed experimental"
    ):

        return "answer_quality"

    if (
        report.citation_precision != 1.0
        or report.citation_coverage != 1.0
        or any(
            item.status != "supported"
            for item in report.citation_verifications
        )
    ):

        return "citation_verification"

    if any(
        item.status == "contradicted"
        for item in report.claims
    ):

        return "claim_contradiction"

    if any(
        item.status != "supported"
        for item in report.claims
    ):

        return "insufficient_claim_support"

    return "risk_or_other_gate"


def inspect_nli(verifier, report, candidate):

    if not candidate:
        return []

    claims = extract_claims(
        candidate["text"]
    )

    mapping = (
        candidate.get("claim_citations")
        or []
    )

    premises = [
        (
            sentence,
            result.chunk.chunk_id,
        )

        for result in report.retrieved

        for sentence in verifier._sentences(
            result.chunk.text
        )
    ]

    if not premises:
        return []

    diagnostics = []

    for index, claim in enumerate(claims):

        pairs = [
            (sentence, claim)

            for sentence, _ in premises
        ]

        predictions = verifier.model.predict(
            pairs
        )

        if len(predictions) != len(pairs):

            diagnostics.append({
                "claim": claim,

                "error": (
                    "NLI prediction count mismatch"
                ),
            })

            continue

        candidates = []

        for (
            (sentence, chunk_id),
            logits,
        ) in zip(premises, predictions):

            probabilities = (
                verifier._probabilities(logits)
            )

            candidates.append({
                "chunk_id": chunk_id,

                "premise": sentence,

                "contradiction": (
                    probabilities[0]
                ),

                "entailment": (
                    probabilities[1]
                ),

                "neutral": (
                    probabilities[2]
                ),
            })

        cited_ids = (
            mapping[index]

            if index < len(mapping)

            else candidate["citations"]
        )

        diagnostics.append({
            "claim": claim,

            "original_citation_ids": cited_ids,

            "strongest_entailment": sorted(
                candidates,

                key=lambda row: row["entailment"],

                reverse=True,
            )[:3],

            "strongest_contradiction": sorted(
                candidates,

                key=lambda row: row["contradiction"],

                reverse=True,
            )[:3],

            "cited_sentence_predictions": [
                row

                for row in candidates

                if row["chunk_id"] in cited_ids
            ],
        })

    return diagnostics


def build_anchored_generator(pipeline, client):

    anchored = EvidenceAnchoredGenerator(
        client
    )

    generator = anchored

    if pipeline.atomic_decomposition_enabled:

        # Reuse the same original NLI model and
        # atomic decomposition settings.
        original_verifier = NLIEvidenceVerifier(
            model_name=(
                pipeline.settings.verification_model
            ),

            minimum_confidence=(
                pipeline.settings.minimum_nli_confidence
            ),

            cross_encoder=(
                pipeline.verifier.model
            ),
        )

        generator = AtomicAnswerGenerator(
            generator,

            AtomicClaimDecomposer(
                verifier=original_verifier,

                minimum_confidence=0.90,
            ),
        )

    generator = BridgeAnswerGenerator(
        generator=generator,

        analyzer=pipeline.query_analyzer,

        reasoner=pipeline.reasoner,
    )

    return anchored, generator


def run_case(
    pipeline,
    client,
    case,
    mode,
    anchored,
    anchored_generator,
    nli_details,
):

    pipeline.configure("multi_hop")

    if mode == "anchored":

        pipeline.generator = anchored_generator

    active_generator = pipeline.generator

    recording_generator = RecordingGenerator(
        active_generator
    )

    pipeline.generator = recording_generator

    client.records.clear()

    anchored.last_outcome = None

    anchored.last_direct_answer = None

    started = time.perf_counter()

    indexed_chunks = reset_sentence_corpus(
        pipeline,

        case["contexts"],
    )

    indexing_ms = (
        time.perf_counter() - started
    ) * 1000

    started = time.perf_counter()

    try:

        report = pipeline.ask(
            case["question"]
        )

    finally:

        pipeline.generator = active_generator

    inference_ms = (
        time.perf_counter() - started
    ) * 1000

    candidate = (
        recording_generator.candidates[-1]

        if recording_generator.candidates

        else None
    )

    report_dict = report.to_dict()

    row = {
        **report_dict,

        "case_id": case["case_id"],

        "source_dataset": case["source_dataset"],

        "experimental_split": (
            case["experimental_split"]
        ),

        "expected_decision": (
            case["expected_decision"]
        ),

        "reference_answers": (
            case["reference_answers"]
        ),

        "diagnostic_mode": mode,

        "failure_stage": classify_stage(
            report,
            candidate,
        ),

        "candidate_before_verification": candidate,

        "generation_attempts": (
            recording_generator.candidates
        ),

        "model_calls": list(client.records),

        "anchored_outcome": (
            anchored.last_outcome

            if mode == "anchored"

            else None
        ),

        "proposed_direct_answer": (
            anchored.last_direct_answer

            if mode == "anchored"

            else None
        ),

        "indexed_chunks": indexed_chunks,

        "indexing_latency_ms": indexing_ms,

        "inference_latency_ms": inference_ms,

        "error_label": None,

        "annotation_notes": "",

        **reference_metrics(
            report_dict["answer"],

            case["reference_answers"],
        ),

        **evidence_metrics(
            report_dict["retrieved"],

            case["supporting_documents"],
        ),
    }

    if nli_details:

        # Diagnostic inference happens after the
        # measured pipeline inference period.
        row["nli_diagnostics"] = inspect_nli(
            pipeline.verifier,

            report,

            candidate,
        )

    return row


def summarize(rows):

    total = len(rows)

    accepted = sum(
        row["decision"] == "answer"
        for row in rows
    )

    answerable = [
        row

        for row in rows

        if row["expected_decision"] == "answer"
    ]

    unanswerable = [
        row

        for row in rows

        if row["expected_decision"] == "abstain"
    ]

    return {
        "questions": total,

        "decisions": dict(Counter(
            row["decision"]
            for row in rows
        )),

        "failure_stages": dict(Counter(
            row["failure_stage"]
            for row in rows
        )),

        "answer_coverage": (
            accepted / total
            if total else None
        ),

        "answerable_coverage": (
            sum(
                row["decision"] == "answer"
                for row in answerable
            ) / len(answerable)

            if answerable else None
        ),

        "answers_on_unanswerable_questions": sum(
            row["decision"] == "answer"
            for row in unanswerable
        ),

        "empty_generations": sum(
            row["failure_stage"] == "empty_generation"
            for row in rows
        ),

        "anchored_outcomes": dict(Counter(
            row["anchored_outcome"]

            for row in rows

            if row["anchored_outcome"] is not None
        )),

        "mean_inference_latency_ms": (
            sum(
                row["inference_latency_ms"]
                for row in rows
            ) / total

            if total else None
        ),

        # Independent correctness labels are not
        # inferred from model judgments.
        "human_labelled_answers": 0,

        "selective_error_rate": None,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Diagnose quality pipeline failures"
    )

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--config",
        default="configs/qwen.json",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--nli-details",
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

    output = Path(args.output)

    if output.exists():

        parser.error(
            "Output already exists. Choose a new filename."
        )

    dataset = Path(args.dataset)

    cases = read_jsonl(dataset)[:args.limit]

    if not cases:

        parser.error(
            "No benchmark questions"
        )

    if any(
        case.get("experimental_split") != "train"
        for case in cases
    ):

        parser.error(
            "Use the development training partition"
        )

    settings = Settings.from_json(
        args.config
    )

    client = RecordingClient(
        OllamaJSON(
            model=settings.ollama_model,

            base_url=settings.ollama_url,

            timeout_seconds=(
                settings.ollama_timeout_seconds
            ),
        )
    )

    pipeline = QualityFairTrustRAG(
        settings,

        client=client,

        mode="multi_hop",
    )

    anchored, anchored_generator = (
        build_anchored_generator(
            pipeline,
            client,
        )
    )

    results = {
        "original": [],
        "anchored": [],
    }

    for index, case in enumerate(cases, 1):

        order = (
            ("original", "anchored")

            if index % 2

            else ("anchored", "original")
        )

        print("\n" + "=" * 70)

        print(
            f"{index}/{len(cases)} "
            f"{case['case_id']}"
        )

        print("Question:", case["question"])

        print(
            "Reference:",
            case["reference_answers"],
        )

        for mode in order:

            row = run_case(
                pipeline,

                client,

                case,

                mode,

                anchored,

                anchored_generator,

                args.nli_details,
            )

            results[mode].append(row)

            print(f"\nMODE: {mode}")

            print("Decision:", row["decision"])

            print("Failure stage:", row["failure_stage"])

            print(
                "Candidate:",
                row["candidate_before_verification"],
            )

            print(
                "Proposed direct answer:",
                row["proposed_direct_answer"],
            )

            print(
                "Anchored outcome:",
                row["anchored_outcome"],
            )

            print("Accepted answer:", row["answer"])

    comparison = {
        name: summarize(rows)

        for name, rows in results.items()
    }

    payload = {
        "experiment": "evidence_anchored_diagnostics_v1",

        "experiment_only": True,

        "dataset": str(dataset),

        "dataset_sha256": hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest(),

        "settings": asdict(settings),

        "model": settings.ollama_model,

        "execution_order": "alternating",

        "nli_details_enabled": args.nli_details,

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

    print("\nDIAGNOSTIC SUMMARY")

    print(
        json.dumps(
            comparison,

            indent=2,
        )
    )

    print(f"\nSaved to: {output}")


if __name__ == "__main__":

    main()
