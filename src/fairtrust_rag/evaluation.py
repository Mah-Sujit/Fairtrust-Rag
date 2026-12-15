
"""Reliability, retrieval and fairness evaluation."""

import json
import re
import string
import time

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

from .pipeline import FairTrustRAG


@dataclass(frozen=True)
class EvaluationCase:

    case_id: str
    question: str
    expected_decision: Optional[str] = None
    gold_answer: Optional[str] = None
    group: str = "all"
    source_dataset: Optional[str] = None
    evidence_condition: Optional[str] = None

    supporting_documents: List[str] = field(
        default_factory=list
    )


def load_cases(
    path: Union[str, Path],
) -> List[EvaluationCase]:

    cases = []
    seen = set()

    with Path(path).open(encoding="utf-8") as handle:

        for line_number, line in enumerate(handle, 1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)
                case = EvaluationCase(**item)

            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid evaluation case on line {line_number}"
                ) from exc

            if case.case_id in seen:
                raise ValueError(
                    f"Duplicate case ID: {case.case_id}"
                )

            seen.add(case.case_id)
            cases.append(case)

    return cases


def normalize_answer(text: str) -> str:

    text = text.lower()

    text = "".join(
        character
        for character in text
        if character not in string.punctuation
    )

    text = re.sub(
        r"\b(a|an|the)\b",
        " ",
        text,
    )

    return " ".join(text.split())


def exact_match(
    answer: Optional[str],
    gold: Optional[str],
) -> Optional[float]:

    if gold is None:
        return None

    if answer is None:
        return 0.0

    return float(
        normalize_answer(answer)
        == normalize_answer(gold)
    )


def token_f1(
    answer: Optional[str],
    gold: Optional[str],
) -> Optional[float]:

    if gold is None:
        return None

    if answer is None:
        return 0.0

    prediction = normalize_answer(answer).split()
    reference = normalize_answer(gold).split()

    if not prediction or not reference:
        return float(prediction == reference)

    overlap = sum(
        (
            Counter(prediction)
            & Counter(reference)
        ).values()
    )

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction)
    recall = overlap / len(reference)

    return (
        2 * precision * recall
        / (precision + recall)
    )


def _answer_matches(
    answer: Optional[str],
    gold_answer: Optional[str],
) -> Optional[bool]:

    if gold_answer is None:
        return None

    if answer is None:
        return False

    gold = normalize_answer(gold_answer)
    predicted = normalize_answer(answer)

    if not gold:
        return bool(
            predicted == gold
        )

    # Token-boundary phrase matching.
    # This is a compatibility heuristic, not
    # a semantic correctness judgement.
    return (
        f" {gold} "
        in f" {predicted} "
    )


def _rate(
    values: Iterable[bool],
) -> Optional[float]:

    items = list(values)

    return (
        sum(items) / len(items)
        if items else None
    )


def _mean(values) -> Optional[float]:

    items = [
        float(value)
        for value in values
        if value is not None
    ]

    return (
        sum(items) / len(items)
        if items else None
    )


def retrieval_metrics(
    retrieved,
    supporting_documents,
) -> Dict[str, Optional[float]]:

    if retrieved is None or not supporting_documents:
        return {
            "supporting_document_recall": None,
            "retrieval_reciprocal_rank": None,
        }

    # The HotpotQA converter uses unique filenames.
    # Compare filenames to accommodate different roots.
    gold = {
        Path(source).name
        for source in supporting_documents
    }

    ranked_documents = list(dict.fromkeys(
        Path(item.chunk.source).name
        for item in retrieved
    ))

    found = set(ranked_documents) & gold

    reciprocal_rank = next(
        (
            1.0 / rank
            for rank, source in enumerate(
                ranked_documents,
                start=1,
            )
            if source in gold
        ),
        0.0,
    )

    return {
        "supporting_document_recall": (
            len(found) / len(gold)
        ),
        "retrieval_reciprocal_rank": reciprocal_rank,
    }


def summarize_results(
    results: List[Dict[str, object]],
) -> Dict[str, object]:

    accepted = [
        item
        for item in results
        if item["decision"] == "answer"
    ]

    accepted_with_gold = [
        item
        for item in accepted
        if item.get("answer_correct") is not None
    ]

    incorrect = _rate(
        not bool(item["answer_correct"])
        for item in accepted_with_gold
    )

    # Preserve the old calibration metric for
    # backward-compatible reports.
    # This is not Expected Calibration Error.
    legacy_calibration = _mean(
        abs(
            1.0 - float(item["risk_score"])
            - float(bool(item["answer_correct"]))
        )
        for item in results
        if item.get("answer_correct") is not None
    )

    return {
        "cases": len(results),

        "coverage": _rate(
            item["decision"] == "answer"
            for item in results
        ),

        "answer_accuracy": _rate(
            bool(item["answer_correct"])
            for item in results
            if item.get("answer_correct") is not None
        ),

        "accepted_answer_accuracy": _rate(
            bool(item["answer_correct"])
            for item in accepted_with_gold
        ),

        "decision_accuracy": _rate(
            bool(item["decision_correct"])
            for item in results
            if item.get("decision_correct") is not None
        ),

        "exact_match": _mean(
            item.get("exact_match")
            for item in results
        ),

        "token_f1": _mean(
            item.get("token_f1")
            for item in results
        ),

        "selective_error_rate": incorrect,

        # Legacy alias only. An incorrect answer
        # is not necessarily a hallucination.
        "hallucination_rate": incorrect,

        "abstention_rate": _rate(
            item["decision"] == "abstain"
            for item in results
        ),

        "conflict_rate": _rate(
            item["decision"] == "show_conflict"
            for item in results
        ),

        "average_risk": _mean(
            item["risk_score"]
            for item in results
        ),

        "calibration_error": legacy_calibration,

        "calibration_error_type": (
            "legacy_heuristic_absolute_error"
        ),

        "supporting_document_recall": _mean(
            item.get("supporting_document_recall")
            for item in results
        ),

        "mrr": _mean(
            item.get("retrieval_reciprocal_rank")
            for item in results
        ),

        "mean_latency_ms": _mean(
            item.get("latency_ms")
            for item in results
        ),

        "accepted_citation_precision": _mean(
            item.get("citation_precision")
            for item in accepted
        ),

        "accepted_citation_coverage": _mean(
            item.get("citation_coverage")
            for item in accepted
        ),

        "verifier_flagged_claim_rate": _mean(
            item.get("verifier_flagged_claim_rate")
            for item in accepted
        ),
    }


def fairness_summary(
    results: List[Dict[str, object]],
) -> Dict[str, object]:

    grouped = defaultdict(list)

    for item in results:
        grouped[str(item["group"])].append(item)

    metrics = {
        group: summarize_results(items)
        for group, items in sorted(grouped.items())
    }

    def gap(metric):

        values = [
            float(item[metric])
            for item in metrics.values()
            if item.get(metric) is not None
        ]

        return (
            max(values) - min(values)
            if len(values) >= 2 else None
        )

    def worst(metric):

        values = [
            float(item[metric])
            for item in metrics.values()
            if item.get(metric) is not None
        ]

        return min(values, default=None)

    return {
        "groups": metrics,

        "coverage_gap": gap("coverage"),

        "answer_accuracy_gap": gap(
            "answer_accuracy"
        ),

        "abstention_rate_gap": gap(
            "abstention_rate"
        ),

        "hallucination_rate_gap": gap(
            "hallucination_rate"
        ),

        "selective_error_rate_gap": gap(
            "selective_error_rate"
        ),

        "calibration_error_gap": gap(
            "calibration_error"
        ),

        "worst_group_coverage": worst(
            "coverage"
        ),

        "worst_group_answer_accuracy": worst(
            "answer_accuracy"
        ),
    }


def run_evaluation(
    pipeline: FairTrustRAG,
    cases: Iterable[EvaluationCase],
) -> Dict[str, object]:

    results = []

    for case in cases:

        started = time.perf_counter()

        report = pipeline.ask(case.question)

        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        correct = _answer_matches(
            report.answer,
            case.gold_answer,
        )

        decision_correct = (
            report.decision
            == case.expected_decision
            if case.expected_decision is not None
            else None
        )

        retrieved = getattr(
            report,
            "retrieved",
            None,
        )

        claims = getattr(
            report,
            "claims",
            [],
        )

        retrieval = retrieval_metrics(
            retrieved,
            case.supporting_documents,
        )

        results.append({
            "case_id": case.case_id,
            "group": case.group,
            "question": case.question,
            "gold_answer": case.gold_answer,
            "answer": report.answer,
            "decision": report.decision,
            "expected_decision": case.expected_decision,
            "decision_correct": decision_correct,
            "answer_correct": correct,

            "exact_match": exact_match(
                report.answer,
                case.gold_answer,
            ),

            "token_f1": token_f1(
                report.answer,
                case.gold_answer,
            ),

            "risk_score": report.risk_score,
            "conflict_score": report.conflict_score,
            "retrieval_attempts": report.retrieval_attempts,
            "latency_ms": latency_ms,

            "citation_precision": getattr(
                report,
                "citation_precision",
                None,
            ),

            "citation_coverage": getattr(
                report,
                "citation_coverage",
                None,
            ),

            "verifier_flagged_claim_rate": _rate(
                item.status != "supported"
                for item in claims
            ),

            "source_dataset": case.source_dataset,
            "evidence_condition": case.evidence_condition,
            "supporting_documents": case.supporting_documents,

            "retrieved_sources": [
                item.chunk.source
                for item in (retrieved or [])
            ],

            **retrieval,
        })

    return {
        "summary": summarize_results(results),
        "fairness": fairness_summary(results),
        "results": results,
    }
