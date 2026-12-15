
"""Regression tests for experimental answer quality."""

import pytest

from fairtrust_rag.answer_quality import (
    AnswerQualityEvaluator,
    parse_assessment,
    rejected_assessment,
)
from fairtrust_rag.models import (
    Chunk,
    SearchResult,
    TrustReport,
)
from fairtrust_rag.quality_pipeline import (
    apply_quality_gate,
)
from fairtrust_rag.structured_reasoning import (
    FollowUpQueryPlanner,
    StructuredChainGenerator,
)


class FakeJSONClient:

    def __init__(
        self,
        response=None,
        error=None,
    ):

        self.response = response

        self.error = error

        self.calls = []

    def request(self, system, payload):

        self.calls.append(
            (system, payload)
        )

        if self.error is not None:

            raise self.error

        return self.response


def valid_payload():

    return {
        "relevant": True,

        "premises_supported": True,

        "complete": True,

        "grounded": True,

        "reason": "Supported complete answer",
    }


def make_evidence(
    identifier="c1",
    text="Paris is the capital of France.",
):

    return SearchResult(
        chunk=Chunk(
            chunk_id=identifier,

            document_id=identifier,

            text=text,

            source=f"{identifier}.txt",
        ),

        score=1.0,
    )


def make_report(decision="answer"):

    return TrustReport(
        question="What is the capital of France?",

        decision=decision,

        answer=(
            "Paris is the capital of France."

            if decision == "answer"

            else None
        ),

        risk_score=0.0,

        reason="Original decision",

        citations=(
            ["c1"]

            if decision == "answer"

            else []
        ),

        retrieved=[make_evidence()],

        claims=[],

        conflict_score=0.0,

        conflicts=[],
    )


def test_valid_assessment():

    assessment = parse_assessment(
        valid_payload()
    )

    assert assessment.valid

    assert assessment.passes()


@pytest.mark.parametrize(
    "invalid_value",
    ["true", 1, None, []],
)
def test_invalid_boolean_rejected(
    invalid_value,
):

    payload = valid_payload()

    payload["relevant"] = invalid_value

    assessment = parse_assessment(
        payload
    )

    assert not assessment.valid

    assert not assessment.passes()


def test_unsupported_premise_rejected():

    payload = valid_payload()

    payload["premises_supported"] = False

    assessment = parse_assessment(
        payload
    )

    assert not assessment.passes(
        require_complete=False
    )


def test_completeness_gate():

    payload = valid_payload()

    payload["complete"] = False

    assessment = parse_assessment(
        payload
    )

    assert assessment.passes(
        require_complete=False
    )

    assert not assessment.passes(
        require_complete=True
    )


def test_quality_gate_removes_invalid_answer():

    report = make_report()

    assessment = rejected_assessment(
        "Invalid answer"
    )

    updated = apply_quality_gate(
        report,
        assessment,
    )

    assert updated.decision == "abstain"

    assert updated.answer is None

    assert updated.citations == []

    assert updated.risk_score == 1.0

    # Original object remains unchanged.
    assert report.decision == "answer"


@pytest.mark.parametrize(
    "decision",
    ["abstain", "show_conflict"],
)
def test_quality_gate_preserves_rejection(
    decision,
):

    report = make_report(decision)

    assessment = parse_assessment(
        valid_payload()
    )

    assert apply_quality_gate(
        report,
        assessment,
    ) is report


def test_quality_gate_accepts_valid_answer():

    report = make_report()

    assessment = parse_assessment(
        valid_payload()
    )

    assert apply_quality_gate(
        report,
        assessment,
    ) is report


def test_unknown_citation_rejected():

    client = FakeJSONClient(
        valid_payload()
    )

    evaluator = AnswerQualityEvaluator(
        client
    )

    assessment = evaluator.assess(
        question="What is the capital of France?",

        answer="Paris is the capital of France.",

        citations=["unknown"],

        evidence=[make_evidence()],
    )

    assert not assessment.valid

    assert client.calls == []


def test_quality_evaluator_uses_cited_evidence_only():

    client = FakeJSONClient(
        valid_payload()
    )

    evaluator = AnswerQualityEvaluator(
        client
    )

    evaluator.assess(
        question="What is the capital of France?",

        answer="Paris is the capital of France.",

        citations=["c1"],

        evidence=[
            make_evidence("c1"),

            make_evidence(
                "c2",
                "Berlin is the capital of Germany.",
            ),
        ],
    )

    payload = client.calls[0][1]

    assert set(payload) == {
        "question",
        "answer",
        "cited_evidence",
    }

    assert len(
        payload["cited_evidence"]
    ) == 1

    assert (
        payload["cited_evidence"][0]["chunk_id"]
        == "c1"
    )


def test_malformed_quality_response():

    evaluator = AnswerQualityEvaluator(
        FakeJSONClient(
            error=ValueError("Invalid JSON")
        )
    )

    assessment = evaluator.assess(
        question="What is the capital of France?",

        answer="Paris is the capital of France.",

        citations=["c1"],

        evidence=[make_evidence()],
    )

    assert not assessment.passes()


def test_unavailable_model_not_silently_ignored():

    evaluator = AnswerQualityEvaluator(
        FakeJSONClient(
            error=RuntimeError("Service unavailable")
        )
    )

    with pytest.raises(RuntimeError):

        evaluator.assess(
            question="What is the capital of France?",

            answer="Paris is the capital of France.",

            citations=["c1"],

            evidence=[make_evidence()],
        )


def test_follow_up_query_planner():

    planner = FollowUpQueryPlanner(
        FakeJSONClient({
            "queries": [
                "Where is Lyon located?",
                "What is the capital of France?",
            ]
        })
    )

    result = planner.plan(
        "Where is Lyon located?",

        [make_evidence()],
    )

    assert result == [
        "What is the capital of France?"
    ]


@pytest.mark.parametrize(
    "queries",
    [
        ["One?", "Two?", "Three?"],
        [123],
        [" "],
    ],
)
def test_invalid_planning_output(queries):

    planner = FollowUpQueryPlanner(
        FakeJSONClient({
            "queries": queries
        })
    )

    assert planner.plan(
        "Question?",

        [make_evidence()],
    ) == []


def test_structured_generation_preserves_citations():

    generator = StructuredChainGenerator(
        FakeJSONClient({
            "answerable": True,

            "claims": [
                {
                    "text": (
                        "Lyon is located in France."
                    ),

                    "citation_id": "c1",
                },
                {
                    "text": (
                        "Paris is the capital of France."
                    ),

                    "citation_id": "c2",
                },
            ],
        })
    )

    result = generator.generate(
        "What is the capital of the country "
        "where Lyon is located?",

        [
            make_evidence(
                "c1",
                "Lyon is located in France.",
            ),

            make_evidence(
                "c2",
                "Paris is the capital of France.",
            ),
        ],
    )

    assert result.text == (
        "Lyon is located in France. "
        "Paris is the capital of France."
    )

    assert result.citations == [
        "c1",
        "c2",
    ]

    assert result.claim_citations == [
        ["c1"],
        ["c2"],
    ]


def test_structured_generation_unknown_citation():

    generator = StructuredChainGenerator(
        FakeJSONClient({
            "answerable": True,

            "claims": [
                {
                    "text": (
                        "Paris is the capital of France."
                    ),

                    "citation_id": "invented_id",
                }
            ],
        })
    )

    result = generator.generate(
        "What is the capital of France?",

        [make_evidence()],
    )

    assert result.text == ""

    assert result.citations == []


@pytest.mark.parametrize(
    "payload",
    [
        {
            "answerable": False,
            "claims": [],
        },
        {
            "answerable": True,
            "claims": [],
        },
        {
            "answerable": "true",
            "claims": [],
        },
    ],
)
def test_invalid_generation_rejected(payload):

    generator = StructuredChainGenerator(
        FakeJSONClient(payload)
    )

    result = generator.generate(
        "Question?",

        [make_evidence()],
    )

    assert result.text == ""

    assert result.citations == []


def test_multi_sentence_claim_rejected():

    generator = StructuredChainGenerator(
        FakeJSONClient({
            "answerable": True,

            "claims": [
                {
                    "text": (
                        "Paris is in France. "
                        "Berlin is in Germany."
                    ),

                    "citation_id": "c1",
                }
            ],
        })
    )

    result = generator.generate(
        "Question?",

        [make_evidence()],
    )

    assert result.text == ""


def test_missing_assessment_fails_closed():

    report = make_report()

    result = apply_quality_gate(
        report,
        None,
    )

    assert result.decision == "abstain"
