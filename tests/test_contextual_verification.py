
"""Regression tests for context-aware claim verification."""

import pytest

from fairtrust_rag.contextual_verification import (
    ContextualEvidenceVerifier,
    different_explicit_subjects,
    named_subject,
)

from fairtrust_rag.models import (
    Chunk,
    SearchResult,
)


class FakeNLI:

    def predict(self, pairs):

        return [
            [-4.0, 8.0, -4.0]
            if premise == hypothesis
            else [8.0, -4.0, -4.0]
            for premise, hypothesis in pairs
        ]


def make_evidence(identifier, text):

    return SearchResult(
        chunk=Chunk(
            chunk_id=identifier,
            document_id=identifier,
            text=text,
            source=f"{identifier}.txt",
        ),
        score=1.0,
    )


def make_verifier():

    return ContextualEvidenceVerifier(
        cross_encoder=FakeNLI()
    )


def test_named_subject():

    assert named_subject(
        "Alice Morgan is a doctor."
    ) == "alice morgan"


def test_different_subjects():

    assert different_explicit_subjects(
        "Alice Morgan is a doctor.",
        "Daniel Brooks is a lawyer.",
    )


def test_same_subject_not_filtered():

    assert not different_explicit_subjects(
        "Alice Morgan is a doctor.",
        "Alice Morgan is not a doctor.",
    )


def test_unresolved_pronoun_not_filtered():

    assert not different_explicit_subjects(
        "She is a doctor.",
        "Alice Morgan is a doctor.",
    )


def test_shared_name_not_filtered():

    assert not different_explicit_subjects(
        "Alice Morgan is a doctor.",
        "Alice Jones is a lawyer.",
    )


def test_cross_reference_not_filtered():

    assert not different_explicit_subjects(
        "Daniel Brooks is a colleague of Alice Morgan.",
        "Alice Morgan is a doctor.",
    )


def test_unrelated_contradiction_filtered():

    verifier = make_verifier()

    claim = "Alice Morgan is a doctor."

    result = verifier.verify(
        [claim],
        [
            make_evidence(
                "c1",
                claim,
            ),
            make_evidence(
                "c2",
                "Daniel Brooks is a lawyer.",
            ),
        ],
    )[0]

    assert result.status == "supported"

    assert result.evidence_chunk_id == "c1"

    assert verifier.last_filtered_contradictions == 1


def test_genuine_contradiction_preserved():

    verifier = make_verifier()

    claim = "Alice Morgan is a doctor."

    result = verifier.verify(
        [claim],
        [
            make_evidence(
                "c1",
                claim,
            ),
            make_evidence(
                "c2",
                "Alice Morgan is not a doctor.",
            ),
        ],
    )[0]

    assert result.status == "contradicted"

    assert result.evidence_chunk_id == "c2"


def test_filtering_does_not_create_support():

    verifier = make_verifier()

    result = verifier.verify(
        ["Alice Morgan is a doctor."],
        [
            make_evidence(
                "c1",
                "Daniel Brooks is a lawyer.",
            ),
        ],
    )[0]

    assert result.status == "insufficient_evidence"


def test_empty_evidence():

    verifier = make_verifier()

    result = verifier.verify(
        ["Alice Morgan is a doctor."],
        [],
    )[0]

    assert result.status == "insufficient_evidence"


@pytest.mark.parametrize(
    "prediction",
    [
        [[1.0, 2.0]],
        [[float("nan"), 1.0, 2.0]],
        [],
    ],
)
def test_invalid_predictions(prediction):

    class InvalidNLI:

        def predict(self, pairs):

            return prediction

    verifier = ContextualEvidenceVerifier(
        cross_encoder=InvalidNLI()
    )

    result = verifier.verify(
        ["Alice Morgan is a doctor."],
        [
            make_evidence(
                "c1",
                "Alice Morgan is a doctor.",
            ),
        ],
    )[0]

    assert result.status == "insufficient_evidence"
