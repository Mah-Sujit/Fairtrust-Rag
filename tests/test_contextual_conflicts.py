
"""Regression tests for contextual conflict screening."""

import pytest

from fairtrust_rag.contextual_conflicts import (
    ContextualConflictDetector,
    comparable_statements,
    extract_subject,
    extract_temporal_scope,
    is_complete_statement,
)
from fairtrust_rag.models import (
    Chunk,
    SearchResult,
)


class FakeNLIModel:

    def __init__(self, predictions=None):

        self.predictions = predictions

        self.calls = []

    def predict(self, pairs):

        self.calls.extend(pairs)

        if self.predictions is not None:
            return self.predictions

        # Strong contradiction for every candidate.
        return [
            [8.0, -4.0, -4.0]
            for _ in pairs
        ]


def make_evidence(
    identifier,
    text,
    metadata=None,
):

    return SearchResult(
        chunk=Chunk(
            chunk_id=identifier,
            document_id=identifier,
            text=text,
            source=f"{identifier}.txt",
            metadata=metadata or {},
        ),
        score=0.9,
    )


def test_explicit_subject():

    assert extract_subject(
        "Paris is the capital of France."
    ) == "paris"


def test_unresolved_pronoun():

    assert extract_subject(
        "He was the son of Khosrau II."
    ) is None


def test_fragment_rejected():

    assert not is_complete_statement(
        "984 season."
    )


def test_incomplete_sentence_rejected():

    assert not is_complete_statement(
        "Paris is a city and"
    )


def test_distinct_entities():

    assert not comparable_statements(
        "Paris is the capital of France.",
        "Berlin is the capital of Germany.",
    )


def test_identical_statements():

    text = "Paris is the capital of France."

    assert not comparable_statements(
        text,
        text,
    )


def test_temporal_scope_extraction():

    scope, statement = extract_temporal_scope(
        "In 1932, Rhine was measured differently."
    )

    assert scope == ("in", "1932")

    assert statement == (
        "Rhine was measured differently."
    )


def test_different_temporal_scopes():

    assert not comparable_statements(
        "In 1932, Rhine was 1320 kilometres long.",
        "In 2010, Rhine was 1232 kilometres long.",
    )


def test_genuine_contradiction_candidate():

    assert comparable_statements(
        "Paris is the capital of France.",
        "Paris is not the capital of France.",
    )


def test_unrelated_entities_skip_model():

    model = FakeNLIModel()

    detector = ContextualConflictDetector(
        cross_encoder=model
    )

    score, conflicts = detector.detect([
        make_evidence(
            "c1",
            "Ethel Houbiers is a French actress.",
        ),
        make_evidence(
            "c2",
            "Salma Hayek is a Mexican actress.",
        ),
    ])

    assert score == 0.0

    assert conflicts == []

    assert model.calls == []


def test_two_films_not_contradictory():

    detector = ContextualConflictDetector(
        cross_encoder=FakeNLIModel()
    )

    _, conflicts = detector.detect([
        make_evidence(
            "c1",
            "Ride a Wild Pony was released in 1975.",
        ),
        make_evidence(
            "c2",
            "Winnie the Pooh was released in 1977.",
        ),
    ])

    assert conflicts == []


def test_true_conflict_preserved():

    model = FakeNLIModel()

    detector = ContextualConflictDetector(
        cross_encoder=model
    )

    score, conflicts = detector.detect([
        make_evidence(
            "c1",
            "Paris is the capital of France.",
        ),
        make_evidence(
            "c2",
            "Paris is not the capital of France.",
        ),
    ])

    assert score > 0.99

    assert len(conflicts) == 1

    assert len(model.calls) == 2

    assert model.calls[0] == tuple(
        reversed(model.calls[1])
    )


def test_bidirectional_agreement_required():

    model = FakeNLIModel(
        predictions=[
            [8.0, -4.0, -4.0],
            [-4.0, 8.0, -4.0],
        ]
    )

    detector = ContextualConflictDetector(
        cross_encoder=model
    )

    _, conflicts = detector.detect([
        make_evidence(
            "c1",
            "Paris is the capital of France.",
        ),
        make_evidence(
            "c2",
            "Paris is not the capital of France.",
        ),
    ])

    assert conflicts == []


def test_duplicate_title_handling():

    detector = ContextualConflictDetector(
        cross_encoder=FakeNLIModel()
    )

    _, conflicts = detector.detect([
        make_evidence(
            "c1",
            "Paris Paris is the capital of France.",
            {
                "title": "Paris",
                "char_start": "0",
            },
        ),
        make_evidence(
            "c2",
            "Paris is not the capital of France.",
        ),
    ])

    assert len(conflicts) == 1


@pytest.mark.parametrize(
    "scores",
    [
        [1.0, 2.0],
        [float("nan"), 1.0, 2.0],
        [float("inf"), 1.0, 2.0],
    ],
)
def test_invalid_nli_outputs(scores):

    with pytest.raises(ValueError):

        ContextualConflictDetector._contradiction_probability(
            scores
        )
