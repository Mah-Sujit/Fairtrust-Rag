
"""Regression tests for evidence-anchored generation."""

import pytest

from fairtrust_rag.evidence_anchored import (
    EvidenceAnchoredGenerator,
    collect_sentences,
    contains_phrase,
)
from fairtrust_rag.models import Chunk, SearchResult


class FakeClient:

    def __init__(
        self,
        response=None,
        error=None,
    ):

        self.response = response

        self.error = error

        self.calls = []

    def request(self, system, payload):

        self.calls.append(payload)

        if self.error is not None:

            raise self.error

        return self.response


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


def test_collect_sentences():

    evidence = [
        make_evidence(
            "c1",

            "Paris is in France. "
            "Berlin is in Germany.",
        )
    ]

    sentences = collect_sentences(
        evidence
    )

    assert len(sentences) == 2

    assert sentences[0].sentence_id == "S1"

    assert sentences[1].sentence_id == "S2"

    assert sentences[0].chunk_id == "c1"


def test_valid_citation_mapping():

    generator = EvidenceAnchoredGenerator(
        FakeClient({
            "answerable": True,

            "direct_answer": "Paris",

            "sentence_ids": ["S1", "S2"],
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

    assert result.citations == [
        "c1",
        "c2",
    ]

    assert result.claim_citations == [
        ["c1"],
        ["c2"],
    ]

    assert generator.last_direct_answer == "Paris"

    assert generator.last_outcome == (
        "candidate_generated"
    )


def test_unknown_sentence_identifier():

    generator = EvidenceAnchoredGenerator(
        FakeClient({
            "answerable": True,

            "direct_answer": "Paris",

            "sentence_ids": ["S999"],
        })
    )

    result = generator.generate(
        "What is the capital of France?",

        [
            make_evidence(
                "c1",

                "Paris is the capital of France.",
            )
        ],
    )

    assert result.text == ""

    assert generator.last_outcome == (
        "unknown_sentence_identifier"
    )


def test_unanchored_direct_answer():

    generator = EvidenceAnchoredGenerator(
        FakeClient({
            "answerable": True,

            "direct_answer": "London",

            "sentence_ids": ["S1"],
        })
    )

    result = generator.generate(
        "What is the capital of France?",

        [
            make_evidence(
                "c1",

                "Paris is the capital of France.",
            )
        ],
    )

    assert result.text == ""

    assert generator.last_outcome == (
        "direct_answer_not_in_selected_evidence"
    )


def test_model_abstention():

    generator = EvidenceAnchoredGenerator(
        FakeClient({
            "answerable": False,

            "direct_answer": "",

            "sentence_ids": [],
        })
    )

    result = generator.generate(
        "Unknown question?",

        [
            make_evidence(
                "c1",

                "Paris is in France.",
            )
        ],
    )

    assert result.text == ""

    assert generator.last_outcome == (
        "model_abstained"
    )


@pytest.mark.parametrize(
    "response",
    [
        {},

        {
            "answerable": "true",

            "direct_answer": "Paris",

            "sentence_ids": ["S1"],
        },

        {
            "answerable": True,

            "direct_answer": "Paris",

            "sentence_ids": [],
        },
    ],
)
def test_invalid_schema(response):

    generator = EvidenceAnchoredGenerator(
        FakeClient(response)
    )

    result = generator.generate(
        "Question?",

        [
            make_evidence(
                "c1",

                "Paris is in France.",
            )
        ],
    )

    assert result.text == ""

    assert result.citations == []


def test_duplicate_selection():

    generator = EvidenceAnchoredGenerator(
        FakeClient({
            "answerable": True,

            "direct_answer": "Paris",

            "sentence_ids": ["S1", "S1"],
        })
    )

    result = generator.generate(
        "What is the capital of France?",

        [
            make_evidence(
                "c1",

                "Paris is the capital of France.",
            )
        ],
    )

    assert result.text == (
        "Paris is the capital of France."
    )

    assert result.claim_citations == [
        ["c1"]
    ]


def test_phrase_boundaries():

    assert contains_phrase(
        "The temperature reached 70 degrees.",

        "70",
    )

    assert not contains_phrase(
        "The temperature reached 170 degrees.",

        "70",
    )


def test_service_failure_not_hidden():

    generator = EvidenceAnchoredGenerator(
        FakeClient(
            error=RuntimeError(
                "Ollama unavailable"
            )
        )
    )

    with pytest.raises(RuntimeError):

        generator.generate(
            "Question?",

            [
                make_evidence(
                    "c1",

                    "Paris is in France.",
                )
            ],
        )
