
"""Regression tests for Reciprocal Rank Fusion."""

import pytest

from fairtrust_rag.fusion import (
    ReciprocalRankFusion,
    reciprocal_rank_fusion,
)

from fairtrust_rag.models import Chunk, SearchResult


def create_result(chunk_id, score=0.90):

    return SearchResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id=f"doc_{chunk_id}",
            text=f"Document {chunk_id}",
            source=f"{chunk_id}.txt",
        ),
        score=score,
    )


def test_combines_multiple_rankings():

    semantic = [
        create_result("A"),
        create_result("B"),
        create_result("C"),
    ]

    lexical = [
        create_result("B"),
        create_result("A"),
        create_result("D"),
    ]

    results = reciprocal_rank_fusion(
        [semantic, lexical]
    )

    ids = [
        result.chunk.chunk_id
        for result in results
    ]

    assert ids == ["A", "B", "C", "D"]


def test_rrf_score_calculation():

    rankings = [
        [
            create_result("A"),
            create_result("B"),
        ],
        [
            create_result("B"),
            create_result("A"),
        ],
    ]

    results = reciprocal_rank_fusion(
        rankings,
        k=60,
    )

    expected = (
        1 / 61
        + 1 / 62
    )

    assert results[0].score == pytest.approx(
        expected
    )


def test_raw_scores_do_not_affect_fusion():

    rankings = [
        [
            create_result("A", 0.90),
            create_result("B", 0.50),
        ],
        [
            create_result("B", 500.0),
            create_result("A", 100.0),
        ],
    ]

    results = reciprocal_rank_fusion(
        rankings
    )

    assert results[0].score == pytest.approx(
        results[1].score
    )


def test_weighted_fusion():

    rankings = [
        [
            create_result("A"),
            create_result("B"),
        ],
        [
            create_result("B"),
            create_result("A"),
        ],
    ]

    results = reciprocal_rank_fusion(
        rankings,
        weights=[2.0, 1.0],
    )

    assert results[0].chunk.chunk_id == "A"


def test_zero_weight_disables_ranking():

    rankings = [
        [create_result("A")],
        [create_result("B")],
    ]

    results = reciprocal_rank_fusion(
        rankings,
        weights=[1.0, 0.0],
    )

    assert len(results) == 1

    assert results[0].chunk.chunk_id == "A"


def test_empty_rankings():

    assert reciprocal_rank_fusion([]) == []

    assert reciprocal_rank_fusion(
        [[], []]
    ) == []


def test_one_empty_ranking():

    results = reciprocal_rank_fusion([
        [],
        [create_result("A")],
    ])

    assert len(results) == 1

    assert results[0].chunk.chunk_id == "A"


def test_duplicate_entries_are_not_counted_twice():

    rankings = [
        [
            create_result("A"),
            create_result("A"),
            create_result("B"),
        ]
    ]

    results = reciprocal_rank_fusion(
        rankings
    )

    assert len(results) == 2

    assert results[0].score == pytest.approx(
        1 / 61
    )

    assert results[1].score == pytest.approx(
        1 / 62
    )


def test_top_k_limit():

    rankings = [
        [
            create_result("A"),
            create_result("B"),
            create_result("C"),
        ]
    ]

    results = reciprocal_rank_fusion(
        rankings,
        top_k=2,
    )

    assert len(results) == 2


def test_deterministic_tie_breaking():

    rankings = [
        [create_result("B")],
        [create_result("A")],
    ]

    results = reciprocal_rank_fusion(
        rankings
    )

    assert results[0].chunk.chunk_id == "A"


def test_inconsistent_chunk_data_rejected():

    first = create_result("A")

    second = SearchResult(
        chunk=Chunk(
            chunk_id="A",
            document_id="doc_A",
            text="Different document content",
            source="A.txt",
        ),
        score=0.90,
    )

    with pytest.raises(
        ValueError,
        match="Inconsistent chunk",
    ):

        reciprocal_rank_fusion([
            [first],
            [second],
        ])


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(k):

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [],
            k=k,
        )


@pytest.mark.parametrize(
    "weights",
    [
        [1.0],
        [-1.0, 1.0],
        [0.0, 0.0],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
    ],
)
def test_invalid_weights(weights):

    rankings = [
        [create_result("A")],
        [create_result("B")],
    ]

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            rankings,
            weights=weights,
        )


def test_reusable_fusion_class():

    fusion = ReciprocalRankFusion(
        k=60,
        top_k=2,
    )

    rankings = [
        [
            create_result("A"),
            create_result("B"),
        ],
        [
            create_result("B"),
            create_result("C"),
        ],
    ]

    results = fusion.fuse(rankings)

    assert len(results) == 2

    assert results[0].chunk.chunk_id == "B"
