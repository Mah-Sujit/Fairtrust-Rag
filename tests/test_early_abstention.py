
"""Regression tests for early abstention."""

from unittest.mock import Mock

import pytest

from fairtrust_rag.config import Settings
from fairtrust_rag.models import Chunk, SearchResult
from fairtrust_rag.pipeline import FairTrustRAG


def create_pipeline(retry_enabled=False):
    return FairTrustRAG(
        settings=Settings(
            embedding_provider="hashing",
            verification_provider="lexical",
            minimum_retrieval_score=0.50,
            minimum_claim_support=1.0,
            retrieval_retry_enabled=retry_enabled,
            citation_verification_enabled=True,
            conflict_detection_enabled=False,
        )
    )


def create_evidence(score):
    return [
        SearchResult(
            Chunk(
                "chunk_1",
                "doc_1",
                "Python is a programming language.",
                "python.txt",
            ),
            score,
        )
    ]


@pytest.mark.parametrize("score", [0.0, 0.10, 0.49])
def test_low_relevance_triggers_early_abstention(score):
    pipeline = create_pipeline()

    pipeline.store.search = Mock(
        return_value=create_evidence(score)
    )

    pipeline.generator.generate = Mock()
    pipeline.verifier.verify = Mock()
    pipeline.conflict_detector.detect = Mock()

    report = pipeline.ask("What is Python?")

    assert report.decision == "abstain"
    assert report.risk_score == 1.0
    assert report.answer is None

    pipeline.generator.generate.assert_not_called()
    pipeline.verifier.verify.assert_not_called()
    pipeline.conflict_detector.detect.assert_not_called()


def test_empty_index_triggers_early_abstention():
    pipeline = create_pipeline()

    pipeline.generator.generate = Mock()
    pipeline.verifier.verify = Mock()
    pipeline.conflict_detector.detect = Mock()

    report = pipeline.ask("What is Python?")

    assert report.decision == "abstain"
    assert report.risk_score == 1.0
    assert report.retrieved == []
    assert report.claims == []
    assert report.citations == []

    pipeline.generator.generate.assert_not_called()
    pipeline.verifier.verify.assert_not_called()
    pipeline.conflict_detector.detect.assert_not_called()


def test_failed_retrieval_retry_abstains():
    pipeline = create_pipeline(retry_enabled=True)

    pipeline.store.search = Mock(
        return_value=create_evidence(0.10)
    )

    pipeline.store.search_many = Mock(
        return_value=create_evidence(0.20)
    )

    pipeline.generator.generate = Mock()
    pipeline.verifier.verify = Mock()
    pipeline.conflict_detector.detect = Mock()

    report = pipeline.ask("What is Python?")

    assert report.decision == "abstain"
    assert report.retrieval_attempts == 2
    assert report.risk_score == 1.0

    pipeline.store.search_many.assert_called_once()
    pipeline.generator.generate.assert_not_called()
    pipeline.verifier.verify.assert_not_called()
    pipeline.conflict_detector.detect.assert_not_called()


def test_successful_retrieval_retry_continues_pipeline():
    pipeline = create_pipeline(retry_enabled=True)

    pipeline.store.search = Mock(
        return_value=create_evidence(0.10)
    )

    pipeline.store.search_many = Mock(
        return_value=create_evidence(0.95)
    )

    report = pipeline.ask("What is Python?")

    assert report.decision == "answer"
    assert report.retrieval_attempts == 2
    assert report.citation_coverage == 1.0


def test_sufficient_evidence_continues_pipeline():
    pipeline = create_pipeline()

    pipeline.store.search = Mock(
        return_value=create_evidence(0.95)
    )

    report = pipeline.ask("What is Python?")

    assert report.decision == "answer"
    assert report.retrieval_attempts == 1
    assert report.citations == ["chunk_1"]
