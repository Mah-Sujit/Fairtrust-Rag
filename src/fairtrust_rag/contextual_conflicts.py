
"""Experimental context-aware evidence conflict detection."""

import math
import re

from itertools import combinations

from .conflicts import NLIConflictDetector
from .models import EvidenceConflict


TEMPORAL_SCOPE = re.compile(
    r"^(in|during|until|before|after|as of)"
    r"\s+(\d{4})\b[,\s]*",
    re.IGNORECASE,
)

SUBJECT_PATTERN = re.compile(
    r"^(?P<subject>.+?)\s+"
    r"(?P<verb>is|are|was|were|has|have|had|"
    r"stated|claimed|reported|became|contains|"
    r"includes|produced|released|won)\b",
    re.IGNORECASE,
)

PRONOUNS = {
    "he", "she", "it", "they", "we",
    "this", "that", "these", "those",
    "his", "her", "their", "its",
    "who", "which", "there",
}


def normalize_statement(text):

    return " ".join(text.split()).strip()


def extract_temporal_scope(text):

    match = TEMPORAL_SCOPE.match(text)

    if match is None:
        return None, text

    scope = (
        match.group(1).casefold(),
        match.group(2),
    )

    return scope, text[match.end():].strip()


def extract_subject(text):

    text = normalize_statement(text)

    _, text = extract_temporal_scope(text)

    match = SUBJECT_PATTERN.match(text)

    if match is None:
        return None

    subject = match.group("subject").strip()

    words = subject.split()

    if not words or len(words) > 12:
        return None

    if words[0].casefold() in PRONOUNS:
        return None

    # Remove the leading definite article.
    if words[0].casefold() == "the":
        words = words[1:]

    if not words:
        return None

    # Require an explicit named-entity-like anchor.
    # This is a conservative heuristic, not full NER.
    if not any(
        word[:1].isupper()
        for word in words
    ):
        return None

    return " ".join(words).casefold()


def is_complete_statement(text):

    text = normalize_statement(text)

    if len(text.split()) < 4:
        return False

    if not text.endswith((".", "!", "?")):
        return False

    return extract_subject(text) is not None


def comparable_statements(left, right):

    if not (
        is_complete_statement(left)
        and is_complete_statement(right)
    ):
        return False

    if (
        normalize_statement(left).casefold()
        == normalize_statement(right).casefold()
    ):
        return False

    left_subject = extract_subject(left)

    right_subject = extract_subject(right)

    if left_subject != right_subject:
        return False

    left_scope, _ = extract_temporal_scope(left)

    right_scope, _ = extract_temporal_scope(right)

    # Avoid treating statements with different explicit
    # temporal scopes as directly contradictory.
    if left_scope != right_scope:
        return False

    return True


class ContextualConflictDetector(NLIConflictDetector):

    """Conservative experimental conflict detector."""

    @staticmethod
    def _contradiction_probability(scores):

        values = [
            float(value)
            for value in scores
        ]

        if len(values) != 3:
            raise ValueError(
                "Expected exactly three NLI logits"
            )

        if any(
            not math.isfinite(value)
            for value in values
        ):
            raise ValueError(
                "Non-finite NLI logits"
            )

        peak = max(values)

        exponentials = [
            math.exp(value - peak)
            for value in values
        ]

        return exponentials[0] / sum(
            exponentials
        )

    def _evidence_sentences(self, result):

        chunk = result.chunk

        text = chunk.text

        title = chunk.metadata.get("title", "")

        # Benchmark documents contain a prepended title.
        # Remove that prefix from the first chunk only.
        if (
            title
            and chunk.metadata.get("char_start") == "0"
            and text.startswith(title + " ")
        ):
            text = text[len(title):].strip()

        return self._sentences(text)

    def detect(self, evidence):

        candidates = []

        seen_pairs = set()

        for left, right in combinations(evidence, 2):

            if left.chunk.chunk_id == right.chunk.chunk_id:
                continue

            for first in self._evidence_sentences(left):

                for second in self._evidence_sentences(right):

                    if not comparable_statements(
                        first,
                        second,
                    ):
                        continue

                    if not self._has_subject_overlap(
                        first,
                        second,
                    ):
                        continue

                    pair_key = tuple(sorted((
                        normalize_statement(first).casefold(),
                        normalize_statement(second).casefold(),
                    )))

                    if pair_key in seen_pairs:
                        continue

                    seen_pairs.add(pair_key)

                    candidates.append((
                        first,
                        second,
                        left.chunk.chunk_id,
                        right.chunk.chunk_id,
                    ))

                    if len(candidates) >= self.max_pairs:
                        break

                if len(candidates) >= self.max_pairs:
                    break

            if len(candidates) >= self.max_pairs:
                break

        if not candidates:
            return 0.0, []

        pairs = []

        for left, right, _, _ in candidates:

            pairs.extend([
                (left, right),
                (right, left),
            ])

        predictions = self.model.predict(pairs)

        if len(predictions) != len(pairs):
            raise ValueError(
                "NLI prediction count mismatch"
            )

        conflicts = []

        maximum_score = 0.0

        for index, candidate in enumerate(candidates):

            forward = self._contradiction_probability(
                predictions[index * 2]
            )

            reverse = self._contradiction_probability(
                predictions[index * 2 + 1]
            )

            # Both directions must support contradiction.
            confidence = min(forward, reverse)

            maximum_score = max(
                maximum_score,
                confidence,
            )

            if confidence < self.minimum_confidence:
                continue

            left, right, left_id, right_id = candidate

            conflicts.append(
                EvidenceConflict(
                    left_chunk_id=left_id,
                    right_chunk_id=right_id,
                    left_text=left,
                    right_text=right,
                    confidence=confidence,
                )
            )

        return maximum_score, conflicts
