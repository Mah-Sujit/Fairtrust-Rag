
"""Regression tests for the experimental research framework."""

import pytest

from fairtrust_rag.models import Chunk, SearchResult
from fairtrust_rag.research_verification import (
    WindowNLIVerifier,
    evidence_windows,
    parse_check,
    scope_exception,
)
from fairtrust_rag.research_metrics import (
    apply_research_calibration,
    choose_threshold,
    fit_research_calibrator,
    risk_coverage_curve,
    summarize_results,
    validate_partitions,
)


ENTAILMENT = [-4.0, 8.0, -4.0]

CONTRADICTION = [8.0, -4.0, -4.0]

NEUTRAL = [-4.0, -4.0, 8.0]


class FakeJudge:

    def __init__(self, response):

        self.response = response

        self.calls = []

    def request(self, system, payload):

        self.calls.append(payload)

        return self.response


class FakeNLI:

    def __init__(
        self,
        contextual_scores=NEUTRAL,
    ):

        self.contextual_scores = contextual_scores

    def predict(self, pairs):

        output = []

        for premise, claim in pairs:

            if premise == claim:

                output.append(ENTAILMENT)

            elif premise == "She is not a doctor.":

                output.append(CONTRADICTION)

            elif (
                premise.startswith("Emily Clarke")
                and "She is not a doctor." in premise
            ):

                output.append(self.contextual_scores)

            elif (
                premise == "Alice Morgan is not a doctor."
            ):

                output.append(CONTRADICTION)

            else:

                output.append(NEUTRAL)

        return output


def make_evidence(identifier, text):

    return SearchResult(
        chunk=Chunk(
            chunk_id=identifier,

            document_id=identifier,

            source=f"{identifier}.txt",

            text=text,
        ),

        score=1.0,
    )


def valid_scope_response():

    return {
        "different_scope": True,

        "premise_quote": "Emily Clarke",

        "claim_quote": "Alice Morgan",

        "reason": "The statements refer to different people.",
    }


def test_context_window():

    windows = evidence_windows(
        "Emily Clarke works at a school. "
        "She is not a doctor."
    )

    assert len(windows) == 2

    assert windows[1][0] == "She is not a doctor."

    assert "Emily Clarke" in windows[1][1]


def test_context_radius_zero():

    windows = evidence_windows(
        "Alice works at a hospital. "
        "She is a doctor.",
        radius=0,
    )

    assert all(
        sentence == context
        for sentence, context in windows
    )


def test_verified_scope_exception():

    assert scope_exception(
        FakeJudge(valid_scope_response()),

        "She is not a doctor.",

        "Emily Clarke works at a school. "
        "She is not a doctor.",

        "Alice Morgan is a doctor.",
    )


def test_invented_scope_quote_rejected():

    response = valid_scope_response()

    response["premise_quote"] = "Daniel Brooks"

    assert not scope_exception(
        FakeJudge(response),

        "She is not a doctor.",

        "Emily Clarke works at a school. "
        "She is not a doctor.",

        "Alice Morgan is a doctor.",
    )


def test_contextual_exception_with_support():

    claim = "Alice Morgan is a doctor."

    verifier = WindowNLIVerifier(
        scope_client=FakeJudge(
            valid_scope_response()
        ),

        cross_encoder=FakeNLI(),
    )

    result = verifier.verify(
        [claim],

        [
            make_evidence("support", claim),

            make_evidence(
                "other",

                "Emily Clarke works at a school. "
                "She is not a doctor.",
            ),
        ],
    )[0]

    assert result.status == "supported"

    assert any(
        event["scope_exception"]
        for event in verifier.events
    )


def test_contextual_exception_cannot_create_support():

    verifier = WindowNLIVerifier(
        scope_client=FakeJudge(
            valid_scope_response()
        ),

        cross_encoder=FakeNLI(),
    )

    result = verifier.verify(
        ["Alice Morgan is a doctor."],

        [
            make_evidence(
                "other",

                "Emily Clarke works at a school. "
                "She is not a doctor.",
            )
        ],
    )[0]

    assert result.status == "insufficient_evidence"


def test_genuine_negation_preserved():

    claim = "Alice Morgan is a doctor."

    verifier = WindowNLIVerifier(
        scope_client=FakeJudge(
            valid_scope_response()
        ),

        cross_encoder=FakeNLI(),
    )

    result = verifier.verify(
        [claim],

        [
            make_evidence("support", claim),

            make_evidence(
                "conflict",
                "Alice Morgan is not a doctor.",
            ),
        ],
    )[0]

    assert result.status == "contradicted"


def test_contextual_contradiction_preserved():

    claim = "Alice Morgan is a doctor."

    verifier = WindowNLIVerifier(
        scope_client=FakeJudge(
            valid_scope_response()
        ),

        cross_encoder=FakeNLI(
            contextual_scores=CONTRADICTION
        ),
    )

    result = verifier.verify(
        [claim],

        [
            make_evidence("support", claim),

            make_evidence(
                "other",

                "Emily Clarke works at a school. "
                "She is not a doctor.",
            ),
        ],
    )[0]

    assert result.status == "contradicted"


def test_positive_check_requires_quote():

    result = parse_check(
        {
            "passed": True,
            "quotes": [],
            "reason": "Valid answer",
        },

        {
            "E1": "Atlas opened in London."
        },
    )

    assert not result.valid

    assert not result.passed


def test_valid_independent_check():

    result = parse_check(
        {
            "passed": True,

            "quotes": [{
                "id": "E1",
                "quote": "opened in London",
            }],

            "reason": "The requested city is established.",
        },

        {
            "E1": "Atlas opened in London."
        },
    )

    assert result.valid

    assert result.passed


@pytest.mark.parametrize(
    "invalid_value",
    ["true", 1, None, []],
)
def test_invalid_judge_boolean(invalid_value):

    result = parse_check(
        {
            "passed": invalid_value,
            "quotes": [],
            "reason": "Invalid value",
        },

        {},
    )

    assert not result.valid


def make_row(
    identifier,
    label=0,
    score=0.9,
    split="train",
    decision="answer",
):

    return {
        "case_id": identifier,

        "question": f"Question {identifier}?",

        "answer": (
            f"Answer {identifier}."
            if decision == "answer"
            else None
        ),

        "decision": decision,

        "expected_decision": "answer",

        "citations": ["c1"] if decision == "answer" else [],

        "configuration_signature": "research_signature",

        "experimental_split": split,

        "split_group_keys": [
            f"group_{identifier}"
        ],

        "annotation_total": 1,

        "error_label": label,

        "label_source": "human",

        "annotator": "reviewer",

        "uncertainty": {
            "best_semantic_score": score,

            "mean_semantic_score": score,

            "minimum_claim_support": score,

            "mean_claim_support": score,

            "best_reranker_logit": None,
        },
    }


def test_calibrator_requires_labels():

    rows = [
        make_row("a", label=None),
        make_row("b", label=1),
    ]

    with pytest.raises(ValueError):

        fit_research_calibrator(
            rows,
            signature="research_signature",
            minimum_samples=2,
            minimum_per_class=1,
        )


def test_calibrator_requires_both_classes():

    rows = [
        make_row("a", label=0),
        make_row("b", label=0),
    ]

    with pytest.raises(ValueError):

        fit_research_calibrator(
            rows,
            signature="research_signature",
            minimum_samples=2,
            minimum_per_class=1,
        )


def test_logistic_calibrator_learns():

    rows = [
        make_row("a", label=0, score=0.95),

        make_row("b", label=0, score=0.90),

        make_row("c", label=1, score=0.25),

        make_row("d", label=1, score=0.20),
    ]

    model = fit_research_calibrator(
        rows,
        signature="research_signature",
        minimum_samples=4,
        minimum_per_class=2,
    )

    correct_risk = model.predict_error(
        rows[0]["uncertainty"]
    )

    incorrect_risk = model.predict_error(
        rows[-1]["uncertainty"]
    )

    assert correct_risk < incorrect_risk


def test_partition_leakage_rejected():

    train = make_row("train")

    validation = make_row(
        "validation",
        split="validation",
    )

    validation["split_group_keys"] = (
        train["split_group_keys"]
    )

    with pytest.raises(ValueError):

        validate_partitions({
            "train": [train],
            "validation": [validation],
        })


def test_incomplete_annotations_rejected():

    row = make_row("train")

    row["annotation_total"] = 2

    with pytest.raises(ValueError):

        validate_partitions({
            "train": [row]
        })


def test_risk_coverage_ties():

    predictions = [
        {
            "probability": 0.2,
            "label": 0,
        },

        {
            "probability": 0.2,
            "label": 1,
        },

        {
            "probability": 0.8,
            "label": 1,
        },
    ]

    curve = risk_coverage_curve(
        predictions,
        total_questions=6,
    )

    # Both tied predictions must enter together.
    assert len(curve["points"]) == 3

    assert curve["points"][1]["accepted_count"] == 2

    assert curve["points"][1]["selective_error"] == 0.5

    assert curve["maximum_available_coverage"] == 0.5


def test_threshold_selection():

    predictions = [
        {"probability": 0.1, "label": 0},

        {"probability": 0.2, "label": 0},

        {"probability": 0.9, "label": 1},
    ]

    selected = choose_threshold(
        predictions,
        total_questions=5,
        target_error=0.0,
        minimum_accepted=2,
    )

    assert selected["threshold"] == 0.2

    assert selected["accepted_count"] == 2


def test_no_feasible_threshold():

    selected = choose_threshold(
        [{"probability": 0.1, "label": 1}],

        total_questions=1,

        target_error=0.0,

        minimum_accepted=1,
    )

    assert selected is None


def test_zero_answer_coverage():

    result = summarize_results([
        make_row(
            "abstained",
            label=None,
            decision="abstain",
        )
    ])

    assert result["answer_coverage"] == 0.0

    assert result["selective_error_rate"] is None

    assert result["correct_answer_coverage"] == 0.0


def test_unlabelled_answers_not_treated_as_correct():

    result = summarize_results([
        make_row("unlabelled", label=None)
    ])

    assert result["selective_error_rate"] is None

    assert result["correct_answer_coverage"] is None


def test_calibration_cannot_override_abstention():

    training = [
        make_row("a", label=0, score=0.95),

        make_row("b", label=1, score=0.20),
    ]

    model = fit_research_calibrator(
        training,

        signature="research_signature",

        minimum_samples=2,

        minimum_per_class=1,
    )

    row = make_row(
        "abstained",

        label=None,

        decision="abstain",
    )

    result = apply_research_calibration(
        model,
        row,
        threshold=1.0,
    )

    assert result["calibrated_decision"] == "abstain"

    assert result["calibrated_answer"] is None

    assert result["estimated_error_probability"] is None
