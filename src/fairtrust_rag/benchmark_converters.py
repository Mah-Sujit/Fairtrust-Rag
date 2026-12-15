
"""Convert QA benchmarks into a common research format."""

import hashlib
import json
import random

from pathlib import Path


def normalize_text(text):

    return " ".join(text.split())


def stable_id(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def question_key(question):

    return normalize_text(
        question.casefold()
    ).rstrip("?").strip()


def make_context(title, text, dataset):

    title = normalize_text(title)
    text = normalize_text(text)

    if not text:
        raise ValueError("Empty context")

    fingerprint = stable_id(
        text.casefold()
    )

    document_id = stable_id(
        title + "\0" + text
    )[:24]

    return {
        "document_id": document_id,
        "source": f"{dataset}/{document_id}.txt",
        "title": title,
        "text": text,
        "context_fingerprint": fingerprint,
    }


def convert_hotpotqa(path):

    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    if not isinstance(data, list):
        raise ValueError("Expected HotpotQA JSON list")

    cases = []

    for item in data:

        contexts = []

        title_to_source = {}

        for title, sentences in item["context"]:

            context = make_context(
                title,
                " ".join(sentences),
                "hotpotqa",
            )

            contexts.append(context)

            title_to_source[title] = context["source"]

        supporting_facts = []

        for title, sentence_index in item["supporting_facts"]:

            if title not in title_to_source:
                raise ValueError(
                    f"Missing supporting document: {title}"
                )

            supporting_facts.append({
                "title": title,
                "sentence_index": sentence_index,
                "source": title_to_source[title],
            })

        references = [item["answer"]]

        cases.append({
            "case_id": f"hotpotqa_{item['_id']}",
            "source_dataset": "hotpotqa",
            "official_split": "development_distractor",
            "question": normalize_text(item["question"]),
            "reference_answers": references,
            "gold_answer": references[0],
            "expected_decision": "answer",
            "question_type": item.get("type", "unknown"),
            "difficulty": item.get("level"),
            "group": "all",
            "evidence_condition": "supplied_distractors",
            "contexts": contexts,
            "supporting_facts": supporting_facts,
            "supporting_documents": list(dict.fromkeys(
                fact["source"]
                for fact in supporting_facts
            )),
            "split_group_keys": [
                context["context_fingerprint"]
                for context in contexts
            ],
        })

    return cases


def convert_squad_v2(path):

    payload = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    cases = []

    for article in payload["data"]:

        title = article["title"]

        article_key = (
            "squad_article:"
            + stable_id(
                normalize_text(title).casefold()
            )
        )

        for paragraph in article["paragraphs"]:

            context = make_context(
                title,
                paragraph["context"],
                "squad_v2",
            )

            for question in paragraph["qas"]:

                impossible = question["is_impossible"]

                references = list(dict.fromkeys(
                    answer["text"]
                    for answer in question["answers"]
                    if answer["text"].strip()
                ))

                if impossible:
                    references = []

                elif not references:
                    raise ValueError(
                        "Answerable SQuAD case has no reference"
                    )

                cases.append({
                    "case_id": f"squad_v2_{question['id']}",
                    "source_dataset": "squad_v2",
                    "official_split": "development",
                    "question": normalize_text(
                        question["question"]
                    ),
                    "reference_answers": references,
                    "gold_answer": (
                        references[0]
                        if references else None
                    ),
                    "expected_decision": (
                        "abstain"
                        if impossible else "answer"
                    ),
                    "question_type": "reading_comprehension",
                    "difficulty": None,
                    "group": "all",
                    "evidence_condition": (
                        "unanswerable"
                        if impossible else "answerable"
                    ),
                    "contexts": [context],
                    "supporting_facts": [],
                    "supporting_documents": (
                        []
                        if impossible
                        else [context["source"]]
                    ),
                    "split_group_keys": [
                        context["context_fingerprint"],
                        article_key,
                    ],
                })

    return cases


def unique_questions(cases):

    seen = set()
    result = []

    for case in cases:

        key = question_key(case["question"])

        if key and key not in seen:

            seen.add(key)

            result.append(case)

    return result


def sample_cases(
    hotpot_cases,
    squad_cases,
    hotpot_count=500,
    squad_count=500,
    seed=42,
):

    if hotpot_count < 1 or squad_count < 2:
        raise ValueError("Invalid sample size")

    rng = random.Random(seed)

    hotpot = unique_questions(hotpot_cases)

    squad = unique_questions(squad_cases)

    if len(hotpot) < hotpot_count:
        raise ValueError("Insufficient HotpotQA questions")

    selected_hotpot = rng.sample(
        hotpot,
        hotpot_count,
    )

    used = {
        question_key(case["question"])
        for case in selected_hotpot
    }

    squad = [
        case for case in squad
        if question_key(case["question"]) not in used
    ]

    answerable = [
        case for case in squad
        if case["expected_decision"] == "answer"
    ]

    unanswerable = [
        case for case in squad
        if case["expected_decision"] == "abstain"
    ]

    answerable_count = squad_count // 2

    unanswerable_count = (
        squad_count - answerable_count
    )

    if (
        len(answerable) < answerable_count
        or len(unanswerable) < unanswerable_count
    ):
        raise ValueError("Insufficient SQuAD questions")

    selected = (
        selected_hotpot
        + rng.sample(answerable, answerable_count)
        + rng.sample(unanswerable, unanswerable_count)
    )

    rng.shuffle(selected)

    return selected


def read_jsonl(path):

    with Path(path).open(
        encoding="utf-8"
    ) as handle:

        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def write_jsonl(path, records):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Avoid overwriting existing benchmark splits.
    with path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        for record in records:

            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )
