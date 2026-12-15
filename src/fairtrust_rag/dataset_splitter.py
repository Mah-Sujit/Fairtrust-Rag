
"""Deterministic grouped benchmark dataset splitting."""

import random

from collections import Counter, defaultdict

from .benchmark_converters import question_key


def split_dataset(
    cases,
    seed=42,
):

    if len(cases) < 3:
        raise ValueError("At least three cases required")

    names = (
        "train",
        "validation",
        "test",
    )

    ratios = {
        "train": 0.60,
        "validation": 0.20,
        "test": 0.20,
    }

    parent = list(range(len(cases)))

    def find(index):

        while parent[index] != index:

            parent[index] = parent[
                parent[index]
            ]

            index = parent[index]

        return index

    def union(left, right):

        root_left = find(left)
        root_right = find(right)

        if root_left != root_right:

            parent[root_right] = root_left

    # Group cases connected by shared evidence.
    owners = {}

    seen_ids = set()

    for index, case in enumerate(cases):

        identifier = case["case_id"]

        if identifier in seen_ids:
            raise ValueError(
                f"Duplicate case ID: {identifier}"
            )

        seen_ids.add(identifier)

        keys = list(case["split_group_keys"])

        keys.append(
            "question:" + question_key(
                case["question"]
            )
        )

        for key in keys:

            if key in owners:

                union(
                    index,
                    owners[key],
                )

            else:

                owners[key] = index

    groups = defaultdict(list)

    for index, case in enumerate(cases):

        groups[find(index)].append(case)

    connected_groups = list(groups.values())

    if len(connected_groups) < 3:
        raise ValueError(
            "Too few independent context groups"
        )

    rng = random.Random(seed)

    rng.shuffle(connected_groups)

    connected_groups.sort(
        key=len,
        reverse=True,
    )

    splits = {
        name: []
        for name in names
    }

    def stratum(case):

        return (
            case["source_dataset"],
            case["expected_decision"],
        )

    totals = Counter(
        stratum(case)
        for case in cases
    )

    counts = {
        name: Counter()
        for name in names
    }

    for group in connected_groups:

        group_counts = Counter(
            stratum(case)
            for case in group
        )

        # Prefer the split with the largest
        # proportional remaining capacity.
        def cost(name):

            total_cost = 0.0

            for key, amount in group_counts.items():

                target = max(
                    1.0,
                    totals[key] * ratios[name],
                )

                current = counts[name][key]

                before = (
                    (current - target) / target
                ) ** 2

                after = (
                    (current + amount - target)
                    / target
                ) ** 2

                total_cost += (
                    after - before
                ) * totals[key]

            return total_cost

        selected = min(
            names,
            key=cost,
        )

        splits[selected].extend(group)

        counts[selected].update(group_counts)

    if any(
        not records
        for records in splits.values()
    ):
        raise ValueError(
            "Grouped split produced an empty partition"
        )

    for name, records in splits.items():

        rng.shuffle(records)

        splits[name] = [
            {
                **record,
                "experimental_split": name,
            }
            for record in records
        ]

    validate_splits(splits)

    return splits


def validate_splits(splits):

    identifiers = {}
    questions = {}
    contexts = {}

    for name, records in splits.items():

        for record in records:

            identifier = record["case_id"]

            if identifier in identifiers:
                raise ValueError(
                    f"Duplicate case ID: {identifier}"
                )

            identifiers[identifier] = name

            question = question_key(
                record["question"]
            )

            # Calibration scripts reject duplicate
            # questions even within one partition.
            if question in questions:
                raise ValueError(
                    "Duplicate normalized question"
                )

            questions[question] = name

            for key in record["split_group_keys"]:

                if (
                    key in contexts
                    and contexts[key] != name
                ):

                    raise ValueError(
                        f"Shared context leakage: {key}"
                    )

                contexts[key] = name


def summarize_splits(splits):

    return {
        name: {
            "questions": len(records),

            "datasets": dict(Counter(
                case["source_dataset"]
                for case in records
            )),

            "expected_decisions": dict(Counter(
                case["expected_decision"]
                for case in records
            )),
        }

        for name, records in splits.items()
    }
