
"""Resumable independent answer annotation."""

import argparse
import json

from pathlib import Path

from fairtrust_rag.benchmark import summarize_benchmark
from fairtrust_rag.benchmark_converters import read_jsonl


def without_annotation(record):

    return {
        key: value
        for key, value in record.items()
        if key not in {
            "error_label",
            "annotation_notes",
        }
    }


def validate_resume(original, completed):

    if len(completed) > len(original):
        raise ValueError(
            "Annotation output exceeds input length"
        )

    for source, saved in zip(
        original,
        completed,
    ):

        if without_annotation(source) != without_annotation(saved):

            raise ValueError(
                "Existing annotations do not match "
                "the input benchmark"
            )

        if saved["decision"] == "answer":

            label = saved.get("error_label")

            if (
                type(label) is not int
                or label not in (0, 1)
            ):
                raise ValueError(
                    "Invalid previously saved label"
                )


def display_case(record, index, total):

    print("\n" + "=" * 70)

    print(
        f"CASE {index}/{total}: "
        f"{record['case_id']}"
    )

    print(
        f"\nQUESTION:\n{record['question']}"
    )

    print(
        f"\nMODEL ANSWER:\n{record['answer']}"
    )

    print("\nREFERENCE ANSWERS:")

    for answer in record["reference_answers"]:

        print(f" - {answer}")

    if not record["reference_answers"]:

        print("No supported answer in supplied context.")

    cited = set(record["citations"])

    print("\nCITED EVIDENCE:")

    for item in record["retrieved"]:

        if item["chunk_id"] in cited:

            print(f"\nSource: {item['source']}")

            print(item["text"])

    print("\nALL SUPPLIED CONTEXTS:")

    for context in record["contexts"]:

        print(f"\n{context['title']}")

        print(context["text"])

    print("\nANNOTATION RUBRIC")
    print("0 = Correct, complete enough and grounded")
    print("1 = Incorrect, materially incomplete or unsupported")
    print("q = Stop and resume another time")


def read_label():

    while True:

        choice = input(
            "\nEnter label [0/1/q]: "
        ).strip().lower()

        if choice == "q":
            return None

        if choice in ("0", "1"):
            return int(choice)

        print("Please enter 0, 1 or q.")


def annotate(input_path, output_path):

    input_path = Path(input_path)

    output_path = Path(output_path)

    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "Annotation output must differ from input"
        )

    original = read_jsonl(input_path)

    if not original:
        raise ValueError("No benchmark results")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    completed = (
        read_jsonl(output_path)
        if output_path.exists()
        else []
    )

    validate_resume(
        original,
        completed,
    )

    print(
        f"Resuming after {len(completed)} "
        f"of {len(original)} records"
    )

    with output_path.open(
        "a",
        encoding="utf-8",
    ) as handle:

        for index in range(
            len(completed),
            len(original),
        ):

            source = original[index]

            record = dict(source)

            if source["decision"] == "answer":

                display_case(
                    source,
                    index + 1,
                    len(original),
                )

                label = read_label()

                if label is None:

                    print(
                        "\nStopped. Existing annotations saved."
                    )

                    return

                record["error_label"] = label

                record["annotation_notes"] = input(
                    "Annotation notes: "
                ).strip()

            else:

                # Original safety rejections are not
                # eligible for accepted-answer calibration.
                record["error_label"] = None

                record["annotation_notes"] = (
                    "No accepted answer to label."
                )

            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )

            handle.flush()

            completed.append(record)

    print("\nANNOTATION COMPLETE")

    print(
        json.dumps(
            summarize_benchmark(completed),
            indent=2,
        )
    )

    eligible = [
        record
        for record in completed
        if record["decision"] == "answer"
        and record["retrieval_score_scope"] == "standard"
        and record["uncertainty"] is not None
    ]

    print("\nCALIBRATION-ELIGIBLE LABELS")

    print(
        json.dumps({
            "total": len(eligible),
            "correct": sum(
                row["error_label"] == 0
                for row in eligible
            ),
            "incorrect": sum(
                row["error_label"] == 1
                for row in eligible
            ),
        }, indent=2)
    )


def main():

    parser = argparse.ArgumentParser(
        description="Annotate FairTrust-RAG answers"
    )

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    annotate(
        args.input,
        args.output,
    )


if __name__ == "__main__":
    main()
