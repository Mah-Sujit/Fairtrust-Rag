
"""Demonstrate advanced query analysis and reasoning."""

import argparse
import json
import tempfile

from pathlib import Path

from fairtrust_rag.advanced_pipeline import (
    AdvancedFairTrustRAG,
)
from fairtrust_rag.config import Settings
from fairtrust_rag.pipeline import FairTrustRAG


QUESTIONS = [
    "What is Natural Language Processing?",

    "What is Python?",

    "What is the capital of the country "
    "where Lyon is located?",

    "What is the capital of the country "
    "where an unknown city is located?",

    "How do volcanoes form?",
]


FIXTURE_DOCUMENTS = {
    "nlp.txt": (
        "Natural Language Processing is a branch of "
        "artificial intelligence that enables computers "
        "to process human language."
    ),

    "programming.txt": (
        "Python is a programming language and "
        "Java is an object-oriented language."
    ),

    "location.txt": (
        "Lyon is located in the country of France."
    ),

    "capital.txt": (
        "The capital of France is Paris."
    ),

    "distractor.txt": (
        "Water freezes at zero degrees Celsius."
    ),
}


def run_demo(
    documents,
    settings,
    questions,
    compare=False,
):

    configurations = [
        ("advanced", AdvancedFairTrustRAG)
    ]

    if compare:
        configurations.insert(
            0,
            ("baseline", FairTrustRAG),
        )

    for name, pipeline_class in configurations:

        print("\n" + "=" * 70)
        print(f"PIPELINE: {name}")
        print("=" * 70)

        pipeline = pipeline_class(settings)

        count = pipeline.ingest(documents)

        print(f"Indexed chunks: {count}")

        for question in questions:

            print("\n" + "-" * 70)
            print(f"QUESTION: {question}")
            print("-" * 70)

            report = pipeline.ask(question)

            print(
                json.dumps(
                    report.to_dict(),
                    indent=2,
                    ensure_ascii=False,
                )
            )


def main():

    parser = argparse.ArgumentParser(
        description="Advanced FairTrust-RAG demo"
    )

    parser.add_argument(
        "--config",
        default="configs/default.json",
    )

    parser.add_argument(
        "--documents",
        default=None,
    )

    parser.add_argument(
        "--question",
        action="append",
    )

    parser.add_argument(
        "--compare",
        action="store_true",
    )

    args = parser.parse_args()

    settings = Settings.from_json(
        args.config
    )

    questions = args.question or QUESTIONS

    if args.documents:

        run_demo(
            args.documents,
            settings,
            questions,
            args.compare,
        )

    else:

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            for filename, text in FIXTURE_DOCUMENTS.items():

                (root / filename).write_text(
                    text,
                    encoding="utf-8",
                )

            run_demo(
                root,
                settings,
                questions,
                args.compare,
            )


if __name__ == "__main__":
    main()

