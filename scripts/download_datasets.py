
"""Download public QA benchmark development datasets."""

import argparse
import hashlib
import json
import os
import shutil

from pathlib import Path
from urllib.request import Request, urlopen


DATASETS = {
    "hotpotqa": {
        "filename": "hotpot_dev_distractor_v1.json",
        "url": (
            "https://huggingface.co/datasets/RAGLAB/data/resolve/main/eval_datasets/"
            "HotPotQA/hotpot_dev_distractor_v1.json"
        ),
        "homepage": "https://hotpotqa.github.io/",
    },
    "squad_v2": {
        "filename": "dev-v2.0.json",
        "url": (
            "https://rajpurkar.github.io/"
            "SQuAD-explorer/dataset/dev-v2.0.json"
        ),
        "homepage": (
            "https://rajpurkar.github.io/"
            "SQuAD-explorer/"
        ),
    },
}


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def validate_dataset(path, name):

    with Path(path).open(
        encoding="utf-8"
    ) as handle:

        payload = json.load(handle)

    if name == "hotpotqa":

        valid = (
            isinstance(payload, list)
            and bool(payload)
            and "context" in payload[0]
            and "supporting_facts" in payload[0]
        )

    else:

        valid = (
            isinstance(payload, dict)
            and bool(payload.get("data"))
        )

    if not valid:
        raise ValueError(
            f"Unexpected dataset format: {path}"
        )


def download_dataset(name, root):

    specification = DATASETS[name]

    destination = (
        root / specification["filename"]
    )

    if destination.exists():

        validate_dataset(
            destination,
            name,
        )

        print(f"Using existing: {destination}")

    else:

        temporary = destination.with_suffix(
            destination.suffix + ".part"
        )

        request = Request(
            specification["url"],
            headers={
                "User-Agent": "FairTrust-RAG-Research/2.0"
            },
        )

        print(f"Downloading {name}")

        try:

            with urlopen(
                request,
                timeout=120,
            ) as response:

                with temporary.open("wb") as handle:
                    shutil.copyfileobj(
                        response,
                        handle,
                    )

            validate_dataset(
                temporary,
                name,
            )

            os.replace(
                temporary,
                destination,
            )

        except Exception:

            temporary.unlink(
                missing_ok=True
            )

            raise

    return {
        "dataset": name,
        "source_url": specification["url"],
        "homepage": specification["homepage"],
        "filename": destination.name,
        "sha256": sha256_file(destination),
        "bytes": destination.stat().st_size,
        "license": "CC-BY-SA-4.0",
        "official_split": "development",
    }


def main():

    parser = argparse.ArgumentParser(
        description="Download FairTrust-RAG benchmarks"
    )

    parser.add_argument(
        "--output",
        default="data/raw",
    )

    args = parser.parse_args()

    root = Path(args.output)

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = []

    for name in DATASETS:

        manifest.append(
            download_dataset(name, root)
        )

    manifest_path = root / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nDataset download complete")

    print(
        json.dumps(manifest, indent=2)
    )


if __name__ == "__main__":
    main()
