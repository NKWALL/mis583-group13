"""Download the official MultiCite five-sentence classification splits.

The default downloads train/dev only. Test requires --include-test and should
remain held out until model selection and evaluation choices are finalized.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import ssl
from urllib.request import urlopen

import certifi


BASE_URL = "https://raw.githubusercontent.com/allenai/multicite/master/data/classification_5_context"


def download_split(split: str, output_dir: Path) -> Path:
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{split}.json"
    if destination.exists():
        print(f"Keeping existing {destination}")
        return destination
    url = f"{BASE_URL}/{split}.json"
    with urlopen(url, timeout=90, context=ssl.create_default_context(cafile=certifi.where())) as response:
        payload = response.read()
    if not payload.lstrip().startswith(b"["):
        raise ValueError(f"Unexpected response for {url}")
    destination.write_bytes(payload)
    print(f"Downloaded {destination} ({len(payload)} bytes)")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("official_classification_5_context"))
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    for split in ("train", "dev", "test") if args.include_test else ("train", "dev"):
        download_split(split, args.output)


if __name__ == "__main__":
    main()
