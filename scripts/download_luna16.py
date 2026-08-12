"""
Download the LUNA16 dataset (CT subsets + annotation CSVs).

The data is split across several Zenodo records. Rather than hardcoding
per-file download links (which can go stale), this script queries the
Zenodo API for each record's current file list and downloads from there.

Official challenge page: https://luna16.grand-challenge.org/Data/

Usage:
    python scripts/download_luna16.py --out data/raw
    python scripts/download_luna16.py --out data/raw --subsets 0 1   # partial (~12GB)
"""

import argparse
import sys
from pathlib import Path

import requests
from tqdm import tqdm

# Zenodo record IDs that together host the LUNA16 dataset.
# Verified 2026-08-10: record 3723295 = "Part 1/2" (subset0-6.zip + annotations/
# candidates/sampleSubmission CSVs, plus lung segmentations + eval script);
# record 2596479 = "Part 2/2" (subset7-9.zip).
ZENODO_RECORDS = [3723295, 2596479]
ZENODO_API = "https://zenodo.org/api/records/{record_id}"


def list_remote_files(record_id: int) -> list[dict]:
    resp = requests.get(ZENODO_API.format(record_id=record_id), timeout=30)
    resp.raise_for_status()
    data = resp.json()
    files = []
    for f in data.get("files", []):
        files.append(
            {
                "key": f["key"],
                "url": f["links"]["self"],
                "size": f.get("size", 0),
            }
        )
    return files


def download_file(url: str, dest: Path, size_hint: int = 0) -> None:
    if dest.exists() and size_hint and dest.stat().st_size == size_hint:
        print(f"  already have {dest.name}, skipping")
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", size_hint or 0))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                fh.write(chunk)
                bar.update(len(chunk))


def wanted_filename(key: str, subsets: set[int] | None) -> bool:
    if subsets is None:
        return True
    for s in subsets:
        if key == f"subset{s}.zip":
            return True
    # always grab the metadata/annotation files regardless of subset filter
    return key in {"annotations.csv", "candidates.csv", "candidates_V2.csv", "sampleSubmission.csv"}


def main():
    parser = argparse.ArgumentParser(description="Download LUNA16 dataset from Zenodo")
    parser.add_argument("--out", type=Path, default=Path("data/raw"), help="output directory")
    parser.add_argument(
        "--subsets",
        type=int,
        nargs="*",
        default=None,
        help="only download these subset indices (0-9). Default: all.",
    )
    args = parser.parse_args()

    subsets = set(args.subsets) if args.subsets is not None else None
    args.out.mkdir(parents=True, exist_ok=True)

    for record_id in ZENODO_RECORDS:
        print(f"Querying Zenodo record {record_id} ...")
        try:
            files = list_remote_files(record_id)
        except requests.RequestException as e:
            print(f"  failed to query record {record_id}: {e}", file=sys.stderr)
            continue

        for f in files:
            if not wanted_filename(f["key"], subsets):
                continue
            dest = args.out / f["key"]
            print(f"Downloading {f['key']} ({f['size'] / 1e9:.2f} GB) -> {dest}")
            download_file(f["url"], dest, size_hint=f["size"])

    print("Done. Unzip subset*.zip files under", args.out)


if __name__ == "__main__":
    main()
