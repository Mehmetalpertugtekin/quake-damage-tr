"""Download only the Turkey-EQ-2023 tiles from BRIGHT, without downloading the full archives.

BRIGHT ships one big zip per folder (pre-event.zip ~8-10 GB, target.zip ~48 MB) with all 14 events
mixed together. This script reads each zip's directory over HTTP range requests and extracts only
the files whose name contains --prefix.

We only need the pre-event optical tiles and the labels; BRIGHT's post-event images are SAR and
are replaced in this project by Maxar post-event optical imagery.

Usage:
    # 1) see which event prefixes exist and how big the Turkey subset is (downloads nothing)
    python scripts/fetch_bright_turkey.py --list-only
    # 2) try a few tiles first
    python scripts/fetch_bright_turkey.py --limit 5
    # 3) full Turkey subset
    python scripts/fetch_bright_turkey.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

SOURCES = {
    "hf": "https://huggingface.co/datasets/Kullervo/BRIGHT/resolve/main/{name}",
    "zenodo": "https://zenodo.org/records/14619797/files/{name}?download=1",
}
PARTS = {"pre-event": "pre-event.zip", "target": "target.zip"}


def event_prefix(basename: str) -> str:
    """'turkey-earthquake_00000012_pre_disaster.tif' -> 'turkey-earthquake'."""
    return basename.split("_", 1)[0]


def select_members(infos, prefix: str, limit: int | None = None):
    """Pick .tif entries whose file name starts with the event prefix."""
    chosen = [i for i in infos
              if not i.filename.endswith("/")
              and i.filename.lower().endswith((".tif", ".tiff"))
              and event_prefix(Path(i.filename).name) == prefix]
    chosen.sort(key=lambda i: i.filename)
    return chosen[:limit] if limit else chosen


def fetch_part(part: str, url: str, out_dir: Path, prefix: str, limit: int | None, list_only: bool) -> None:
    from remotezip import RemoteZip  # imported here so tests do not need it
    from tqdm import tqdm

    print(f"\n[{part}] reading archive index from {url}")
    with RemoteZip(url) as rz:
        infos = rz.infolist()
        counts = Counter(event_prefix(Path(i.filename).name) for i in infos
                         if i.filename.lower().endswith((".tif", ".tiff")))
        print(f"  events in archive: {dict(counts)}")
        members = select_members(infos, prefix, limit)
        size_mb = sum(i.compress_size for i in members) / 1e6
        print(f"  '{prefix}': {len(members)} files, ~{size_mb:,.0f} MB to download")
        if list_only or not members:
            return
        target = out_dir / part
        target.mkdir(parents=True, exist_ok=True)
        skipped = 0
        for info in tqdm(members, unit="file"):
            dest = target / Path(info.filename).name
            if dest.exists() and dest.stat().st_size == info.file_size:
                skipped += 1
                continue
            with rz.open(info) as src, open(dest, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
        print(f"  saved to {target} ({skipped} already present)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/bright")
    ap.add_argument("--prefix", default="turkey-earthquake")
    ap.add_argument("--source", choices=SOURCES, default="hf")
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N files per part")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    for part in args.parts:
        url = SOURCES[args.source].format(name=PARTS[part])
        fetch_part(part, url, Path(args.out), args.prefix, args.limit, args.list_only)


if __name__ == "__main__":
    main()
