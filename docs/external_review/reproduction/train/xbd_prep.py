"""Download the xBD mirror used by the author (HF dataset hannan022/xview2-xbd) and extract PNGs, as notebook 02 cell 4 does.

    python xbd_prep.py --out ./xbd --workers 4          # all shards: train 17, tier3 21, hold 6, test 6 (~24 GB downloaded)

Resumable: extracted shards are listed in <out>/extracted.txt. Parquet files are deleted after extraction.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import re
from pathlib import Path

REPO = "hannan022/xview2-xbd"


def split_of(p):
    return re.search(r"(train|test|hold|tier3)", p).group(1)


def pick_shards(shards, limit_per_split):
    """The first `limit_per_split` shards of each split (train, tier3, hold, test). None keeps all shards. For a quick test of the pipeline."""
    if not limit_per_split:
        return list(shards)
    seen, out = {}, []
    for s in sorted(shards):
        k = split_of(s)
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= limit_per_split:
            out.append(s)
    return out


def work(args):
    shard, out_root, tmp = args
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    out = Path(out_root) / split_of(shard)
    out.mkdir(parents=True, exist_ok=True)
    local = hf_hub_download(REPO, shard, repo_type="dataset", local_dir=tmp)
    n = 0
    for batch in pq.ParquetFile(local).iter_batches(batch_size=8):
        for r in batch.to_pylist():
            name = r["image_name"].rsplit("/", 1)[-1]
            (out / f"{name}_pre.png").write_bytes(r["t1_image"]["bytes"])
            (out / f"{name}_post.png").write_bytes(r["t2_image"]["bytes"])
            (out / f"{name}_mask.png").write_bytes(r["t2_mask"]["bytes"])
            n += 1
    os.remove(local)
    return shard, n


def main():
    from huggingface_hub import HfApi
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./xbd")
    ap.add_argument("--tmp", default="./hf_tmp")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-per-split", type=int, default=None, help="download only the first N shards of each split (quick test, about 1 GB per shard)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    shards = pick_shards(sorted(f.path for f in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True) if f.path.endswith(".parquet")),
                         a.limit_per_split)
    done_file = out / "extracted.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    todo = [s for s in shards if s not in done]
    print(f"{len(shards)} shards, {len(done)} done, {len(todo)} to do", flush=True)
    with multiprocessing.Pool(a.workers) as pool:
        for i, (shard, n) in enumerate(pool.imap_unordered(work, [(s, str(out), a.tmp) for s in todo]), 1):
            with open(done_file, "a") as f:
                f.write(shard + "\n")
            print(f"[{i}/{len(todo)}] {shard}: {n} pairs", flush=True)
    for s in ("train", "tier3", "hold", "test"):
        print(s, len(list((out / s).glob("*_mask.png"))), "pairs")


if __name__ == "__main__":
    main()
