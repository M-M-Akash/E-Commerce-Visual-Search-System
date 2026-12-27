"""Download anchor/positive pairs from Hugging Face and save them as image files.

    python scripts/download_kream.py --per-category 20  # 20 pairs of each category
    python scripts/download_kream.py                    # all of the first file (~650 MB)
    python scripts/download_kream.py --shards 0 1 2     # all of these files

Output:  data/kream/<category>/<file>-<row>_<post_id>_{anchor,positive}.<ext>
The two files of a pair share the name up to the last underscore.
"""

import argparse
import io
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image

REPO = "yainage90/kream-fashion-anchor-positive-images"
TOTAL_SHARDS = 35
CATEGORIES = ["bag", "bottom", "dress", "hat", "shoes", "outer", "top"]  # the dataset's order
EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}


def save_image(data: bytes, path_without_extension: Path) -> None:
    """Writes the original bytes, so nothing is re-compressed."""
    with Image.open(io.BytesIO(data)) as image:
        extension = EXTENSIONS.get(image.format, image.format.lower())
    Path(f"{path_without_extension}.{extension}").write_bytes(data)


def save_pairs(
    parquet: pq.ParquetFile, out: Path, shard: int, wanted: dict[int, int] | None
) -> int:
    """`wanted` maps a category to the pairs still needed, and is counted down.
    None saves every row. Images are only read from the parts that have a needed row."""
    saved = first_row = 0
    # One row group (about 100 rows) at a time: the images would not all fit in memory.
    for group in range(parquet.num_row_groups):
        if wanted is not None and not any(wanted.values()):
            break
        labels = parquet.read_row_group(group, columns=["category"])["category"].to_pylist()
        picks = []
        for index, label in enumerate(labels):
            if wanted is None:
                picks.append(index)
            elif wanted[label]:
                wanted[label] -= 1
                picks.append(index)
        if picks:
            rows = parquet.read_row_group(group).take(picks).to_pylist()
            for index, row in zip(picks, rows, strict=True):
                folder = out / CATEGORIES[row["category"]]
                folder.mkdir(parents=True, exist_ok=True)
                # A post can appear more than once, so the row number keeps names unique.
                name = f"{shard:02d}-{first_row + index:05d}_{row['post_id']}"
                for kind in ("anchor", "positive"):
                    save_image(row[f"{kind}_image"]["bytes"], folder / f"{name}_{kind}")
                saved += 1
        first_row += len(labels)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--per-category",
        type=int,
        metavar="N",
        help="save N pairs of each category, looking through the files in order",
    )
    parser.add_argument(
        "--shards",
        type=int,
        nargs="+",
        choices=range(TOTAL_SHARDS),
        metavar="N",
        help=f"which of the {TOTAL_SHARDS} files to use",
    )
    parser.add_argument("--out", type=Path, default=Path("data/kream"))
    args = parser.parse_args()

    wanted = None
    if args.per_category:
        wanted = dict.fromkeys(range(len(CATEGORIES)), args.per_category)
    shards = args.shards or (range(TOTAL_SHARDS) if wanted else [0])

    for shard in shards:
        name = f"data/train-{shard:05d}-of-{TOTAL_SHARDS:05d}.parquet"
        if wanted:
            # Read over the network, fetching only the parts that are needed.
            with HfFileSystem().open(f"datasets/{REPO}/{name}", block_size=2**18) as remote:
                saved = save_pairs(pq.ParquetFile(remote), args.out, shard, wanted)
        else:
            # The whole file: kept in the Hugging Face cache, and resumed if interrupted.
            path = hf_hub_download(REPO, name, repo_type="dataset")
            saved = save_pairs(pq.ParquetFile(path), args.out, shard, None)
        print(f"shard {shard}: saved {saved} pairs to {args.out}")
        if wanted and not any(wanted.values()):
            return

    for label, missing in (wanted or {}).items():
        if missing:
            print(f"{CATEGORIES[label]}: {missing} pairs short")


if __name__ == "__main__":
    main()
