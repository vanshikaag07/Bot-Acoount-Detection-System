"""
Append one hand-written batch of 500 tweets to generated_tweets.csv.

A batch is two plain-text files, one tweet per line:
    <prefix>_bots.txt   (label 1)    and    <prefix>_humans.txt   (label 0)
Links are written as the placeholder LINK and replaced here with unique
random https://t.co/ codes.

Usage:
    python3 add_tweet_batch.py <prefix> <start_row>

Re-running for the same start_row restores the pre-batch backup first,
so a batch can be fixed and rebuilt without touching earlier rows.
"""

import csv
import random
import shutil
import string
import sys
from pathlib import Path

import pandas as pd

from check_tweets_part2 import BATCH_SIZE, BLOCK_SIZE, PART1_REFERENCE, PART1_ROWS, ROWS_PATH, TWEETS_PATH, features, LINK_RE

BACKUP_DIR = Path("backups")
rng = random.SystemRandom()


def new_link(used):
    while True:
        code = "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(10))
        url = f"https://t.co/{code}"
        if url not in used:
            used.add(url)
            return url


def category(row):
    # tweets are spread across 250-row blocks by this key so every block
    # gets its share of links, hashtags, subtle bots and short/long humans
    return (row.link, row.hashtag, row.subtle, row.short, row.mid)


def spread(tweets, capacities):
    """Deal tweets into blocks so each style category is split proportionally."""
    flags = features(tweets)
    order = list(range(len(tweets)))
    rng.shuffle(order)
    order.sort(key=lambda i: category(flags.iloc[i]))
    blocks = [[] for _ in capacities]
    for i in order:
        # give the tweet to the block that is proportionally least full
        open_blocks = [b for b, cap in enumerate(capacities) if len(blocks[b]) < cap]
        b = min(open_blocks, key=lambda b: (len(blocks[b]) / capacities[b], -capacities[b]))
        blocks[b].append(tweets[i])
    for block in blocks:
        rng.shuffle(block)  # shuffle within label inside each block
    return blocks


def main():
    prefix, start = sys.argv[1], int(sys.argv[2])
    BACKUP_DIR.mkdir(exist_ok=True)

    # one-time reference copy of rows 0-1999 (header + 2000 rows) for the checker
    if not Path(PART1_REFERENCE).exists():
        with open(TWEETS_PATH, "rb") as f:
            lines = f.readlines()
        assert len(lines) == PART1_ROWS + 1, "generated_tweets.csv is not exactly the 2000 part-1 rows"
        Path(PART1_REFERENCE).write_bytes(b"".join(lines))

    # back up the pre-batch file, or restore it if this batch is being redone
    backup = BACKUP_DIR / f"generated_tweets_before_{start}.csv"
    if backup.exists():
        shutil.copyfile(backup, TWEETS_PATH)
    else:
        shutil.copyfile(TWEETS_PATH, backup)

    existing = pd.read_csv(TWEETS_PATH, keep_default_na=False)
    assert existing.row_index.iloc[-1] == start - 1, f"file ends at row {existing.row_index.iloc[-1]}, not {start - 1}"

    rows = pd.read_csv(ROWS_PATH)
    rows = rows[(rows.row_index >= start) & (rows.row_index < start + BATCH_SIZE)].reset_index(drop=True)

    written = {}
    for label, suffix in [("1", "bots"), ("0", "humans")]:
        text = Path(f"{prefix}_{suffix}.txt").read_text(encoding="utf-8")
        written[label] = [line.strip() for line in text.splitlines() if line.strip()]

    used_links = set(existing.Tweet.str.findall(LINK_RE).explode().dropna())
    out = rows.copy()
    out["Tweet"] = ""
    for label in ("1", "0"):
        tweets = [t.replace("LINK", "{L}") for t in written[label]]
        tweets = [t.replace("{L}", new_link(used_links), 1) if "{L}" in t else t for t in tweets]
        assert not any("{L}" in t for t in tweets), "only one LINK per tweet is supported"
        label_rows = out["Bot Label"] == int(label)
        need = int(label_rows.sum())
        assert len(tweets) == need, f"label {label}: wrote {len(tweets)} tweets, batch needs {need}"

        block_ids = (out.row_index - start) // BLOCK_SIZE
        capacities = [int((label_rows & (block_ids == b)).sum()) for b in sorted(block_ids.unique())]
        blocks = spread(tweets, capacities)
        for b, block in enumerate(blocks):
            out.loc[label_rows & (block_ids == b), "Tweet"] = block

    # append in the file's own format (CRLF, minimal quoting) so earlier bytes never change
    with open(TWEETS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        for row in out.itertuples(index=False):
            writer.writerow([row.row_index, row[1], row[2], row.Tweet])
    print(f"Appended rows {start}-{start + len(out) - 1} (backup: {backup})")


if __name__ == "__main__":
    main()
