"""
Checks for part 2 of the generated tweets (rows 2000-12499).

Usage:
    python3 check_tweets_part2.py            # checks the most recent batch of 500
    python3 check_tweets_part2.py 2000       # checks the batch starting at row 2000
"""

import collections
import hashlib
import re
import sys

import pandas as pd

TWEETS_PATH = "generated_tweets.csv"
ROWS_PATH = "rows_to_fill_part2.csv"
PART1_REFERENCE = "backups/generated_tweets_part1_original.csv"
PART1_ROWS = 2000
BATCH_SIZE = 500
BLOCK_SIZE = 250

LINK_RE = re.compile(r"https?://\S+")
TCO_RE = re.compile(r"https://t\.co/[A-Za-z0-9]{10}(?![A-Za-z0-9])")
HASHTAG_RE = re.compile(r"#\w")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿←-⇿‼⁉️]")
WORD_RE = re.compile(r"[a-z0-9']+")


def features(tweets):
    """Per-tweet style flags used by both the checker and the batch builder."""
    t = pd.Series(tweets)
    n = t.str.len()
    has_link = t.str.contains(LINK_RE)
    has_emoji = t.apply(lambda s: bool(EMOJI_RE.search(s)))
    return pd.DataFrame({
        "link": has_link,
        "hashtag": t.str.contains(HASHTAG_RE),
        "emoji": has_emoji,
        "subtle": ~has_link & ~has_emoji,
        "short": n < 60,
        "mid": (n >= 60) & (n <= 150),
        "long": n > 150,
    })


def shingles(text, size=6):
    # 6-word phrases, ignoring links, case and punctuation
    words = WORD_RE.findall(LINK_RE.sub(" ", text.lower()))
    return {" ".join(words[i:i + size]) for i in range(len(words) - size + 1)}


def first_two(text):
    return " ".join(text.lower().split()[:2])


def pct(series):
    return f"{100 * series.mean():.1f}%" if len(series) else "-"


def main():
    df = pd.read_csv(TWEETS_PATH, keep_default_na=False)
    rows = pd.read_csv(ROWS_PATH)
    part2 = df.iloc[PART1_ROWS:]
    start = int(sys.argv[1]) if len(sys.argv) > 1 else PART1_ROWS + ((len(part2) - 1) // BATCH_SIZE) * BATCH_SIZE
    batch = df[(df.row_index >= start) & (df.row_index < start + BATCH_SIZE)]
    problems = []

    def check(name, ok, value):
        print(f"| {name:<52} | {str(value):<22} | {'OK' if ok else 'FAIL'} |")
        if not ok:
            problems.append(name)

    print(f"\nBATCH rows {start}-{start + len(batch) - 1}\n")
    print(f"| {'check':<52} | {'value':<22} | ok?  |")
    print(f"|{'-' * 54}|{'-' * 24}|------|")

    # --- rows 0-1999 untouched ---
    with open(TWEETS_PATH, "rb") as f:
        current_head = b"".join(f.readlines()[:PART1_ROWS + 1])
    with open(PART1_REFERENCE, "rb") as f:
        original_head = f.read()
    check("rows 0-1999 byte-identical to original", current_head == original_head,
          hashlib.md5(current_head).hexdigest()[:10])

    # --- row alignment ---
    expected = rows.iloc[:len(part2)].reset_index(drop=True)
    got = part2[["row_index", "User ID", "Bot Label"]].reset_index(drop=True)
    check("rows added (this batch)", len(batch) == BATCH_SIZE, len(batch))
    check("total rows in file", True, len(df))
    check("bots / humans (this batch)", True,
          f"{int(batch['Bot Label'].sum())} / {int((batch['Bot Label'] == 0).sum())}")
    matches = got.equals(expected)
    check("row_index / User ID / Bot Label match part2 file", matches, "match" if matches else "MISMATCH")

    # --- hard rules (whole file for duplicates, part 2 for length) ---
    lengths = part2.Tweet.str.len()
    check("blank tweets (part 2)", (part2.Tweet.str.strip() == "").sum() == 0, int((part2.Tweet.str.strip() == "").sum()))
    check("duplicate tweets (whole file)", df.Tweet.duplicated().sum() == 0, int(df.Tweet.duplicated().sum()))
    out_of_range = int(((lengths < 20) | (lengths > 280)).sum())
    check("outside 20-280 chars (part 2)", out_of_range == 0, out_of_range)
    leftovers = int(part2.Tweet.str.contains(r"LINK|xxxx", regex=True).sum())
    check("leftover LINK / xxxx placeholders (part 2)", leftovers == 0, leftovers)
    links = df.Tweet.str.findall(LINK_RE).explode().dropna()
    part2_links = part2.Tweet.str.findall(LINK_RE).explode().dropna()
    bad_links = int((~part2_links.str.fullmatch(TCO_RE.pattern)).sum())
    check("malformed links (part 2)", bad_links == 0, bad_links)
    check("duplicate links (whole file)", links.duplicated().sum() == 0, int(links.duplicated().sum()))

    # --- shared 6-word phrases: any part-2 tweet sharing one with any other row ---
    owner = collections.defaultdict(set)
    for idx, text in zip(df.row_index, df.Tweet):
        for s in shingles(text):
            owner[s].add(idx)
    clashes = {s: ids for s, ids in owner.items() if len(ids) > 1 and max(ids) >= PART1_ROWS}
    check("shared 6-word phrases involving part 2", len(clashes) == 0, len(clashes))
    for s, ids in list(clashes.items())[:10]:
        print(f"    clash: '{s}' rows {sorted(ids)}")

    # --- two-word openings per label (batch and all of part 2) ---
    for label, name in [(1, "bot"), (0, "human")]:
        for scope_name, scope in [("batch", batch), ("part 2", part2)]:
            texts = scope[scope["Bot Label"] == label].Tweet
            top, count = collections.Counter(map(first_two, texts)).most_common(1)[0]
            share = count / len(texts)
            check(f"max 2-word opening, {name}s ({scope_name})", share <= 0.015,
                  f"{100 * share:.1f}% '{top}'")

    # --- style targets per batch and per 250-row block ---
    print("\nSTYLE TARGETS")
    print("| scope | bot link (48) | bot hashtag (13) | subtle bot (20) | human link (5) | human hashtag (9) "
          "| human link/hash (13) | human <60 (45) | human 60-150 (40) | human >150 (15) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    scopes = [("batch", batch)]
    for b0 in range(start, start + len(batch), BLOCK_SIZE):
        scopes.append((f"rows {b0}-{b0 + BLOCK_SIZE - 1}", batch[(batch.row_index >= b0) & (batch.row_index < b0 + BLOCK_SIZE)]))
    scopes.append(("all part 2", part2))
    targets = {"bot_link": 48, "bot_hashtag": 13, "subtle": 20, "human_link": 5, "human_hashtag": 9,
               "human_either": 13, "short": 45, "mid": 40, "long": 15}
    for scope_name, scope in scopes:
        bf = features(scope[scope["Bot Label"] == 1].Tweet.tolist())
        hf = features(scope[scope["Bot Label"] == 0].Tweet.tolist())
        values = {"bot_link": bf.link, "bot_hashtag": bf.hashtag, "subtle": bf.subtle,
                  "human_link": hf.link, "human_hashtag": hf.hashtag, "human_either": hf.link | hf.hashtag,
                  "short": hf.short, "mid": hf.mid, "long": hf.long}
        print(f"| {scope_name} | " + " | ".join(pct(v) for v in values.values()) + " |")
        if scope_name != "all part 2":
            for key, target in targets.items():
                if abs(100 * values[key].mean() - target) > 5:
                    problems.append(f"{key} {100 * values[key].mean():.1f}% vs {target}% in {scope_name}")

    # --- samples ---
    print("\nSAMPLES")
    for label, name in [(1, "bot"), (0, "human")]:
        for text in batch[batch["Bot Label"] == label].Tweet.sample(3, random_state=start).tolist():
            print(f"  [{name}] {text}")

    print("\nRESULT:", "ALL CHECKS PASSED" if not problems else "PROBLEMS: " + "; ".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
