"""Count spoken words in script/narration.md per slide (italic cues and headings excluded).

Usage: uv run python scripts/narration_stats.py [--wpm 140]
"""

import argparse
import re
from pathlib import Path


def spoken_words(text: str) -> int:
    text = re.sub(r"\*[^*]+\*", " ", text)  # italic cues are not read aloud
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.,-]*", text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wpm", type=int, default=140)
    parser.add_argument("--path", default="script/narration.md")
    args = parser.parse_args()
    sections = re.split(r"^## ", Path(args.path).read_text(), flags=re.M)[1:]
    total = 0
    for section in sections:
        title, _, body = section.partition("\n")
        body = body.split("\n---", 1)[0]
        words = spoken_words(body)
        total += words
        print(f"{words:5d} words  {words / args.wpm:4.1f} min  {title.strip()}")
    print(f"{total:5d} words  {total / args.wpm:4.1f} min  TOTAL at {args.wpm} wpm")


if __name__ == "__main__":
    main()
