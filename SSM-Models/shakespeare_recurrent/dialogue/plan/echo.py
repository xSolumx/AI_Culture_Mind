"""Does the planner prefer the real exchange when word overlap favors the swap?"""

import json
import sys
from pathlib import Path
from statistics import mean

from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from ..trust.plays import WORDS
from .corpus import SOURCES, play


def measure(text, study):
    # Reproduce the comparison window including names. Matched pairs must tie.
    def gap(case):
        a, n, b, m = case
        first, second = (set(WORDS.findall(text[x - 512 : x].lower())) for x in (a, b))
        left, right = (
            set(WORDS.findall(text[x : x + k].lower())) for x, k in ((a, n), (b, m))
        )
        return (
            len(first & left)
            + len(second & right)
            - len(second & left)
            - len(first & right)
        )

    if any(gap(case) for case in study["cases"]["strict"]):
        raise ValueError("broken lexical matching")
    return [gap(case) for case in study["cases"]["roles"]]


def report(scores, gaps):
    # Pooled over pairs. Average the same three seeds for each comparison.
    for label, sign in (("misleading", -1), ("equal", 0), ("helpful", 1)):
        indexes = [
            (name, i)
            for name, values in gaps.items()
            for i, x in enumerate(values)
            if (x > 0) - (x < 0) == sign
        ]
        print(label, len(indexes))
        for arm in ("bare", "byte1", "byte3", "jepa1", "jepa3", "trust", "trust_jepa3"):
            d = [
                row["roles"]["language"][arm]["delta"][i]
                for name, i in indexes
                for row in scores[name]["rows"]
            ]
            print(
                arm,
                sum(x > 0 for x in d),
                round(mean(x > 0 for x in d), 4),
                round(mean(d), 5),
            )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    scores = json.loads((out / "score.json").read_text())["studies"]
    gaps = {}
    for name in SOURCES:
        text, groups, meta = play(out / "source", name)
        if (
            meta["body"] != scores[name]["meta"]["body"]
            or [list(c) for c in groups["roles"]] != scores[name]["cases"]["roles"]
        ):
            raise ValueError(name)
        gaps[name] = measure(text, scores[name])
    write_json(out / "echo.json", gaps)
    report(scores, gaps)
