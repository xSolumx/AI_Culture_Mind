"""Post hoc non-generative response selection controls. No fitting."""

import sys
from pathlib import Path

from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from ..score import turns
from ..trust.plays import WORDS
from .corpus import plays


def words(x):
    return set(WORDS.findall(x.lower()))


def segment(p):
    marks = turns(p)
    if len(marks) == 1 and p.startswith(b"\n"):
        return segment(p[1:])
    if len(marks) < 2:
        raise ValueError("no previous speech")
    return p[marks[-2][1] : marks[-1][0]]


def delta(a, b, u, v):
    return len(a & u) + len(b & v) - len(a & v) - len(b & u)


def score(text, body, cases):
    result = {"history": [], "last": [], "history_whole": []}
    for a, n, b, m in cases:
        first, second = (text[i - 512 : i] for i in (a, b))
        x, y = words(first), words(second)
        u, v = words(body[a][:n]), words(body[b][:m])
        result["history"].append(delta(x, y, u, v))
        result["last"].append(
            delta(words(segment(first)), words(segment(second)), u, v)
        )
        result["history_whole"].append(delta(x, y, words(body[a]), words(body[b])))
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    result = {}
    for k, text, body, study in plays(out / "source"):
        v = {group: score(text, body, cases) for group, cases in study["cases"].items()}
        if v["roles"]["history"] != study["gap"] or any(v["strict"]["history"]):
            raise ValueError("lexical mismatch")
        result[k] = v
    write_json(out / "lexical.json", result)
