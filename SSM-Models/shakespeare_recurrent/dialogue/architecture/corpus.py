"""Load only the five reserved plays, check overlap and retain full reply spans."""

import hashlib
from urllib.request import urlopen

from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes

from ..plan.corpus import bodies
from ..plan.echo import measure
from ..trust.plays import REV, pairs, parse, shingles

SOURCES = {
    "cleopatra": "cb4e5a1e4edb60c73eb7921fa2c4433be4f3e95416cdcfe317f8856638b42742",
    "julius_caesar": "1b820bfeedb45303ab059f4c6c1bce3b9d7ce130a2422116aa0bc4581ee031fa",
    "merchant": "39cb40b75efbef5b23df3cb984dda2db2914c2d4f77ba72d1978ae463a2e0d00",
    "midsummer": "b6a1f8fd3099cfc1f8d4199907ebcc9ad7a673d8a154a08904eda95f18fb547e",
    "two_gentlemen": "3cedd433df03b617c9b5d66481b3e778970a3e1306da4a147ba997311c6bfeb0",
}


def nonoverlap(group, body):
    return [(a, n, b, m) for a, n, b, m in group if a + len(body[a]) <= b - 512]


def source(folder, k):
    path = folder / (k + ".html")
    if path.exists():
        raw = path.read_bytes()
    else:
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(
            f"https://raw.githubusercontent.com/TheMITTech/shakespeare/{REV}/{k}/full.html",
            timeout=45,
        ) as r:
            raw = r.read()
    if hashlib.sha256(raw).hexdigest() != SOURCES[k]:
        raise ValueError(k)
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if k == "midsummer":
        raw = raw.replace(b"<A NAME=4.1.1>lying asleep.</A><br>", b"")
    return parse(raw)


def plays(folder):
    tiny = b"".join(
        bytes(tiny_shakespeare_bytes(split, offline=True)[0].tolist())
        for split in ("train", "validation", "test")
    )
    known = set(shingles(tiny))
    for k, sha in SOURCES.items():
        text, ex, meta = source(folder, k)
        grams = shingles(text)
        if known.intersection(grams):
            raise ValueError("overlap")
        body = bodies(text)
        raw = {
            name: pairs(ex, strict)
            for name, strict in (("roles", False), ("strict", True))
        }
        groups = {name: nonoverlap(g, body) for name, g in raw.items()}
        lengths = {
            i: len(body[i]) for g in groups.values() for case in g for i in case[::2]
        }
        study = {
            "cases": groups,
            "lengths": lengths,
            "meta": {
                **meta,
                "source": sha,
                "windows": len(grams),
                "original": {name: len(g) for name, g in raw.items()},
            },
        }
        study["gap"] = measure(text, study)
        yield k, text, body, study
