"""Evaluation only. Independent comedies and full-turn reply offsets."""

import hashlib
from urllib.request import urlopen

from ..score import turns
from ..trust.plays import REV, pairs, parse, shingles

SOURCES = {
    "asyoulikeit": "848c6b7fccdb87aeb8d0fb1e461fcc2c6ff5958195f6d4364cdeb9df5acb8ec7",
    "much_ado": "edd3c781d777b1a6abca76e15b6c3f4b8a79fd7d9e63b920d16588d53051d1be",
    "twelfth_night": "0b738f028caa2541d96838a859c14152d690272970649cb82f428ce1dfcc7106",
}


def play(folder, name):
    path = folder / (name + ".html")
    if not path.exists():
        folder.mkdir(exist_ok=True, parents=True)
        with urlopen(
            f"https://raw.githubusercontent.com/TheMITTech/shakespeare/{REV}/{name}/full.html",
            timeout=40,
        ) as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != SOURCES[name]:
            raise ValueError("download mismatch")
        with path.open("xb") as f:
            f.write(raw)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCES[name]:
        raise ValueError("wrong source")
    if name == "asyoulikeit":
        # Numbered scene introduction before the first speaker, not sung words.
        raw = raw.replace(b"<A NAME=2.5.1>SONG.</A><br>", b"")
    text, cases, meta = parse(raw)
    meta.update(source=SOURCES[name], body=hashlib.sha256(text).hexdigest())
    return text, {"strict": pairs(cases, True), "roles": pairs(cases, False)}, meta


def independent(folder, tiny):
    known = set(shingles(tiny))
    for name in SOURCES:
        text, groups, meta = play(folder, name)
        words = shingles(text)
        meta.update(overlap=sum(w in known for w in words), windows=len(words))
        if meta["overlap"]:
            raise ValueError("check overlap")
        yield name, text, groups, meta


def bodies(text):
    events = turns(text)
    return {
        end: text[end:nxt].rstrip()
        for (_, end, _), (nxt, _, _) in zip(
            events, [*events[1:], (len(text), 0, None)], strict=True
        )
    }
