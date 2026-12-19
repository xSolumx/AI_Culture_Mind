"""Pinned MIT Shakespeare, used only for independent evaluation."""

import hashlib
import html
import re
from typing import NamedTuple
from urllib.request import urlopen

REV = "6b82db852c7322dd33e95db347f0ddfc812c6409"
DIGESTS = {
    "hamlet": "f677d3c9a7ccb82b5f9ec20f9327fdc6e357e2311366a16ad64d656517d82866",
    "macbeth": "d1489188f81c4f0ff4b8ed8df5154df76a79ccb0ec8328a577a3fbf89bd113b7",
    "othello": "ea95d7b751d67809b2cd8792ad3ca55a36aa8c8d7979165e53c9f34d8036a08d",
}
WORDS = re.compile(rb"[a-z]+(?:'[a-z]+)*")
LABEL = re.compile(rb"(?:\A|\n\n)[A-Z][A-Za-z .,&'-]{0,48}:\n")


class Exchange(NamedTuple):
    end: int
    n: int
    speakers: tuple
    context: frozenset
    reply: frozenset


def source(folder, name):
    expected = DIGESTS[name]
    path = folder / (name + ".html")
    if not path.exists():
        folder.mkdir(exist_ok=True, parents=True)
        with urlopen(
            f"https://raw.githubusercontent.com/TheMITTech/shakespeare/{REV}/{name}/full.html",
            timeout=40,
        ) as response:
            buf = response.read()
        if hashlib.sha256(buf).hexdigest() != expected:
            raise ValueError("download mismatch")
        with path.open("xb") as fh:
            fh.write(buf)
    buf = path.read_bytes()
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError("play hash mismatch")
    return buf


def parse(buf):
    text = buf.decode("latin1")
    scenes = re.split(r"(?i)<h3>SCENE\b[^<]*</h3>", text)[1:]
    body = bytearray()
    cases = []
    labels = 0
    total = 0
    empty = 0
    directions = 0
    for scene in scenes:
        boundary = len(body)
        previous = None
        parts = re.split(r"(?i)<a name=speech\d+><b>(.*?)</b></a>", scene)
        # Othello 5.2.1 is a numbered stage direction before the first speaker.
        intro = re.findall(r"(?i)<a name=[\d.]+>(.*?)</a>", parts[0])
        if intro and intro != ["a light burning."]:
            raise ValueError("unknown scene preamble")
        directions += len(intro)
        together = []
        for name, chunk in zip(parts[1::2], parts[2::2], strict=True):
            labels += 1
            speaker = html.unescape(name).strip().rstrip(":").encode("ascii")
            lines = re.findall(r"(?i)<a name=[\d.]+>(.*?)</a>", chunk)
            total += len(lines)
            speech = (
                "\n".join(html.unescape(t).strip() for t in lines if t.strip())
                .strip()
                .encode("ascii")
            )
            if not speech:
                empty += 1
                together.append(speaker)
                continue
            if together:
                speaker = b" & ".join([*together, speaker])
                together = []
            if not LABEL.fullmatch(speaker + b":\n"):
                raise ValueError(speaker)
            start = len(body)
            body.extend(speaker + b":\n")
            end = len(body)
            n = min(64, len(speech))
            if (
                n >= 12
                and end - 512 >= boundary
                and previous is not None
                and previous[0] >= end - 512
            ):
                prefix = bytes(body[end - 512 : end])
                cases.append(
                    Exchange(
                        end,
                        n,
                        (previous[1], speaker),
                        frozenset(WORDS.findall(prefix.lower())),
                        frozenset(WORDS.findall(speech[:n].lower())),
                    )
                )
            previous = start, speaker
            body.extend(speech + b"\n\n")
        if together:
            raise ValueError("missing speech")
    if (
        labels + total + directions != len(re.findall(r"(?i)<a name=", text))
        or not scenes
    ):
        raise ValueError("unparsed speech or line anchors")
    return (
        bytes(body),
        cases,
        {
            "scenes": len(scenes),
            "speeches": labels - empty,
            "line_anchors": total,
            "joined": empty,
            "directions": directions,
        },
    )


def pairs(cases, matched):
    used = set()
    result = []
    for i, a in enumerate(cases):
        if a.end in used:
            continue
        for b in cases[i + 1 :]:
            if b.end in used or b.end - a.end < 640 or a.speakers != b.speakers:
                continue
            if matched and ((a.reply | b.reply) & (a.context ^ b.context)):
                continue
            result.append((a.end, a.n, b.end, b.n))
            used.update((a.end, b.end))
            break
    return result


def shingles(text):
    words = WORDS.findall(LABEL.sub(b"\n", text).lower())
    return [b" ".join(words[i : i + 12]) for i in range(len(words) - 11)]


def prepare(folder, tiny):
    known = set(shingles(tiny))
    for name, sha in DIGESTS.items():
        body, cases, stats = parse(source(folder, name))
        grams = shingles(body)
        matched = pairs(cases, True)
        relaxed = pairs(cases, False)
        stats.update(
            html_sha256=sha,
            text_sha256=hashlib.sha256(body).hexdigest(),
            bytes=len(body),
            windows12=len(grams),
            shared12=sum(k in known for k in grams),
            eligible=len(cases),
            matched=len(matched),
            relaxed=len(relaxed),
        )
        yield name, body, stats, {"matched": matched, "relaxed": relaxed}
