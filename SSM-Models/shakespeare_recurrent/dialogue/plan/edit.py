"""Retrieve short training sentences and propose local edits for whole-turn search."""

import itertools
import math
import re
from collections import Counter, defaultdict

from .bidirectional import IGNORE, QUEST
from .phrases import TITLES, admissible, passages
from .search import compatible, words

NOISE = set(
    b"beseech thank lord lords grace majesty sir madam madame worship worships highness sovereign noble gracious gentleman honour liege pardon".split()
)
COMMON = (
    IGNORE
    | NOISE
    | set(
        b"o i a and but am as to it of the in an or so be by all can if him her him his its our us one do for is let me on was at were now till yet you he she they we mine thy i'll thou not no my are them have your go will love".split()
    )
    - {b"love", b"go"}
)
# General pronoun changes and time/modal substitutions. Require corpus evidence
# for both neighbouring bigrams and rescore every result under the language model.
ALTERNATIVES = [
    g.split()
    for g in (
        b"his my thy your our their",
        b"him me thee us them",
        b"he she",
        b"shall must may will cannot can should would could",
        b"never ever now yet still then thus",
        b"this that",
        b"and but",
    )
]


def content(text):
    return {t for t in words(text) if len(t) >= 3 and t not in COMMON}


def build(lex):
    rows = []
    by_word = defaultdict(list)
    blocks = lex.text.split(b"\n\n")
    for pos, block in enumerate(blocks):
        for raw in re.findall(rb"[^.!?]+[.!?]", block):
            sentence = b" ".join(raw.split())
            if not re.fullmatch(rb"[A-Za-z',;: ]+[.?!]", sentence):
                continue
            tokens = words(sentence)
            if not 4 <= len(tokens) <= 12 or len(sentence) > 88:
                continue
            if any(t in NOISE for t in tokens):
                continue
            # Do not introduce another named character or place mid-sentence.
            if any(
                m[0] not in (b"I", b"O") and not m[0].startswith(b"I'")
                for m in re.finditer(rb"\b[A-Z][A-Za-z']*", sentence[1:])
            ):
                continue
            for w in sorted(set(tokens)):
                by_word[w].append(len(rows))
            previous = (
                words(blocks[pos - 1])[-36:]
                if pos and block.strip().startswith(raw.strip())
                else []
            )
            rows.append((sentence[:1].upper() + sentence[1:], previous))
    return rows, by_word


def changes(lex, sentence):
    matches = list(re.finditer(rb"[a-z]+(?:'[a-z]+)*", sentence.lower()))
    t = [m[0] for m in matches]
    for i, w in enumerate(t):
        a = t[i - 1] if i else b"^"
        b = t[i + 1] if i + 1 < len(t) else b"$"
        choices = set()
        for group in ALTERNATIVES:
            if w in group:
                choices.update(group)
        if w == b"that" and a not in {b"^", b"in", b"to", b"of", b"for", b"on"}:
            continue
        if w == b"his" and b == b"$":
            continue
        for x in sorted(choices - {w}):
            if not (
                lex.counts[1].get((a,), {}).get(x)
                and lex.counts[1].get((x,), {}).get(b)
            ):
                continue
            if x in t or (
                w in ALTERNATIVES[1]
                and a
                not in {b"with", b"to", b"on", b"for", b"by", b"from", b"of", b"at"}
            ):
                continue
            if not i:
                x = x.capitalize()
            yield sentence[: matches[i].start()] + x + sentence[matches[i].end() :]


def proposals(lex, store, prompt, limit):
    rows, by_word = store
    bodies = passages(prompt)
    latest = content(bodies[-1])
    topic = latest | content(bodies[0])
    used = Counter(t for p in bodies[1:] for t in words(p))
    topics = sorted({w for w in topic if used[w] < 2 and lex.vocab[w]})
    prior = words(bodies[-1])
    bigrams = set(itertools.pairwise(prior))
    indices = {i for w in topics for i in by_word.get(w, ())}
    # Include responses to similar previous turns, even with no topic echo.
    extra = {}
    for i, (_, previous) in enumerate(rows):
        if not previous:
            continue
        common = bigrams.intersection(itertools.pairwise(previous))
        bonus = 0.17 * len(common) + 0.30 * len(latest.intersection(previous))
        if bonus:
            extra[i] = min(0.74, bonus)
    indices = (
        sorted(indices | set(extra))
        if len(indices) + len(extra) >= 12
        else range(len(rows))
    )
    result = {}
    for i in indices:
        original, previous = rows[i]
        for line in changes(lex, original):
            if line in result or not compatible(line, prompt):
                continue
            t = words(line)
            if topics and not set(t).intersection(topics) and i not in extra:
                continue
            if not admissible(lex, prompt, line):
                continue
            result[line] = {
                "source": original.decode(),
                "preceding": " ".join(w.decode() for w in previous),
                "bonus": extra.get(i, 0.0),
            }
    order = sorted(result, key=lambda x: lex.fluency(words(x)), reverse=True)
    return {k: result[k] for k in order[:limit]}


def relevance(lex, prompt, line):
    bodies = passages(prompt)
    latest = content(bodies[-1])
    opening = content(bodies[0])
    t = words(line)
    hits = content(line)
    used = Counter(t for p in bodies[1:] for t in words(p))
    old = words(bodies[-1])

    def matched(items):
        return min(
            1.0,
            sum(
                min(1.0, math.log(2000 / max(lex.vocab[w], 1)) / 3)
                for w in items & hits
                if used[w] < 2
            ),
        )

    val = 0.48 * matched(latest) + 0.27 * matched(opening - latest)
    val -= 0.29 * sum(
        w in {b"him", b"his", b"he", b"she", b"her", b"them", b"they"}
        and w not in words(prompt)
        for w in t
    )
    val -= 0.25 * sum(w in used and w not in latest for w in hits)
    if len(hits) < 2:
        val -= 0.17
    val -= 0.31 * sum(max(0, used[w] - 1) for w in hits)
    val -= 0.44 * sum(w in NOISE for w in t)
    val -= 0.26 * sum(w in TITLES and w not in old for w in t)
    if bodies[-1].endswith(b"?"):
        val += 0.17 * (
            t[0]
            in (
                b"i",
                b"i'll",
                b"we",
                b"no",
                b"yes",
                b"nay",
                b"ay",
                b"it",
                b"he",
                b"she",
            )
        )
        if line.endswith(b"?"):
            val -= 0.24
    if len(bodies) > 1 and not bodies[-1].endswith(b"?"):
        val += 0.22 * (line.endswith(b"?") and t[0] in QUEST)
    if any(w in old for w in (b"thee", b"thou", b"thy")) and b"you" in t:
        val -= 0.18
    return val
