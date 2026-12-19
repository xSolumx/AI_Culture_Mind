"""Retrieve short training sentences and propose local edits for whole-turn search."""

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
        b"his my her thy your our their",
        b"him me her thee us them you",
        b"he she",
        b"shall must may will cannot can should would could",
        b"never ever now yet still then thus",
        b"the this that",
        b"and but for",
    )
]


def content(text):
    return {t for t in words(text) if len(t) >= 3 and t not in COMMON}


def build(lex):
    rows = []
    by_word = defaultdict(list)
    for block in lex.text.split(b"\n\n"):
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
            rows.append(sentence[:1].upper() + sentence[1:])
    return rows, by_word


def changes(lex, sentence, topics):
    matches = list(re.finditer(rb"[a-z]+(?:'[a-z]+)*", sentence.lower()))
    t = [m[0] for m in matches]
    for i, w in enumerate(t):
        a = t[i - 1] if i else b"^"
        b = t[i + 1] if i + 1 < len(t) else b"$"
        choices = set()
        for group in ALTERNATIVES:
            if w in group:
                choices.update(group)
        if w not in COMMON and w not in topics:
            choices.update(topics)
        for x in sorted(choices - {w}):
            if not (
                lex.counts[1].get((a,), {}).get(x)
                and lex.counts[1].get((x,), {}).get(b)
            ):
                continue
            if not i:
                x = x.capitalize()
            yield sentence[: matches[i].start()] + x + sentence[matches[i].end() :]
    for sep in re.finditer(rb"[,;:] ", sentence):
        first, second = sentence[: sep.start()], sentence[sep.end() :]
        if len(words(first)) >= 3 and len(words(second)) >= 3:
            yield first + b"."
            yield second[:1].upper() + second[1:]


def proposals(lex, store, prompt, limit):
    rows, by_word = store
    bodies = passages(prompt)
    latest = content(bodies[-1])
    topic = latest | content(bodies[0])
    used = Counter(t for p in bodies[1:] for t in words(p))
    topics = sorted({w for w in topic if used[w] < 2 and lex.vocab[w]})
    indices = sorted({i for w in topics for i in by_word.get(w, ())})
    if len(indices) < 24:
        indices = range(len(rows))
    result = {}
    for i in indices:
        original = rows[i]
        for line in changes(lex, original, topics):
            if line in result or not compatible(line, prompt):
                continue
            t = words(line)
            if topics and not set(t).intersection(topics):
                continue
            if not admissible(lex, prompt, line):
                continue
            result[line] = original.decode()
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
