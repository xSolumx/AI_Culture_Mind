"""Word-level proposals conditioned on an anchor, learned from training speech only."""

import random
import re
from collections import Counter, defaultdict
from itertools import pairwise

from ..score import turns
from .phrases import FUNCTION, TITLES, focus, passages
from .search import words

PUNCT = (b".", b"!", b"?")
START = b"^"
SEP = b","
IGNORE = FUNCTION | set(
    b"dost dost didst art doth has had near away about day may can mine here there was say let sir ever hath now thus like very wherefore should thee thine".split()
)
QUEST = set(
    b"who where why when how which what dost hast wilt canst wouldst shall is did doth didst are art was".split()
)


def train_tables(lex):
    tables = [[defaultdict(list) for _ in range(3)] for _ in range(2)]
    # Duplicate list entries preserve the empirical continuation probabilities.
    for speech in lex.text.split(b"\n\n"):
        for sentence in re.findall(rb"[^.!?]+[.!?]", speech):
            seq = re.findall(rb"[a-z]+(?:'[a-z]+)*|,", sentence.lower())
            if len(seq) < 2:
                continue
            for direction, order in enumerate((seq, seq[::-1])):
                items = (
                    [START] * 3 + order + [sentence[-1:] if not direction else START]
                )
                for i in range(3, len(items)):
                    for n, table in enumerate(tables[direction], 1):
                        table[tuple(items[i - n : i])].append(items[i])
    return tables


def grow(seed, table, rng, budget):
    path = list(seed)
    for _ in range(budget):
        n = min(len(path), 3)
        if n > 1 and rng.random() < 0.19:
            n -= 1
        while n and tuple(path[-n:]) not in table[n - 1]:
            n -= 1
        if not n:
            return None
        w = rng.choice(table[n - 1][tuple(path[-n:])])
        if w == START or w in PUNCT:
            return path, w
        if w == path[-1] or (w in path and len(w) > 3 and w not in FUNCTION):
            return None
        path.append(w)
    return None


def format_line(seq, mark):
    line = b" ".join(
        w[:1].upper() + w[1:] if w == b"i" or w.startswith(b"i'") else w for w in seq
    )
    return line[:1].upper() + line[1:].replace(b" ,", b",") + mark


def anchored(lex, tables, prompt, seed, count):
    rng = random.Random(seed + 1103)
    recent, earlier = focus(lex, prompt)
    events = turns(prompt)
    names = set().union(*(words(t[-1]) for t in events))
    memory = Counter(w for p in passages(prompt)[1:] for w in words(p))
    available = (recent | earlier) - IGNORE - names
    topics = sorted(w for w in available if memory[w] < 2)
    if not topics:
        topics = sorted(available)
    if not topics:
        return {}
    # Prefer the most recent speaker while allowing a return to the opening.
    topics += sorted(set(topics) & recent)
    output = {}
    prior = set(words(prompt))
    for _ in range(35 * count):
        w = rng.choice(topics)
        back = grow([w], tables[1], rng, 10)
        if back is None:
            continue
        forward = grow(back[0][::-1], tables[0], rng, 15 - len(back[0]))
        if forward is None:
            continue
        seq, mark = forward
        if (
            not 5 <= len(seq) <= 14
            or seq[0] == SEP
            or seq[-1] == SEP
            or seq.count(SEP) > 2
        ):
            continue
        if any(x in TITLES and x not in prior for x in seq):
            continue
        if any(a == b for a, b in pairwise(seq)):
            continue
        line = format_line(seq, mark)
        if len(line) > 96 or b" " + b" ".join(words(line)) + b" " in lex.stream:
            continue
        output[line] = w.decode()
        if len(output) >= count:
            break
    return output


def penalties(lex, prompt, line):
    tokens = words(line)
    chunks = passages(prompt)
    last = words(chunks[-1])
    people = {w for _, _, name in turns(prompt) for w in words(name)}
    value = 0.0
    is_question = line.endswith(b"?")
    if is_question != (tokens[0] in QUEST):
        value += 0.21
    if is_question and chunks[-1].endswith(b"?"):
        value += 0.1
    if any(t in people for t in tokens):
        value += 0.27
    if any(t in TITLES and t in last for t in tokens) and (
        b"my" in last and b"my" in tokens
    ):
        value += 0.29
    if any(t in TITLES for t in tokens) and tokens[-1] in TITLES and b"," in line[-15:]:
        value += 0.22
    if any(t in tokens for t in (b"thee", b"thou", b"thy")) and any(
        t in tokens for t in (b"your", b"you")
    ):
        value += 0.15
    if any(
        t in tokens
        for t in (b"i", b"i'll", b"we", b"it", b"he", b"she", b"thou", b"you", b"they")
    ):
        value -= 0.08
    previous = Counter(w for p in chunks[1:] for w in words(p))
    value += 0.16 * sum(
        previous[w] for w in set(tokens) if w not in IGNORE and lex.vocab[w] < 420
    )
    return value
