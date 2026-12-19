"""Optional recombination of short clauses. No held-out text or authored replies."""

import itertools
import random
import re
from collections import defaultdict

from ..score import turns
from .search import compatible, words

# Avoid treating common function words and forms of address as scene topics.
FUNCTION = set(
    b"what when where which while that with this these those their there then shall would should could might must wilt will your ours thee thou thine hath have hast more were here from upon pray well good very what doth thou know he is make even some said than this such tell come them they come been how about thus like most give nothing".split()
)
TITLES = set(
    b"lord liege grace sir madam lady master cousin prince father mother brother sister husband wife son daughter".split()
)


def subjects(lex, body):
    return {
        w
        for w in words(body)
        if len(w) >= 3 and w not in FUNCTION and 2 <= lex.vocab[w] < 420
    }


def passages(prompt):
    events = turns(prompt)
    return [
        prompt[end:stop].strip()
        for (_, end, _), (stop, _, _) in itertools.pairwise(events)
    ]


def index(lex):
    starts = defaultdict(list)
    endings = defaultdict(list)
    whole = defaultdict(list)
    first = []
    for passage in lex.text.split(b"\n\n"):
        for match in re.finditer(rb"[^.!?]+[.!?]", passage):
            line = b" ".join(match[0].split())
            if not line or any(ch in line for ch in (b"--", b"(", b")", b'"')):
                continue
            line = line[:1].upper() + line[1:]
            t = words(line)
            if len(t) < 2:
                continue
            if len(t) <= 6:
                for w in set(t):
                    whole[w].append(line)
                if len(t) <= 4 and line[-1] != 63:
                    first.append(line)
            for p in re.finditer(rb"[,;:] ", line):
                left = line[: p.start()]
                right = line[p.end() :]
                if 2 <= len(words(left)) <= 6 and b"," not in left:
                    for w in set(words(left)):
                        starts[w].append(left)
                if 3 <= len(words(right)) <= 7 and b"," not in right:
                    for w in set(words(right)):
                        endings[w].append(right)
    # Sort sets before sampling to make fixed seeds independent of hash randomization.
    return tuple(
        {k: sorted(set(v)) for k, v in m.items()} for m in (starts, endings, whole)
    ), sorted(set(first))


def focus(lex, prompt):
    parts = passages(prompt)
    recent = subjects(lex, parts[-1])
    previous = subjects(lex, parts[0]) | set().union(
        *(subjects(lex, p) for p in parts[-3:-1])
    )
    return recent, previous


def phrases(lex, store, prompt, seed, count):
    """Try topical fragments in opening and closing positions."""
    (starts, ends, whole), first = store
    rng = random.Random(seed)
    recent, prior = focus(lex, prompt)
    topics = sorted(recent | prior)
    if not topics:
        return {}
    options = {}
    for _ in range(count * 15):
        topic = rng.choice(topics)
        other = rng.choice(topics)
        pick = rng.randrange(4)
        left = rng.choice(starts.get(topic) or whole.get(topic) or first)
        right = rng.choice(ends.get(other) or whole.get(other) or first)
        if pick == 0:
            left = rng.choice(first)
        elif pick == 1:
            right = rng.choice(first)
        elif pick == 2:
            left = rng.choice(whole.get(topic) or first)
            right = rng.choice(whole.get(other) or first)
        if not (set(words(left + b" " + right)) & set(topics)):
            continue
        if left.endswith((b".", b"?", b"!")):
            joined = left + b" " + right[:1].upper() + right[1:]
        else:
            joined = (
                left
                + b", "
                + (
                    right
                    if right.startswith((b"I ", b"I'", b"O "))
                    else right[:1].lower() + right[1:]
                )
            )
        if len(joined) <= 96 and compatible(joined, prompt):
            options[joined] = [left.decode(), right.decode()]
            if len(options) >= count:
                break
    return options


def admissible(lex, prompt, line):
    t = words(line)
    if len(t) < 5 or len(t) > 14 or len(set(t)) < 0.8 * len(t):
        return False
    if b" " + b" ".join(t) + b" " in lex.stream:
        return False
    prior = words(prompt)
    triples = set(zip(prior, prior[1:], prior[2:]))
    if any(tri in triples for tri in zip(t, t[1:], t[2:])):
        return False
    if any(w in TITLES and w not in prior for w in t):
        return False
    return not any(
        w in (b"i", b"my", b"mine") and t[i - 1 : i] == [w] for i, w in enumerate(t)
    )


def bonus(lex, prompt, line, recent, earlier):
    t = words(line)
    matched = set(t) & recent
    carried = set(t) & (earlier - recent)
    overlap = sum(min(1, (420 - lex.vocab[w]) / 250) for w in matched)
    link = 0.42 * min(overlap, 1.3) + 0.22 * min(len(carried), 1)
    last = passages(prompt)[-1]
    if last.endswith(b"?") and line.endswith(b"?"):
        link -= 0.17
    if line.count(b"?") > 1:
        link -= 0.22
    if b"?" in line[:-1]:
        link -= 0.10
    if b"!" in line[:-1]:
        link -= 0.06
    return link
