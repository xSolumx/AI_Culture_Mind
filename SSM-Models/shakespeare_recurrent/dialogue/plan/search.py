"""Batched whole-turn proposals and reranking on the local SM75 model."""

import itertools
import math
import re
import time
from collections import Counter, defaultdict

import torch
from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from torch.nn import functional as F

from ..memory import capture, encode
from ..score import HEADER, turns
from ..trust.gate import predict
from .model import ARMS, WINDOW, contexts, pooled, transform

WORDS = re.compile(rb"[a-z]+(?:'[a-z]+)*")
STOPS = b".!?"
PUNCT = b" ,\n.!?"
LIMIT = 96


def words(x):
    return WORDS.findall(x.lower())


class Lexicon:
    """Prefix tree, observed word counts and overlap tests, all from training only."""

    def __init__(self, text):
        self.text = HEADER.sub(b"\n\n", text)
        self.counts = [defaultdict(Counter) for _ in range(4)]
        for passage in self.text.split(b"\n\n"):
            for phrase in re.split(rb"[.!?]", passage):
                tokens = words(phrase)
                if not tokens:
                    continue
                seq = [b"^"] * 3 + tokens + [b"$"]
                for i in range(3, len(seq)):
                    for n, t in enumerate(self.counts):
                        t[tuple(seq[i - n : i])][seq[i]] += 1
        self.total = [
            {h: sum(cnt.values()) for h, cnt in table.items()} for table in self.counts
        ]
        self.vocab = self.counts[0][()]
        self.stream = b" " + b" ".join(words(self.text)) + b" "
        tree = [{}]
        ends = set()
        for w in self.vocab:
            if w == b"$" or (len(w) == 1 and w not in (b"a", b"i", b"o")):
                continue
            node = 0
            for b in w:
                if b not in tree[node]:
                    tree[node][b] = len(tree)
                    tree.append({})
                node = tree[node][b]
            ends.add(node)
        # State zero begins a word. The state after a comma allows a space only.
        comma = len(tree)
        transitions = torch.full((comma + 1, 256), -1, dtype=torch.int32)
        for i, row in enumerate(tree):
            for c, j in row.items():
                transitions[i, c] = j
                if i == 0:
                    transitions[i, c - 32] = j
            if i in ends:
                transitions[i, list(PUNCT)] = 0
                transitions[i, 44] = comma
        transitions[comma, 32] = 0
        self.table = transitions

    def fluency(self, tokens):
        seq = [b"^"] * 3 + tokens + [b"$"]
        score = 0.0
        for i in range(3, len(seq)):
            prob = 0.0
            for n, table in enumerate(self.counts):
                h = tuple(seq[i - n : i])
                count = self.total[n].get(h, 0)
                if not count:
                    continue
                smoothing = 0 if not n else 2.5 * len(table[h])
                prob = (table[h][seq[i]] + smoothing * prob) / (count + smoothing)
            score += math.log(max(prob, 1e-9))
        return score / (len(tokens) + 1)

    def longest(self, tokens):
        for size in range(len(tokens), 0, -1):
            if any(
                b" " + b" ".join(tokens[i : i + size]) + b" " in self.stream
                for i in range(len(tokens) - size + 1)
            ):
                return size
        return 0


def training_lexicon():
    train, _ = tiny_shakespeare_bytes("train", offline=True)
    return Lexicon(bytes(train.tolist()))


class Decode:
    """Exact batched incremental form of the two LSTMs and 128-position attention."""

    def __init__(self, m, net, plan, prefix, batch):
        self.m = m
        self.net = net
        self.plan = plan
        with capture(m) as buf:
            record = m(prefix, cache=True)
        h1, c1, h2, c2, k, v = record["state"]
        self.one = tuple(t.expand(-1, batch, -1).contiguous() for t in (h1, c1))
        self.two = tuple(t.expand(-1, batch, -1).contiguous() for t in (h2, c2))
        self.k = k.expand(batch, -1, -1, -1).contiguous()
        self.v = v.expand(batch, -1, -1, -1).contiguous()
        self.n = prefix.size(1)
        self.initial = (record["logits"][:, -1:] + net.residual(buf[0][:, -1:], plan))[
            :, 0
        ].expand(batch, -1)

    def step(self, token):
        m = self.m
        a, self.one = m.first(m.enter(m.embedding(token[:, None])), self.one)
        b, self.two = m.second(m.middle(a), self.two)
        x = a + b
        h = m.norm(x)
        q, k, v = [
            t.view(len(token), 1, -1, 32).transpose(1, 2)
            for t in m.qkv(h).split((192, 64, 64), -1)
        ]
        theta = self.n * m.freq

        def rotate(t):
            u, v = t.chunk(2, -1)
            return torch.cat(
                (u * theta.cos() - v * theta.sin(), v * theta.cos() + u * theta.sin()),
                -1,
            )

        self.n += 1
        self.k = torch.cat((self.k[:, :, 1 - m.window :], rotate(k)), 2)
        self.v = torch.cat((self.v[:, :, 1 - m.window :], v), 2)
        x = x + m.proj(
            F.scaled_dot_product_attention(
                rotate(q),
                self.k.repeat_interleave(3, 1),
                self.v.repeat_interleave(3, 1),
            ).reshape(len(token), 1, -1)
        )
        left, gate = m.up(m.ff(x)).chunk(2, -1)
        x = x + m.down(left * F.silu(gate))
        return (
            F.linear(m.final(x), m.embedding.weight) + self.net.residual(h, self.plan)
        )[:, 0]


@torch.inference_mode()
def proposals(m, net, plan, prefix, table, batch, seed, temp):
    ids = torch.tensor([list(prefix)], device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(seed)
    dec = Decode(m, net, plan, ids, batch)
    state = torch.zeros(batch, dtype=torch.long, device="cuda")
    scores = dec.initial
    punct = torch.tensor(list(STOPS), device="cuda")
    rows = []
    for i in range(LIMIT):
        dest = table[state]
        logits = scores.masked_fill(dest < 0, -torch.inf)
        if i == 0:
            logits[:, :65] = -torch.inf
            logits[:, 91:] = -torch.inf
        if i < 10:
            logits[:, punct] = -torch.inf
        # Empirical temperature is a sampling parameter, separate from calibration.
        noise = torch.empty_like(logits).exponential_(generator=rng)
        token = (logits / temp - noise.log()).argmax(-1)
        rows.append(token)
        state = dest.gather(1, token[:, None]).squeeze(1).long()
        if i + 1 < LIMIT:
            scores = dec.step(token)
    samples = bytes(torch.stack(rows, 1).byte().flatten().cpu().tolist())
    found = {}
    for i in range(batch):
        seq = samples[i * LIMIT : (i + 1) * LIMIT]
        match = re.search(rb"[.!?]", seq)
        if match:
            line = seq[: match.end()].replace(b"\n", b" ")
            found.setdefault(line, i)
    return found


@torch.inference_mode()
def rescore(system, prefix, candidates, plan, arm):
    (m, policy, key, error), gate, arms, stats = system
    all_scores = []
    sims = []
    for i in range(0, len(candidates), 24):
        part = candidates[i : i + 24]
        sim = transform(pooled(m, part), stats) @ plan[0]
        sims.extend(sim.tolist())
        seq = torch.tensor(
            [list(prefix + x) + [0] * (LIMIT - len(x)) for x in part], device="cuda"
        )
        start = len(prefix) - 1
        ids = seq[:, :-1]
        y = seq[:, start + 1 :]
        h, b, ex, _ = encode(m, ids, policy)
        p = key.read(h, ids, b, ex)
        e = error.read(h, ids, p, start=start)
        lp = predict(b[:, start:], p[:, start:], e, gate)
        conditioned = (lp + arms[arm].residual(h[:, start:], plan)).log_softmax(-1)
        lengths = torch.tensor([len(x) for x in part], device="cuda")
        mask = torch.arange(LIMIT, device="cuda")[None] < lengths[:, None]

        def score(z, y=y, mask=mask, lengths=lengths):
            return (z.gather(-1, y[..., None]).squeeze(2) * mask).sum(-1) / lengths

        all_scores.extend(torch.stack([score(lp), score(conditioned)], 1).tolist())
    return all_scores, sims


def compatible(text, prior):
    """Exclude loops and obvious self copies. No scripted words or answers."""
    t = words(text)
    if not 4 <= len(t) <= 17 or len(set(t)) < 0.73 * len(t):
        return False
    if any(a == b for a, b in itertools.pairwise(t)):
        return False
    return b" ".join(t) not in b" ".join(words(prior))


class Writer:
    def __init__(self, system, lexicon, arm="jepa3", *, mode="anchor", word=None):
        from .bidirectional import train_tables
        from .edit import build
        from .phrases import index

        if mode not in ("anchor", "neural", "hybrid", "first", "restricted", "word"):
            raise ValueError(mode)
        if (mode == "word") != (word is not None):
            raise ValueError("missing or unexpected word decoder")
        self.word = word
        self.edits = build(lexicon) if mode == "restricted" else None
        self.mode = mode
        self.tables = train_tables(lexicon) if mode == "anchor" else None
        self.store = index(lexicon) if mode == "hybrid" else None
        self.system = system
        self.lex = lexicon
        self.table = lexicon.table.cuda()
        self.arm = arm

    @torch.inference_mode()
    def write(self, prompt, seed, batch=192, temp=0.77, *, trace=False):
        start = time.perf_counter()
        prefix = prompt[-WINDOW:]
        (m, _, _, _), _, arms, stats = self.system
        plan = arms[self.arm](contexts(m, [prefix], stats), ARMS[self.arm][0])
        if self.word is not None:
            from .word import propose

            options = propose(self.word, prefix, plan, batch, seed, temp)
        else:
            options = proposals(
                m, arms[self.arm], plan, prefix, self.table, batch, seed, temp
            )
        raw = next(iter(options), b"")
        from .edit import relevance
        from .phrases import admissible, bonus, focus, phrases

        source = {}
        anchors = {}
        edits = {}
        if self.edits is not None:
            from .edit import proposals as revise

            edits = revise(self.lex, self.edits, prompt, batch)
            for line in edits:
                options.setdefault(line, -3)
        if self.tables is not None:
            from .bidirectional import anchored, penalties

            anchors = anchored(self.lex, self.tables, prompt, seed, batch)
            for line in anchors:
                options.setdefault(line, -2)
        if self.store is not None:
            source = phrases(self.lex, self.store, prompt, seed, batch)
            for line in source:
                options.setdefault(line, -1)
        selected = [t for t in options if compatible(t, prompt)]
        if self.mode != "first":
            selected = [t for t in selected if admissible(self.lex, prompt, t)]
            recent_words, old_words = focus(self.lex, prompt)
        if not selected:
            raise ValueError("no completed proposals, increase the candidate count")
        lp, sims = rescore(self.system, prefix, selected, plan, self.arm)
        if self.mode != "first":
            neutral = b"\n\n" + turns(prefix)[-1][2] + b":\n"
            unconditioned, _ = rescore(self.system, neutral, selected, plan, self.arm)
        records = []
        last = turns(prefix)
        utterance = (
            prefix[last[-2][1] : last[-1][0]]
            if len(last) > 1
            else prefix[: last[-1][0]]
        )
        recent = set(words(utterance))
        for i, (line, (plain, planned), cosine) in enumerate(
            zip(selected, lp, sims, strict=True)
        ):
            t = words(line)
            fluency = self.lex.fluency(t)
            echo = len(
                {w for w in t if w in recent and self.lex.vocab[w] < 600 and len(w) > 3}
            )
            size = abs(len(t) - 8)
            shared = 0.14 * fluency + 0.11 * min(echo, 2) - 0.018 * size
            if self.mode != "first":
                shared = (
                    0.075 * fluency
                    - 0.018 * size
                    + bonus(self.lex, prompt, line, recent_words, old_words)
                )
                shared += 0.55 * (plain - unconditioned[i][0])
                if self.tables is not None:
                    shared -= penalties(self.lex, prompt, line)
                if self.edits is not None or self.word is not None:
                    shared = (
                        0.066 * fluency
                        - 0.014 * size
                        + relevance(self.lex, prompt, line)
                    )
                    shared += 0.40 * (plain - unconditioned[i][0])
                    if options[line] == -3:
                        shared += 0.18 + edits[line]["bonus"]
            records.append(
                {
                    "text": line.decode(),
                    "plain": plain + shared,
                    "planned": planned
                    + shared
                    + (0.42 * cosine if ARMS[self.arm][1] else 0.0),
                    "cosine": cosine,
                    "lm": plain,
                    "conditioned": planned,
                    "word_score": fluency,
                    "proposal": options[line],
                    "anchor": anchors[line] if options[line] == -2 else None,
                    **(
                        {"prototype": edits.get(line) if options[line] == -3 else None}
                        if self.edits is not None
                        else {}
                    ),
                    "parts": source[line] if options[line] == -1 else [],
                }
            )
        result = {}
        for label in ("plain", "planned"):
            best = max(records, key=lambda v: v[label])
            t = words(best["text"].encode())
            result[label] = {
                **best,
                "words": len(t),
                "train_match": self.lex.longest(t),
            }
        if trace:
            result["top"] = sorted(records, key=lambda v: -v["planned"])[:20]
        return {
            "first": raw.decode(),
            "completed": len(options),
            "eligible": len(selected),
            "seconds": time.perf_counter() - start,
            **result,
        }
