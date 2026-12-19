"""Generate a two-speaker exchange from an opening line, with explicit casting."""

import argparse
import base64
from pathlib import Path

from ...train import SEEDS
from ..score import turns
from .model import ARMS
from .score import system
from .search import Writer, training_lexicon
from .word import load_word


def scene(writer, opening, count, seed, batch, temp):
    events = turns(opening)
    names = [m[-1] for m in events]
    if (
        len(names) != 2
        or names[0] == names[1]
        or events[-1][1] != len(opening)
        or events[0][0] != 0
        or not opening[events[0][1] : events[1][0]].strip()
    ):
        raise ValueError("expected opening speech then second speaker name and newline")
    text = opening
    for i in range(count):
        if i:
            text += b"\n\n" + names[(i + 1) % 2] + b":\n"
        r = writer.write(text, seed + i, batch, temp)
        text += r["planned"]["text"].encode()
        yield r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for param in ("root", "keys", "out"):
        p.add_argument(param, type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, default=3109)
    p.add_argument("--arm", choices=ARMS, default="jepa3")
    p.add_argument("--sample-seed", type=int, default=41)
    p.add_argument(
        "--mode",
        choices=("neural", "anchor", "restricted", "hybrid", "word"),
        default="anchor",
    )
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.77)
    p.add_argument(
        "--prompt",
        default="JULIET:\nWilt thou be gone? it is not yet near day.\n\nROMEO:\n",
    )
    p.add_argument("--encoded")
    p.add_argument(
        "--sources", action="store_true", help="Show origins and overlap on stderr"
    )
    a = p.parse_args()
    prompt = base64.b64decode(a.encoded) if a.encoded else a.prompt.encode()
    if (
        not 1 <= a.count <= 32
        or not 8 <= a.batch <= 1024
        or not 0.1 <= a.temperature <= 2
    ):
        p.error("invalid count, batch or temperature")
    models = system(a.root, a.keys, a.out, a.seed)
    weights = load_word(a.out, a.seed, a.arm) if a.mode == "word" else None
    writer = Writer(models, training_lexicon(), a.arm, mode=a.mode, word=weights)
    names = [m[-1] for m in turns(prompt)]
    print(prompt.decode(), end="", flush=True)
    for i, row in enumerate(
        scene(writer, prompt, a.count, a.sample_seed, a.batch, a.temperature)
    ):
        if i:
            print("\n" + names[(i + 1) % 2].decode() + ":")
        print(row["planned"]["text"], flush=True)
        if a.sources:
            import sys

            pick = row["planned"]
            origin = (
                pick.get("prototype") or pick["parts"] or pick.get("anchor") or "neural"
            )
            print(
                f"source={origin} longest training match={pick['train_match']}/{pick['words']} words",
                file=sys.stderr,
                flush=True,
            )
