"""Run the actual learned D4 example without the hidden rules or a GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .compiler import Program, lookup


def read(program, writes, query):
    def address(word):
        if not word or not set(word) <= set("0123"):
            raise ValueError("use a nonempty string of operations 0, 1, 2 and 3")
        return int(program.keys(np.array(list(map(int, word)))))

    def label(name):
        if not 1 <= len(name) <= 4 or not name.isascii():
            raise ValueError("use one to four ASCII characters")
        return [-1] * (4 - len(name)) + list(name.encode("ascii"))

    events = [(name, word, int(value)) for name, word, value in writes]
    names = [label(name) for name, _, _ in events] + [label(query[0])]
    ids = [address(word) for _, word, _ in events] + [address(query[1])]
    values = [v for _, _, v in events]
    answer = lookup(torch.tensor([names]), torch.tensor([ids]), torch.tensor([values]))
    return ids, int(answer.item())


def example_program():
    source = Path(__file__).parent / "artifacts" / "addresses_sm75.json"
    row = next(
        r
        for r in json.loads(source.read_text())["rows"]
        if r["world"] == "d4" and r["view"] == "spin" and r["seed"] == 3251
    )
    return Program(**{k: np.array(v) for k, v in row["compiled"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", nargs=3, action="append", metavar=("NAME", "WORD", "BYTE")
    )
    parser.add_argument(
        "--read", nargs=2, metavar=("NAME", "WORD"), default=("A", "1212")
    )
    args = parser.parse_args()
    program = example_program()
    runs = (
        [args.write]
        if args.write
        else [
            [("A", "012", 17), ("A", suffix, 42), ("BA", "1212", 9)]
            for suffix in ("2121", "2112")
        ]
    )
    for writes in runs:
        keys, answer = read(program, writes, args.read)
        for (name, word, v), key in zip(writes, keys[:-1], strict=True):
            print(f"Write {v} under {name} {word}  ->  {name} address {key}")
        print(
            f"Read {' '.join(args.read)} at address {keys[-1]}  ->  {answer if answer >= 0 else 'missing'}\n"
        )
