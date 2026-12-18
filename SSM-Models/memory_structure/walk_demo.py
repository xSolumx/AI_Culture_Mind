"""Apply a saved local order learner to a user-written map. No hidden rule is loaded."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .compiler import lookup

HERE = Path(__file__).parent


def learned():
    rows = json.loads((HERE / "artifacts" / "order_sm75.json").read_text())["rows"]
    row = next(r for r in rows if r["world"] == "d4" and r["seed"] == 3547)
    return row["options"][row["winner"]]["transitions"], row["decision_logits"]


def endpoint(table, word):
    if not isinstance(word, str) or not word or not set(word) <= set("0123"):
        raise ValueError("each operation word must use only digits 0 to 3")
    state = 0
    for symbol in word:
        state = table[state][int(symbol)]
    return state


def walk(graph):
    table, policy = learned()
    nodes = list(graph["values"])
    if not 1 <= len(nodes) <= 255:
        raise ValueError("use between 1 and 255 locations")
    here = graph["start"]
    edges = {name: [] for name in nodes}
    for origin, word, target in graph["links"]:
        edges[origin].append((endpoint(table, word), nodes.index(target)))
    path = [here]
    log = []
    for bit, word in graph["queries"]:
        if bit not in (0, 1):
            raise ValueError("query symbol must be 0 or 1")
        key = endpoint(table, word)
        newest = policy[bit] > 0
        records = edges[here] if newest else edges[here][::-1]
        labels = torch.tensor([[-1, -1, -1, nodes.index(here)]]).expand(
            len(records) + 1, 4
        )
        keys = torch.tensor([[k for k, _ in records] + [key]])
        values = torch.tensor([[v for _, v in records]], dtype=torch.long)
        found = int(lookup(labels[None], keys, values))
        target = nodes[found] if found >= 0 else None
        log.append(
            {
                "from": here,
                "word": word,
                "address": key,
                "read": "newest" if newest else "oldest",
                "to": target,
            }
        )
        path.append(target)
        if target is None:
            return path, log, None
        here = target
    return path, log, graph["values"][here]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, nargs="?", default=HERE / "example_map.json")
    args = parser.parse_args()
    path, steps, result = walk(json.loads(args.map.read_text(encoding="utf-8")))
    for i, event in enumerate(steps, 1):
        print(
            f"{i:2}  {event['from']}  {event['word']} -> address {event['address']}  "
            f"{event['read']} -> {event['to']}"
        )
    print("Route  ", " -> ".join(str(n) for n in path))
    print("Answer ", result if result is not None else "missing")
