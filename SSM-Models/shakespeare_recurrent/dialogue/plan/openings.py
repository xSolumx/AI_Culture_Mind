"""Fresh openings after development. No adjustments to search or model weights."""

import sys
from pathlib import Path

from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from .sample import scene
from .score import system
from .search import Writer, training_lexicon, words

OPENINGS = [
    ("DUKE", "I gave thee gold for silence. Why hast thou spoken?", "SERVANT"),
    ("PRINCE", "My father lives, yet thou dost wear his crown.", "KING"),
    ("JULIET", "If thou must go, leave me thy ring till morning.", "ROMEO"),
    ("CAPTAIN", "The gates are shut. How shall we save the town?", "SOLDIER"),
    ("QUEEN", "My son is banished. Shall his mother stay?", "KING"),
    ("LADY", "You swore to love me when my purse was full.", "KNIGHT"),
    ("BROTHER", "I came to beg thy pardon, not thy sword.", "SISTER"),
    ("HERALD", "The prisoner is free. Who gave the order?", "KEEPER"),
]

if __name__ == "__main__":
    root, keys, out = map(Path, sys.argv[1:4])
    lex = training_lexicon()
    writer = Writer(system(root, keys, out, 3109), lex, mode="restricted")
    results = []
    for a, line, b in OPENINGS:
        prompt = f"{a}:\n{line}\n\n{b}:\n"
        tokens = words(line.encode())
        matched = lex.longest(tokens)
        if matched == len(tokens):
            raise ValueError("training opening")
        rows = list(scene(writer, prompt.encode(), 4, 41, 384, 0.77))
        results.append(
            {
                "opening": prompt,
                "train_match": matched,
                "words": len(tokens),
                "rows": rows,
            }
        )
        print(matched, line, " / ".join(r["planned"]["text"] for r in rows), flush=True)
    write_json(
        out / "fresh.json",
        {
            "mode": "restricted",
            "seed": 3109,
            "sample_seed": 41,
            "batch": 384,
            "temperature": 0.77,
            "scenes": results,
        },
    )
