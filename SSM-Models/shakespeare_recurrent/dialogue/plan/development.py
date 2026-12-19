"""Development prompts, separate from the held-out reply likelihood study."""

import sys
from pathlib import Path

from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from .score import system
from .search import Writer, training_lexicon

PROMPTS = [
    "JULIET:\nWilt thou be gone? it is not yet near day.\n\nROMEO:\n",
    "KING:\nWhat news from France? Is there a peace, or war?\n\nMESSENGER:\n",
    "ROMEO:\nDost thou love me, Juliet?\n\nJULIET:\n",
    "ISABELLA:\nI pray you, sir, have mercy on my brother.\n\nANGELO:\n",
    "LADY ANNE:\nThou hast slain my husband. Wherefore dost thou smile?\n\nGLOUCESTER:\n",
    "PRINCE:\nWhere is my father? Tell me, is he dead?\n\nYORK:\n",
]


if __name__ == "__main__":
    root, keys, out = map(Path, sys.argv[1:4])
    writer = Writer(system(root, keys, out, 3109), training_lexicon(), mode=sys.argv[4])
    results = []
    for i, prompt in enumerate(PROMPTS):
        r = writer.write(prompt.encode(), 41, 384, 0.77, trace=True)
        print(
            i,
            r["eligible"],
            [(round(t["planned"], 2), t["text"]) for t in r["top"][:7]],
            flush=True,
        )
        results.append({"opening": prompt, **r})
    write_json(out / (sys.argv[4] + ".json"), {"dev": results})
