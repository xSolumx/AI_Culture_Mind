"""Keep all scenes, including failures. Compare generation strategies, not likelihood."""

import sys
from pathlib import Path

from pure_f4_delta_ssm_v1_3.lean_quality import write_json

from .development import PROMPTS
from .sample import scene
from .score import system
from .search import Writer, training_lexicon
from .word import load_word

EXTRA = [
    ("QUEEN", "Who hath slain the king?", "GUARD"),
    ("JULIET", "Good night, my love. When shall we meet again?", "ROMEO"),
    ("KING", "Will you go with me to the wars?", "PRINCE"),
    ("CLARENCE", "I am a prisoner. Who will set me free?", "KEEPER"),
    ("MESSENGER", "My lord, the king is dead.", "PRINCE"),
    ("CLAUDIO", "Must I die?", "ISABELLA"),
    ("KING", "What is the cause of all this strife?", "YORK"),
    ("ROMEO", "I love thee. Dost thou love me?", "JULIET"),
    ("PRINCE", "What, wilt thou leave me here alone?", "FRIEND"),
    ("KING", "Speak freely. What dost thou fear?", "SERVANT"),
]

if __name__ == "__main__":
    root, keys, out = map(Path, sys.argv[1:4])
    models = system(root, keys, out, 3109)
    vocab = training_lexicon()
    openings = PROMPTS + [f"{a}:\n{line}\n\n{b}:\n" for a, line, b in EXTRA]
    for mode in sys.argv[4:] or ("anchor", "neural", "restricted", "word"):
        weights = load_word(out, 3109, "jepa3") if mode == "word" else None
        writer = Writer(models, vocab, mode=mode, word=weights)
        results = []
        for i, prompt in enumerate(openings):
            rows = list(scene(writer, prompt.encode(), 4, 41, 384, 0.77))
            results.append({"opening": prompt, "rows": rows})
            print(mode, i, " / ".join(r["planned"]["text"] for r in rows), flush=True)
        write_json(
            out / f"scenes_{mode}.json",
            {
                "mode": mode,
                "seed": 3109,
                "sample_seed": 41,
                "batch": 384,
                "temperature": 0.77,
                "scenes": results,
            },
        )
