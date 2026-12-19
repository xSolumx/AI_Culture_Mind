"""Extra matched controls defined after selection but before test."""

from pure_f4_delta_ssm_v1_3.data import tiny_shakespeare_bytes
from pure_f4_delta_ssm_v1_3.lean_quality import environment, write_json

from ...train import SEEDS
from ..sample import load_models
from .gate import fit
from .study import collect, fingerprint, load, paths, summarize

EXTRA = {
    "static40": ("static", 0.4),
    "confidence40": ("confidence", 0.4),
    "static100": ("static", 1.0),
    "cautious100": ("evidence", 1.0),
}


def train(root, folder, out):
    env = environment()
    data, sha = tiny_shakespeare_bytes("validation", offline=True)
    rows = []
    for seed in SEEDS:
        selected, _ = load(out, folder, seed)
        if selected != "cautious40":
            raise ValueError("unexpected selection")
        models = load_models(root, folder, seed)
        bank = collect(models, data, count=8)
        weights = {
            name: fit(
                bank.b,
                bank.p,
                bank.e,
                bank.f,
                bank.y,
                bank.miss & ~bank.header,
                kind,
                extra,
            )
            for name, (kind, extra) in EXTRA.items()
        }
        scores = summarize(collect(models, data, start=9), weights)
        print(
            seed,
            {
                k: [round(v[s]["bpb"], 5) for s in ("all", "body", "miss")]
                for k, v in scores["arms"].items()
                if k in EXTRA
            },
            flush=True,
        )
        rows.append(
            {
                "seed": seed,
                "scores": scores,
                "weights": {k: v.tolist() for k, v in weights.items()},
            }
        )
    write_json(
        out / "controls.json",
        {
            "environment": env,
            "fit_sha256": fingerprint(out),
            "validation_sha256": sha,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    a = paths().parse_args()
    train(a.root, a.folder, a.out)
