"""Offline replay and paired, within-play resampling of the architecture audit."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ART = Path(__file__).parent / "artifacts"
SEEDS = [3109, 3119, 3137]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(folder, name):
    path = folder / f"{name}.json"
    if path.exists():
        return json.loads(path.read_bytes())
    return json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))


def credit(margin):
    return (1 + np.sign(margin)) * 0.5


def validate(export=None):
    expected = (ART / "SHA256SUMS").read_text().splitlines()
    hashes = []
    for p in sorted(ART.glob("*.json*")):
        b = p.read_bytes()
        if p.suffix != ".gz":
            b = b.replace(b"\r\n", b"\n")
        hashes.append(hashlib.sha256(b).hexdigest() + "  " + p.name)
    check(hashes == expected and len(expected) == 9, "integrity")
    for seed in SEEDS:
        fit = read(ART, f"fit_{seed}")
        parent = read(ART.parents[1] / "plan" / "artifacts", f"train_{seed}")
        check(
            all(
                fit[k] == parent[k]
                for k in (
                    "parent",
                    "train_sha256",
                    "validation_sha256",
                    "schedule_sha256",
                    "seed",
                    "steps",
                    "train_turns",
                )
            ),
            "training",
        )
        check(fit["environment"]["compute_capability"] == [7, 5], "training device")
        check(
            fit["arms"]["adaptive"]["params"] == fit["arms"]["fixed"]["params"] == 56435
            and fit["arms"]["constant"]["params"] == 79664,
            "capacity",
        )
        for row in fit["arms"].values():
            check(
                [v["step"] for v in row["curve"]] == list(range(100, 601, 100)), "curve"
            )
        if export:
            check(read(export, f"fit_{seed}") == fit, "local record")
            for name, info in {**fit["arms"], "mean": fit["mean"]}.items():
                check(
                    hashlib.sha256(
                        (export / f"{name}_{seed}.pt").read_bytes()
                    ).hexdigest()
                    == info["sha256"],
                    "export weights",
                )
    data = read(ART, "audit")
    check(data["environment"]["compute_capability"] == [7, 5], "evaluation device")
    studies = data["studies"]
    for seed in SEEDS:
        state = read(ART, f"state_{seed}")
        check(
            state["seed"] == seed
            and state["schedule_sha256"] == read(ART, f"fit_{seed}")["schedule_sha256"]
            and state["drift"] < 1e-4
            and state["environment"]["compute_capability"] == [7, 5],
            "state control",
        )
        if export:
            check(read(export, f"state_{seed}") == state, "state record")
            for k, info in state["arms"].items():
                check(
                    hashlib.sha256(
                        (export / f"state_{k}_{seed}.pt").read_bytes()
                    ).hexdigest()
                    == info["sha256"],
                    "state weights",
                )
        for k, m in studies.items():
            row = next(r for r in m["rows"] if r["seed"] == seed)
            for group, results in state["scores"][k].items():
                check(
                    set(results) == {"bias", "conditioned", "wrong", "mean"},
                    "state controls",
                )
                row[group]["language"].update(
                    {"state_" + key: value for key, value in results.items()}
                )
    cuts = read(ART, "regions")
    lex = read(ART, "lexical")
    check(set(cuts) == set(lex) == set(studies) and len(studies) == 5, "plays")
    for k, m in studies.items():
        check([r["seed"] for r in m["rows"]] == SEEDS, "missing seed")
        check(
            m["gap"] == lex[k]["roles"]["history"]
            and not any(lex[k]["strict"]["history"]),
            "overlap",
        )
        for group, cases in m["cases"].items():
            check(
                len({i for c in cases for i in c[::2]}) == 2 * len(cases),
                "duplicate reply",
            )
            for a, n, b, l in cases:
                check(
                    b - a >= 640 and a + m["lengths"][str(a)] <= b - 512,
                    "overlapping reply",
                )
                check(
                    n == min(64, m["lengths"][str(a)])
                    and l == min(64, m["lengths"][str(b)]),
                    "length",
                )
            for row, cut in zip(m["rows"], cuts[k][group], strict=True):
                check(row["seed"] == cut["seed"], "seeds")
                p = row[group]
                for scores in (p["language"], p["latent"], cut["results"]):
                    v = np.asarray(list(scores.values()))
                    check(
                        v.shape[1:] == (len(cases), 2) and np.isfinite(v).all(),
                        "observations",
                    )
                np.testing.assert_allclose(
                    cut["results"]["all"], p["language"]["adaptive"], atol=1e-5, rtol=0
                )
                check(
                    sum(p["positions"]["counts"]) == sum(n + l for _, n, _, l in cases)
                    and p["positions"]["counts"] == cut["positions"]["counts"],
                    "partition",
                )
                np.testing.assert_allclose(
                    cut["positions"]["all"][0],
                    p["positions"]["adaptive"],
                    atol=0.01,
                    rtol=0,
                )
    check(
        sum(len(m["cases"]["roles"]) for m in studies.values()) == 1144
        and sum(len(m["cases"]["strict"]) for m in studies.values()) == 97,
        "pairs",
    )
    return studies, cuts, lex


def table(studies, cuts, lex, group):
    plays = {}
    for k, m in studies.items():
        columns = {}
        for field in ("language", "latent", "results"):
            part = (
                [r[group][field] for r in m["rows"]]
                if field != "results"
                else [r[field] for r in cuts[k][group]]
            )
            for name in part[0]:
                scores = np.array([r[name] for r in part])
                columns[name] = np.stack(
                    [
                        scores[:, :, 0].mean(0),
                        credit(scores[:, :, 1]).mean(0),
                        scores[:, :, 1].mean(0),
                    ],
                    axis=1,
                )
        for name, gaps in lex[k][group].items():
            columns["words_" + name] = np.stack(
                [np.full(len(gaps), np.nan), credit(gaps), gaps], axis=1
            )
        plays[k] = columns
    return plays


def bootstrap(plays, comparisons, draws=10000):
    """Return change and central 95% interval. Pair is the resampling unit."""
    rng = np.random.default_rng(4519)
    groups = [
        np.stack([m[a] - m[b] for a, b in comparisons], 1) for m in plays.values()
    ]
    delta = np.concatenate(groups)
    samples = np.zeros((draws, len(comparisons), 3))
    for group in groups:
        for start in range(0, draws, 100):
            dst = samples[start : start + 100]
            idx = rng.integers(len(group), size=(len(dst), len(group)))
            dst += group[idx].sum(1)
    return delta.mean(0), *np.quantile(samples / len(delta), [0.025, 0.975], axis=0)


def report(data):
    studies, cuts, _ = data
    gap = np.concatenate([m["gap"] for m in studies.values()])
    for group in ("roles", "strict"):
        plays = table(*data, group)
        print(
            group,
            "loss or negative cosine, preference, margin, preference on misleading overlaps if applicable",
        )
        for name in next(iter(plays.values())):
            values = np.concatenate([p[name] for p in plays.values()])
            if name.startswith("words_"):
                print(name, "preference only", round(values[:, 1].mean(), 6))
                continue
            print(
                name,
                *values.mean(0).round(6),
                round(values[gap < 0, 1].mean(), 6) if group == "roles" else "",
            )
        comparisons = [
            ("jepa3", "constant"),
            ("jepa3", "mean"),
            ("jepa3_whole", "last_whole"),
            ("state_conditioned", "state_bias"),
            ("state_conditioned", "state_wrong"),
            ("adaptive", "fixed"),
            ("adaptive", "trust"),
            ("adaptive", "words_history"),
            ("adaptive", "words_last"),
            ("latest_only", "all"),
        ]
        mid, lo, hi = bootstrap(plays, comparisons)
        for i, pair in enumerate(comparisons):
            if pair[1].startswith("words_"):
                print(
                    *pair,
                    "preference only [low, estimate, high]",
                    np.array([lo[i, 1], mid[i, 1], hi[i, 1]]).round(6).tolist(),
                )
                continue
            print(
                *pair,
                "loss, preference, margin [low, estimate, high]",
                np.stack([lo[i], mid[i], hi[i]], 1).round(6).tolist(),
            )
        for k, p in plays.items():
            print(
                k,
                *(
                    f"{name} {p[name][:, 0].mean():.5f} {p[name][:, 1].mean():.4f}"
                    for name in ("fixed", "adaptive", "trust")
                ),
            )
        tied = {}
        for k, p in plays.items():
            mask = (p["words_history"][:, 2] == 0) & (p["words_last"][:, 2] == 0)
            tied[k] = {name: v[mask] for name, v in p.items()}
        print("Both word counts tied", sum(len(p["all"]) for p in tied.values()))
        for name in ("adaptive", "fixed", "trust", "bare", "jepa3", "jepa3_opening"):
            mid_t, lo_t, hi_t = bootstrap(tied, [(name, "words_last")])
            print(
                name,
                "preference [low, estimate, high]",
                (0.5 + np.array([lo_t[0, 1], mid_t[0, 1], hi_t[0, 1]]))
                .round(6)
                .tolist(),
            )
        if group == "roles":
            by_play = {
                k: {name: v[np.array(studies[k]["gap"]) < 0] for name, v in p.items()}
                for k, p in plays.items()
            }
            for pair in (
                ("latest_only", "all"),
                ("adaptive", "bare"),
                ("exact", "bare"),
            ):
                mid_m, lo_m, hi_m = bootstrap(by_play, [pair])
                print(
                    "misleading",
                    *pair,
                    "preference [low, estimate, high]",
                    np.array([lo_m[0, 1], mid_m[0, 1], hi_m[0, 1]]).round(6).tolist(),
                )
            pos = [r[group]["positions"] for m in studies.values() for r in m["rows"]]
            bits = {k: np.sum([r[k] for r in pos], axis=0) for k in pos[0]}
            for k, x in bits.items():
                print(k, x / 3 if k == "counts" else x / bits["counts"])
            diff = bits["fixed"] - bits["adaptive"]
            print("share of bits saved", diff / diff.sum())
            for name in ("all", "latest_only", "none"):
                print(
                    name,
                    np.sum(
                        [
                            r["positions"][name][0]
                            for m in cuts.values()
                            for r in m[group]
                        ],
                        0,
                    )
                    / bits["counts"],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    report(validate(p.parse_args().export))
