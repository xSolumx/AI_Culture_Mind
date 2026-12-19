"""Verify stored scores, optional exported weights and whole-turn generation provenance."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean, median

ART = Path(__file__).parent / "artifacts"
SEEDS = (3109, 3119, 3137)
ARMS = ("byte1", "byte3", "jepa1", "jepa3")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(name):
    return json.loads((ART / (name + ".json")).read_text(encoding="utf8"))


def verify(export=None):
    actual = [
        hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        + "  "
        + p.name
        for p in sorted(ART.glob("*.json"))
    ]
    check(actual == (ART / "SHA256SUMS").read_text().splitlines(), "json checksums")
    parents = json.loads((ART.parents[2] / "artifacts/quality.json").read_text())[
        "rows"
    ]
    for seed in SEEDS:
        report = read(f"train_{seed}")
        check(
            report["environment"]["compute_capability"] == [7, 5]
            and report["seed"] == seed,
            "seed or device",
        )
        check(
            report["parent"]
            == parents[f"extended_{seed}"]["training"]["checkpoint_sha256"],
            "parent",
        )
        check(
            report["train_turns"] == 6179
            and report["valid_turns"] == 421
            and report["steps"] == 600,
            "schedule",
        )
        if export:
            check(
                json.loads((export / f"train_{seed}.json").read_text()) == report,
                "local report",
            )
        for name in ARMS:
            arm = report["arms"][name]
            check(
                arm["params"] == 79664
                and [c["step"] for c in arm["curve"]] == list(range(100, 601, 100)),
                "fit",
            )
            if export:
                check(
                    hashlib.sha256(
                        (export / f"{name}_{seed}.pt").read_bytes()
                    ).hexdigest()
                    == arm["sha256"],
                    "local weights",
                )
    word = read("word")
    check(
        word["planner"] == read("train_3109")["arms"]["jepa3"]["sha256"]
        and len(word["curve"]) == 20
        and word["epoch"] == min(word["curve"], key=lambda row: row["plan"])["epoch"],
        "word checkpoint selection",
    )
    if export:
        check(
            json.loads((export / "word.json").read_text()) == word
            and hashlib.sha256((export / "word_3109.pt").read_bytes()).hexdigest()
            == word["sha256"],
            "local word model",
        )
    s = read("score")["studies"]
    gaps = read("echo")
    for name, study in s.items():
        if name != "tiny":
            check(
                study["meta"]["overlap"] == 0
                and len(gaps[name]) == len(study["cases"]["roles"]),
                "external plays",
            )
        check([r["seed"] for r in study["rows"]] == list(SEEDS), "unmatched seeds")
        for group, cases in study["cases"].items():
            if name != "tiny":
                check(
                    len({p for case in cases for p in case[::2]}) == 2 * len(cases),
                    "duplicate exchange",
                )
                check(
                    all(
                        b - a >= 640 and 12 <= min(n, m) <= max(n, m) <= 64
                        for a, n, b, m in cases
                    ),
                    "pair",
                )
            for row in study["rows"]:
                for metrics in row[group].values():
                    for item in metrics.values():
                        d = item["delta"]
                        check(
                            len(d) == len(cases) == item["n"]
                            and abs(mean(d) - item["margin"]) < 1e-7
                            and sum(x > 0 for x in d) == item["wins"],
                            "scores",
                        )
    check(
        sum(len(m["cases"].get("strict", [])) for m in s.values()) == 82
        and sum(map(len, gaps.values())) == 960
        and len(s["tiny"]["cases"]["original"]) == 465,
        "pair counts",
    )
    for mode in ("first", "hybrid", "anchor"):
        check(len(read(mode)["dev"]) == 6, "development")
    openings = [r["opening"] for r in read("scenes_neural")["scenes"]]
    for mode in ("neural", "anchor", "edit", "restricted", "word", "fresh"):
        data = read("fresh" if mode == "fresh" else "scenes_" + mode)
        count = 8 if mode == "fresh" else 16
        check(
            len(data["scenes"]) == count
            and all(len(c["rows"]) == 4 for c in data["scenes"]),
            "scenes",
        )
        if mode == "fresh":
            check(
                all(
                    r["opening"] not in openings and r["train_match"] < r["words"]
                    for r in data["scenes"]
                ),
                "new openings",
            )
        else:
            check([r["opening"] for r in data["scenes"]] == openings, "prompts")
        rows = [r for case in data["scenes"] for r in case["rows"]]
        check(
            data["batch"] == 384
            and data["seed"] == 3109
            and data["sample_seed"] == 41
            and data["temperature"] == 0.77,
            "settings",
        )
        for row in rows:
            for key in ("plain", "planned"):
                pick = row[key]
                check(
                    0 < pick["train_match"] < pick["words"]
                    and 5 <= pick["words"] <= 14,
                    "overlap",
                )
                if pick["proposal"] == -3 and data["mode"] == "restricted":
                    src = pick["prototype"]["source"].lower().split()
                    check(
                        sum(
                            a != b
                            for a, b in zip(
                                src, pick["text"].lower().split(), strict=True
                            )
                        )
                        == 1,
                        "single edit",
                    )
            check(
                row["planned"]["planned"] >= row["plain"]["planned"]
                and row["plain"]["plain"] >= row["planned"]["plain"],
                "ranking",
            )
        print(
            mode,
            "median s",
            round(median(r["seconds"] for r in rows), 3),
            "different",
            sum(r["planned"]["text"] != r["plain"]["text"] for r in rows),
            "non-neural",
            sum(r["planned"]["proposal"] < 0 for r in rows),
        )
    return s


def sensitivity(s, k, baseline):
    rng = random.Random(913)
    groups = []
    for name, m in s.items():
        if name == "tiny":
            continue
        arms = [r["strict"]["language"] for r in m["rows"]]
        diffs = []
        for i in range(len(m["cases"]["strict"])):
            a, b = ([row[j]["delta"][i] for row in arms] for j in (k, baseline))
            diffs.append(
                (mean(x > 0 for x in a) - mean(x > 0 for x in b), mean(a) - mean(b))
            )
        groups.append(diffs)
    samples = []
    for _ in range(10000):
        draw = [rng.choices(g, k=len(g)) for g in groups]
        samples.append(
            [
                sum(sum(t[i] for t in d) / len(d) for d in draw) / len(draw)
                for i in (0, 1)
            ]
        )
    for series in zip(*samples, strict=True):
        v = sorted(series)
        print(k, baseline, round(v[249], 6), round(v[9749], 6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    s = verify(p.parse_args().export)
    rows = [
        row["strict"] for name, m in s.items() if name != "tiny" for row in m["rows"]
    ]
    for field in ("language", "latent"):
        for arm in rows[0][field]:
            cells = [r[field][arm] for r in rows]
            print(
                field,
                arm,
                round(
                    mean(c["real" if field == "language" else "cos"] for c in cells), 6
                ),
                round(mean(c["wins"] / c["n"] for c in cells), 5),
                round(mean(c["margin"] for c in cells), 6),
                sum(c["wins"] for c in cells),
            )
    sensitivity(s, "jepa3", "jepa1")
    sensitivity(s, "jepa3", "byte3")
    sensitivity(s, "trust_jepa3", "trust")
