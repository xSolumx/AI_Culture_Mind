"""Offline consistency checks, paired summaries and an exploratory resampling diagnostic."""

import hashlib
import json
import random
from pathlib import Path
from statistics import mean

from .plays import DIGESTS

ART = Path(__file__).resolve().parent / "artifacts"
ARMS = ("error", "temperature", "static40", "cautious40")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    hashes = {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in sorted(ART.glob("*.json"))
    }
    check(
        len(hashes) == 5
        and [f"{v}  {k}" for k, v in hashes.items()]
        == (ART / "SHA256SUMS").read_text().splitlines(),
        "artifact checksum",
    )
    fit, controls, evaluation, bench, scenes = (
        read(ART / f"{name}.json")
        for name in ("fit", "controls", "evaluation", "bench", "scenes")
    )
    old = read(ART.parent.parent / "artifacts/test_errors.json")
    for obj in (fit, controls, evaluation, bench, scenes):
        check(obj["environment"]["compute_capability"] == [7, 5], "device")
    for obj in (controls, evaluation, bench, scenes):
        check(obj["fit_sha256"] == hashes["fit.json"], "wrong fitted coefficients")

    def score(name, group):
        return mean(r["scores"]["arms"][name][group]["bpb"] for r in fit["rows"])

    eligible = [
        a
        for a in (
            "train_evidence",
            "confidence",
            "evidence",
            "cautious15",
            "cautious40",
        )
        if all(score(a, g) <= score("error", g) + 0.002 for g in ("all", "body"))
    ]
    check(
        eligible == fit["eligible"]
        and min(eligible, key=lambda a: score(a, "miss"))
        == fit["choice"]
        == evaluation["choice"]
        == "cautious40",
        "validation selection",
    )
    studies = evaluation["studies"]
    check(len(scenes["rows"]) == 54, "outside prompt count")
    for example in scenes["rows"]:
        offsets = {t[0] for t in studies[example["play"]]["cases"]["matched"]}
        check(
            example["end"] in offsets and len(example["results"]) == 6, "scene sampling"
        )
    check(
        studies["tiny"]["test_sha256"] == old["sha256"], "wrong Tiny Shakespeare split"
    )
    for name, s in studies.items():
        if name != "tiny":
            check(
                s["source"]["html_sha256"] == DIGESTS[name]
                and s["source"]["shared12"] == 0,
                "source",
            )
            for pairs in s["cases"].values():
                ends = set()
                for a, n, b, m in pairs:
                    check(
                        12 <= n <= 64
                        and 12 <= m <= 64
                        and b - a >= 640
                        and a not in ends
                        and b not in ends,
                        "pair geometry",
                    )
                    ends.update((a, b))
        for row, prior in zip(s["rows"], old["rows"], strict=True):
            check(row["seed"] == prior["seed"], "seeds")
            for size in ("256", "4096") if name == "tiny" else ("4096",):
                report = row[size]
                counts = report["counts"]
                check(
                    counts["hit"] + counts["miss"]
                    == counts["body"]
                    == counts["all"] - counts["headers"],
                    "partition",
                )
                arms = report["arms"]
                for arm in arms.values():
                    for g, stat in arm.items():
                        check(
                            stat["gains"] - stat["losses"]
                            == stat["correct"] - arms["error"][g]["correct"],
                            "net top changes",
                        )
                if name == "tiny":
                    check(
                        report["target_sha256"] == prior[size]["target_hash"],
                        "original targets",
                    )
                    for arm in ("bare", "exact", "learned", "error"):
                        check(
                            abs(
                                arms[arm]["all"]["bpb"]
                                - prior[size]["losses"][arm]["full"]["mean"]
                            )
                            < 1e-6,
                            "original loss",
                        )
            for kind, arms in row["dialogue"].items():
                for v in arms.values():
                    check(
                        v["n"] == len(v["deltas"]) == len(s["cases"][kind])
                        and sum(x > 0 for x in v["deltas"]) == v["wins"]
                        and abs(mean(v["deltas"]) - v["margin"]) < 1e-9,
                        "paired metric",
                    )
                if name == "tiny":
                    for v, case in zip(
                        arms["error"]["deltas"], prior["replies"]["cases"], strict=True
                    ):
                        real, fake = case["bpb"]["error"]
                        check(abs(v - (fake - real)) < 2e-6, "paired reply replay")
    check(
        len(bench["generation"]) == 24 and len(bench["timing"]) == 18, "decode traces"
    )
    check(
        all(r["changes"] == 0 and r["max_diff"] < 0.00011 for r in bench["timing"]),
        "numeric drift",
    )
    return studies


def sensitivity(studies, reps=10000):
    """Keep all three seed measurements of a swap together. Equal play weights."""
    rng = random.Random(913)
    by_play = []
    for name in DIGESTS:
        v = [r["dialogue"]["matched"] for r in studies[name]["rows"]]
        pairs = []
        for i in range(v[0]["error"]["n"]):
            a = [r["error"]["deltas"][i] for r in v]
            b = [r["cautious40"]["deltas"][i] for r in v]
            pairs.append(
                (mean(x > 0 for x in b) - mean(x > 0 for x in a), mean(b) - mean(a))
            )
        by_play.append(pairs)
    samples = []
    for _ in range(reps):
        win = margin = 0
        for pairs in by_play:
            group = rng.choices(pairs, k=len(pairs))
            win += sum(x for x, _ in group) / len(group)
            margin += sum(y for _, y in group) / len(group)
        samples.append((win / len(by_play), margin / len(by_play)))
    for k, label in enumerate(("win change", "margin change")):
        z = sorted(t[k] for t in samples)
        print(label, round(z[reps // 40], 6), round(z[-reps // 40 - 1], 6))


if __name__ == "__main__":
    groups = verify()
    for label, names in (("tiny", ("tiny",)), ("external", tuple(DIGESTS))):
        rows = [r for n in names for r in groups[n]["rows"]]
        for key in ARMS:
            print(
                label,
                key,
                *[
                    round(mean(r["4096"]["arms"][key][g]["bpb"] for r in rows), 6)
                    for g in ("all", "body", "miss")
                ],
            )
    sensitivity(groups)
