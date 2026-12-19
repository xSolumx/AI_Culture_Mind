"""Verify recorded evaluation and, optionally, the local readout export."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(export=None):
    expected = (ART / "SHA256SUMS").read_text().splitlines()
    hashes = []
    for path in sorted(ART.glob("*.json")):
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        hashes.append(f"{digest}  {path.name}")
    check(len(hashes) == 8 and hashes == expected, "artifact list or SHA-256 mismatch")
    if export:
        check(
            load(export / "turns.json") == load(ART / "turns.json"),
            "turn model mismatch",
        )
    original = load(HERE.parent / "artifacts" / "quality.json")["rows"]
    test = load(ART / "test_errors.json")
    audit = load(ART / "audit.json")
    check(
        test["split"] == "test" and test["sha256"] == audit["test_sha256"],
        "split mismatch",
    )
    both = set(audit["both_speakers"])
    check(len(both) == 180, "matched speaker cases")
    seeds = [3109, 3119, 3137]
    check([r["seed"] for r in test["rows"]] == seeds, "unexpected seeds")
    counts = {"exact": 0, "error": 0}
    for row in test["rows"]:
        seed = row["seed"]
        fits = row["training"]
        check([f["kind"] for f in fits] == ["learned", "fixed", "error"], "fits")
        check(fits[2]["parent_sha256"] == fits[0]["checkpoint_sha256"], "parent")
        for fit in fits:
            check(fit["seed"] == seed and fit["steps"] == 900, "training run")
            check(
                fit["schedule_sha256"] == fits[0]["schedule_sha256"]
                and fit["train_sha256"] == fits[0]["train_sha256"],
                "schedule",
            )
            check(fit["environment"]["compute_capability"] == [7, 5], "device")
            if export:
                name = f"{fit['kind']}_{seed}"
                check(load(export / (name + ".json")) == fit, name + " metadata")
                check(
                    hashlib.sha256((export / (name + ".pt")).read_bytes()).hexdigest()
                    == fit["checkpoint_sha256"],
                    name,
                )
        for size in ("256", "4096"):
            baseline = original[f"extended_{seed}"]["test"][size]
            check(row[size]["target_hash"] == baseline["target_sha256"], "target bytes")
            for arm, ref in [("bare", "base_bpb"), ("exact", "integrated_bpb")]:
                loss = row[size]["losses"][arm]["full"]
                check(
                    loss["n"] == baseline["targets"]
                    and abs(loss["mean"] - baseline[ref]) < 1e-6,
                    "original score",
                )
        cases = row["replies"]["cases"]
        offsets = {c["offset"] for c in cases}
        check(len(cases) == len(offsets) == 465 and both <= offsets, "reply offsets")
        check(
            all(
                12 <= c["bytes"] <= 64 and abs(c["offset"] - c["distractor"]) >= 640
                for c in cases
            ),
            "reply separation",
        )
        for arm, m in row["replies"]["metrics"].items():
            pairs = [c["bpb"][arm] for c in cases]
            check(
                m["n"] == len(pairs) and m["preferred"] == sum(x < y for x, y in pairs),
                "preference",
            )
            check(
                math.isclose(
                    m["bpb"], statistics.mean(x for x, y in pairs), abs_tol=1e-6
                ),
                "reply loss",
            )
            check(
                math.isclose(
                    m["margin"], statistics.mean(y - x for x, y in pairs), abs_tol=1e-6
                ),
                "margin",
            )
            if arm in counts:
                counts[arm] += sum(
                    x < y
                    for c, (x, y) in zip(cases, pairs, strict=True)
                    if c["offset"] in both
                )
    check(counts == {"exact": 336, "error": 372}, "matched speaker preferences")
    print(
        "Verified eight reports, three training schedules, original controls and paired reply metrics."
    )
    if export:
        print("Verified nine checkpoints and the turn model.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    verify(parser.parse_args().export)
