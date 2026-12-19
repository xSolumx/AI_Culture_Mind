"""Verify sealed evidence and reproduce the two speech tables with NumPy alone."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent / "artifacts"
SEEDS = (3109, 3119, 3137)
ARMS = (
    "local",
    "one",
    "three",
    "no_words",
    "names_local",
    "names_one",
    "names_three",
    "anchor",
    "route_one",
    "route_three",
)
SYNTH = ("bind", "policy", "holdout", "cyclic", "dense", "wrong")


def checksum(p):
    data = p.read_bytes()
    if p.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def verify(root, export):
    expected = {f"{arm}_{seed}" for arm in ARMS + SYNTH for seed in SEEDS}
    expected |= {f"more_{arm}_{seed}" for arm in ARMS for seed in SEEDS}
    expected |= {f"reads_names_three_{seed}" for seed in SEEDS}
    expected |= {"stress", "shared", "coverage", "vocab", "discovery"}
    records = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name not in {s + ".json" for s in expected} or name in records:
            raise ValueError(name)
        path = root / name
        if checksum(path) != digest or (export and checksum(export / name) != digest):
            raise ValueError("changed report " + name)
        records[name] = json.loads(path.read_text())
    data = {k[:-5]: v for k, v in records.items()}
    if set(data) != expected:
        raise ValueError("missing reports")
    for arm in ARMS + SYNTH:
        for seed in SEEDS:
            key = f"{arm}_{seed}"
            record = data[key]
            if record["seed"] != seed or record["environment"][
                "compute_capability"
            ] != [7, 5]:
                raise ValueError(key)
            if record["train_sha256"] != data["local_3109"]["train_sha256"]:
                raise ValueError("inconsistent train bytes")
            if arm in ARMS and data["more_" + key]["sha256"] != record["sha256"]:
                raise ValueError("replication weights")
            if arm == "names_three":
                reads = data["reads_" + key]
                if reads["sha256"] != record["sha256"]:
                    raise ValueError("intervention weights")
                for prefix in ("", "more_"):
                    for play, p in data[prefix + key]["scores"].items():
                        extra = reads["scores"][play]
                        if (
                            any(extra[k] != p[k] for k in ("sizes", "hard", "two_back"))
                            or extra["metrics"]["intact"] != p["metrics"]["intact"]
                        ):
                            raise ValueError("replay mismatch")
                        p["metrics"].update(extra["metrics"])
            if export and checksum(export / (key + ".pt")) != record["sha256"]:
                raise ValueError("changed model " + key)
    return data


def speech(data, prefix, detail=False):
    ref = data[prefix + "local_3109"]["scores"]
    sizes = np.array(
        [
            [n, h]
            for p in ref.values()
            for n, h in zip(p["sizes"], p["hard"], strict=True)
        ]
    )
    den = sizes[:, [0, 1, 0]]
    n, h = sizes.sum(0)
    print(
        prefix or "initial",
        len(ref),
        "plays",
        len(sizes),
        "scenes",
        n,
        "turns",
        h,
        "hard",
        sum(p["two_back"] for p in ref.values()),
        "two-back correct",
    )
    output = {}
    for arm in ARMS:
        group = [data[f"{prefix}{arm}_{s}"]["scores"] for s in SEEDS]
        for label in next(iter(group[0].values()))["metrics"]:
            rows = []
            for play, r in ref.items():
                p = [record[play] for record in group]
                if any(
                    any(q[k] != r[k] for k in ("sizes", "hard", "two_back")) for q in p
                ):
                    raise ValueError("mismatched scenes")
                x = np.array([q["metrics"][label] for q in p])
                if x.shape != (3, len(r["sizes"]), 3) or not np.isfinite(x).all():
                    raise ValueError("invalid metrics")
                rows.append(x)
                if detail and label == "intact":
                    print(
                        arm,
                        play,
                        np.round(
                            x.mean(0).sum(0)
                            / [sum(r["sizes"]), sum(r["hard"]), sum(r["sizes"])],
                            5,
                        ),
                    )
            z = np.concatenate(rows, axis=1)
            key = arm if label == "intact" else arm + "/" + label
            output[key] = z
            print(key, *np.round(z.mean(0).sum(0) / den.sum(0), 6))
    # Paired scene bootstrap conditional on these plays, averaging all fits in each scene.
    rng = np.random.default_rng(2761)
    w = rng.multinomial(len(sizes), np.full(len(sizes), 1 / len(sizes)), size=5000)
    for a, b in (
        ("three", "one"),
        ("three", "local"),
        ("three", "three/reset_person"),
        ("three", "three/rotate_edges"),
        ("names_three", "no_words"),
        ("names_three", "names_local"),
        ("names_three", "names_one"),
        ("anchor", "names_one"),
        ("anchor", "names_three"),
        ("anchor", "anchor/reset_content"),
        ("names_three", "names_three/reset_content"),
        ("names_three", "names_three/reset_person"),
        ("route_three", "route_three/no_route"),
        ("route_three", "route_one"),
    ):
        diff = output[a] - output[b]
        draws = (w @ diff.mean(0)) / (w @ den)
        ci = np.percentile(draws, [2.5, 97.5], axis=0)
        print(
            a,
            b,
            "intervals",
            np.round(ci.T.flatten(), 5),
            "seed bits",
            np.round(diff.sum(1)[:, 2] / n, 5),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path)
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    data = verify(ROOT, args.export)
    print(len(data), "reports", len(ARMS + SYNTH) * 3, "fits")
    for seed in SEEDS:
        bind = data[f"bind_{seed}"]
        print("both", seed, sum(k["both"] for k in bind["pairs"].values()))
        print("24 steps", data[f"policy_{seed}"]["graphs"]["24"])
        for arm in SYNTH[1:]:
            result = data["stress" if arm in ("policy", "holdout") else "shared"][
                "cases"
            ][f"{arm}_{seed}"]
            print(
                arm,
                seed,
                "observed / excluded / 24 distinct steps",
                *(
                    result.get(s, {}).get("endpoint", "-")
                    for s in ("observed", "excluded", "acyclic")
                ),
            )
    for prefix in ("", "more_"):
        speech(data, prefix, args.detail)
    for key, record in data["discovery"]["cases"].items():
        print(
            key, "completed", {k: v["joint_trace"] for k, v in record["cases"].items()}
        )


if __name__ == "__main__":
    main()
