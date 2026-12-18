"""Check recorded evidence without model execution, optionally verify a weight export."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def verify(art, export=None):
    def read(name):
        return json.loads((art / (name + ".json")).read_text(encoding="utf-8"))

    def check(ok, name):
        if not ok:
            raise ValueError(name)

    sha = (art / "SHA256SUMS").read_text().splitlines()
    files = sorted(art.glob("*.json"))
    check(
        len(files) == 6
        and sha
        == [
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            + "  "
            + p.name
            for p in files
        ],
        "manifest mismatch",
    )
    quality, ctx, detail, time, samples = [
        read(k) for k in ("quality", "context", "breakdown", "speed", "samples")
    ]
    rows = quality["rows"]
    repeat = read("speed_repeat")
    check(repeat["rows"].keys() == time["rows"].keys(), "missing repeat")
    seeds = [3109, 3119, 3137]
    check(len(rows) == 12 and len(time["rows"]) == 24, "missing evidence")
    check(
        quality["test_sha256"] == ctx["test_sha256"] == detail["test_sha256"],
        "test stream",
    )
    for seed in seeds:
        per_seed = [
            rows[f"{arm}_{seed}"]["training"]
            for arm in ("duet", "siso", "light", "extended")
        ]
        check(len({r["teacher_sha256"] for r in per_seed}) == 1, "different teachers")
        check(
            len({r["training_target_sha256"] for r in per_seed[:3]}) == 1,
            "training drift",
        )
        check([r["tokens"] for r in per_seed] == [6144000] * 3 + [12288000], "budget")
    for n, count in (("128", 55680), ("256", 55552), ("4096", 53248)):
        check(
            {r["test"][n]["targets"] for r in rows.values()} == {count}, "target counts"
        )
        check(
            len({r["test"][n]["target_sha256"] for r in rows.values()}) == 1,
            "test target digest",
        )
    for arm in ("duet", "siso", "light", "extended"):
        for seed in seeds:
            key = f"{arm}_{seed}"
            r = rows[key]
            train = r["training"]
            check(
                ctx["target_sha256"] == r["test"]["4096"]["target_sha256"],
                "context target digest",
            )
            check(
                r["policy"]["base_sha256"] == train["checkpoint_sha256"], "wrong policy"
            )
            for suffix, metric in (("", "base_bpb"), ("_copy", "integrated_bpb")):
                for record in (time, repeat):
                    t = record["rows"][key + suffix]
                    check(
                        t["checkpoint_sha256"] == train["checkpoint_sha256"],
                        "timed model drift",
                    )
                    for mode in ("decode", "greedy", "prefill"):
                        values = t[f"{mode}_samples_ms"]
                        check(
                            len(values) == 9
                            and median(values) == t[f"median_{mode}_ms"],
                            "timing repeats",
                        )
                for n in ("128", "256", "4096"):
                    avg = mean(rows[f"{arm}_{s}"]["test"][n][metric] for s in seeds)
                    check(
                        math.isclose(
                            avg, quality["means"][arm][n][metric], abs_tol=1e-8
                        ),
                        "bpb mean",
                    )
                parts = detail["rows"][arm + suffix]
                score = sum(v["targets"] * v["bpb"] for v in parts.values()) / 55552
                check(
                    abs(score - quality["means"][arm]["256"][metric]) < 1e-5,
                    "breakdown",
                )
                check(
                    abs(mean(detail["seed_mean_window_bpb"][arm + suffix]) - score)
                    < 1e-6,
                    "windows",
                )
                ckey = "both" if suffix else "base"
                check(
                    abs(
                        mean(ctx["rows"][key]["4096"][ckey]) - r["test"]["4096"][metric]
                    )
                    < 1e-5,
                    "4K score",
                )
            if export and arm in ("light", "extended"):
                for name, digest in (
                    ("hybrid", train["checkpoint_sha256"]),
                    ("policy", r["policy"]["policy_sha256"]),
                ):
                    p = export / arm / f"{name}_{seed}.pt"
                    check(hashlib.sha256(p.read_bytes()).hexdigest() == digest, str(p))
                    check(p.with_suffix(".json").is_file(), "export metadata")
    check(len(samples["rows"]) == 54, "missing samples")
    for row in samples["rows"]:
        check(
            row["checkpoint_sha256"]
            == rows[f"{row['arm']}_{row['seed']}"]["training"]["checkpoint_sha256"],
            "sample model drift",
        )
        check(
            len(row["continuation"].encode()) == 512
            and row["overlap"] in row["continuation"]
            and len(row["overlap"].encode()) == row["longest_bytes"],
            "sample length",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    verify(Path(__file__).parent / "artifacts", a.export)
    print(
        "Verified score, context, sample and latency records"
        + (" and weight export" if a.export else "")
    )
