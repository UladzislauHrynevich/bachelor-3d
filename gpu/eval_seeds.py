"""SK: Súhrn opakovaných behov s rôznym seedom (séria C: expC = seed 0, expS1, expS2).

Číta metrics.json zo všetkých behov (bez GPU, bez LPIPS) a pre každé N vypíše
priemer ± smerodajnú odchýlku cez seedy pre priemerné PSNR, medián PSNR, SSIM
a počet pohľadov pod 15 dB; pre každý testovací pohľad rozsah PSNR cez seedy.

Použitie:
    python gpu/eval_seeds.py <input_root> <out_dir> [vzor=seed:prefix,...]
    predvolené behy: expC_n*_30k (seed 0), expS1_n*_30k (seed 1), expS2_n*_30k (seed 2)
Výstup: seeds_summary.csv, seeds_per_view.csv, seeds_summary.md

EN: Summary of repeated runs with different seeds (series C: expC = seed 0, expS1, expS2).

Reads metrics.json of all runs (no GPU, no LPIPS) and for each N prints the mean ± standard deviation
over the seeds for mean PSNR, median PSNR, SSIM and the number of views below 15 dB;
for each test view the PSNR range over the seeds.

Default runs: expC_n*_30k (seed 0), expS1_n*_30k (seed 1), expS2_n*_30k (seed 2)
Output: seeds_summary.csv, seeds_per_view.csv, seeds_summary.md
"""
import csv
import glob
import json
import os
import re
import statistics
import sys
from pathlib import Path

DEFAULT_RUNS = {0: "expC", 1: "expS1", 2: "expS2"}
LOW_DB = 15.0


def find_runs(input_root, prefixes):
    """SK: {n: {seed: metrics}}; pri duplicitách (rovnaký beh vo viacerých vstupoch) vyhráva prvý nájdený.

    EN: {n: {seed: metrics}}; for duplicates (the same run in several inputs) the first one found wins.
    """
    runs = {}
    for seed, prefix in prefixes.items():
        for path in sorted(glob.glob(f"{input_root}/**/{prefix}_n*_30k/metrics.json", recursive=True)):
            m = re.search(rf"{re.escape(prefix)}_n(\d+)_30k", path)
            n = int(m.group(1))
            runs.setdefault(n, {}).setdefault(seed, json.loads(Path(path).read_text()))
    return runs


def check_consistent(by_seed):
    """SK: Behy s rôznym seedom musia mať rovnaké trénovacie aj testovacie snímky, inak porovnanie nedáva zmysel.

    EN: Runs with different seeds must have the same training and test images, otherwise the comparison makes no sense.
    """
    ref = next(iter(by_seed.values()))
    for seed, m in by_seed.items():
        assert m["train_images"] == ref["train_images"], f"seed {seed}: iné trénovacie snímky"
        assert m["test_images"] == ref["test_images"], f"seed {seed}: iné testovacie snímky"
        assert m.get("seed", seed) == seed, f"beh označený ako seed {seed} má v metrics.json seed {m.get('seed')}"


def mean_sd(xs):
    return (statistics.fmean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)


def summarize(runs):
    rows, per_view = [], []
    for n in sorted(runs, reverse=True):
        by_seed = runs[n]
        check_consistent(by_seed)
        seeds = sorted(by_seed)
        stats = {}
        for key, f in [("psnr_mean", lambda m: m["psnr_test"]), ("psnr_median", lambda m: m["psnr_test_median"]),
                       ("ssim_mean", lambda m: m["ssim_test"]),
                       ("views_below_15db", lambda m: sum(v["psnr"] < LOW_DB for v in m["per_view"]))]:
            vals = [f(by_seed[s]) for s in seeds]
            stats[key] = (*mean_sd(vals), min(vals), max(vals))
        rows.append({"n_train": n, "seeds": " ".join(map(str, seeds)), **{
            f"{k}_{p}": round(v[i], 4) for k, v in stats.items() for i, p in enumerate(["mean", "sd", "min", "max"])}})
        for i, v in enumerate(by_seed[seeds[0]]["per_view"]):
            ps = [by_seed[s]["per_view"][i]["psnr"] for s in seeds]
            assert all(by_seed[s]["per_view"][i]["image"] == v["image"] for s in seeds)
            per_view.append({"n_train": n, "image": v["image"], **{f"psnr_seed{s}": p for s, p in zip(seeds, ps)},
                             "psnr_min": min(ps), "psnr_max": max(ps), "psnr_range": round(max(ps) - min(ps), 3),
                             "below_15db_in": sum(p < LOW_DB for p in ps)})
    return rows, per_view


def write(rows, per_view, out):
    os.makedirs(out, exist_ok=True)
    for name, data in [("seeds_summary.csv", rows), ("seeds_per_view.csv", per_view)]:
        keys = list(dict.fromkeys(k for r in data for k in r))
        with open(f"{out}/{name}", "w", newline="") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(data)
    md = ["| N | seedy | PSNR priemer [dB] | PSNR medián [dB] | SSIM | pohľadov < 15 dB |", "|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda k, d=2: f"{r[k + '_mean']:.{d}f} ± {r[k + '_sd']:.{d}f}"
        md.append(f"| {r['n_train']} | {r['seeds']} | {f('psnr_mean')} | {f('psnr_median')} | {f('ssim_mean', 3)} | "
                  f"{r['views_below_15db_mean']:.1f} (min {r['views_below_15db_min']:.0f}, max {r['views_below_15db_max']:.0f}) |")
    unstable = sorted((v for v in per_view if v["psnr_range"] >= 3), key=lambda v: -v["psnr_range"])
    if unstable:
        md += ["", "Nestabilné pohľady (rozsah PSNR cez seedy ≥ 3 dB):", ""]
        md += [f"- N = {v['n_train']}, {v['image']}: {v['psnr_min']:.1f}–{v['psnr_max']:.1f} dB" for v in unstable]
    Path(f"{out}/seeds_summary.md").write_text("\n".join(md) + "\n")
    return "\n".join(md)


def parse_prefixes(arg):
    return {int(s): p for s, p in (x.split(":") for x in arg.split(","))}


if __name__ == "__main__":
    root, out = sys.argv[1], sys.argv[2]
    prefixes = parse_prefixes(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_RUNS
    runs = find_runs(root, prefixes)
    assert runs, f"nenašli sa behy {prefixes} pod {root}"
    print(write(*summarize(runs), out))
