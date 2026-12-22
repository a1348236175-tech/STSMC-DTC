"""Aggregate the paper's standard-condition summaries without training or raw data."""
import json
from statistics import mean, stdev
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
SEEDS = (42,3407,2024,2025,31415)
DAYS = [f"2023-05-{i:02d}" for i in range(7,11)]


def summarize(scene, rows):
    dates = DAYS if scene=="Wuhan" else ["standard"]
    if sorted((r["seed"],r["condition"]) for r in rows) != sorted((s,d) for s in SEEDS for d in dates):
        raise ValueError("Incomplete or duplicate seed/day panel")
    if any(r["scene"] != scene for r in rows):
        raise ValueError("Scene mismatch")
    values = []
    for seed in SEEDS:
        group = [r for r in rows if r["seed"]==seed]
        if sum(r["n"] for r in group)!={"C8":7751,"J32":8000,"Wuhan":104939}[scene]:
            raise ValueError("Wrong cohort size")
        if scene=="Wuhan":
            values.append({k:mean(r[k] for r in group) for k in ("Sil","CH","DB","stability")})
        else:
            r = group[0]
            v = {k:r[k] for k in ("ARI","NMI","UACC","Purity")}
            for key in (["same"] if scene=="C8" else ["route","period","context","same"]):
                total = r[key+"_pair_count"]
                if total != (2000 if key=="same" else 4000):
                    raise ValueError("Wrong number of pairs")
                count = r[key+"_split_count"]
                if not isinstance(count, int) or not 0 <= count <= total:
                    raise ValueError("Invalid pair count")
                v[key+"_%"] = 100*count/total
            values.append(v)
    for key in values[0]:
        samples = [v[key] for v in values]
        print(f"  {key:12s} {mean(samples):10.5f} +/- {stdev(samples):.5f}")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--computed", choices=["C8","J32"], help="Use five locally computed metrics files")
    p.add_argument("--output", type=Path, default=ROOT/"outputs")
    args = p.parse_args()
    if args.computed:
        local = []
        for seed in SEEDS:
            record = json.loads((args.output/args.computed/str(seed)/"metrics.json").read_bytes())
            if record["seed"]!=seed:
                raise ValueError("Seed mismatch")
            local.append(dict(record,condition="standard"))
        print(args.computed,"local STSMC-DTC")
        summarize(args.computed,local)
    else:
        rows = json.loads((ROOT/"configs/reported.json").read_bytes())
        if len(rows) != 70:
            raise ValueError("Expected 30 simulation and 40 Wuhan records")
        for scene in ("C8","J32","Wuhan"):
            methods = ["STSMC-DTC", "KMeans"]
            if scene != "Wuhan":
                methods.append("TrajCL_extended")
            for method in methods:
                print(scene, "Extended TrajCL" if method == "TrajCL_extended" else method, "archived scores")
                summarize(scene,[r for r in rows if r["scene"]==scene and r["method"]==method])
