"""Which fires are easy, which are difficult, and who does better in each kind: python analyse.py --help.

Joins the characteristics and clusters of 2026-11-24 (made from vegetation, weather, terrain and foci, before the controllers
compared here existed) with recorded flights. Nothing is flown. Writes one row per scenario and prints the tables.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

NETWORKS = ("network 1", "network 2", "network 3")
CLASSES = ("no growth", "easy", "medium", "difficult")
NAMES = {"C1": "Litter and bare ground", "C2": "Moist shrub", "C3": "Undergrowth in woodland", "C4": "Grass", "C5": "Dry shrub"}
SHOWN = {"focus_intensity_kw_m": "Intensity at the foci (kW/m)", "ros_m_min": "Rate of spread (m/min)", "dead_fuel_moisture": "Dead fuel moisture",
         "wind_mean_m_s": "Wind (m/s)", "wind_turn_deg": "Turn of the wind (degrees)", "slope_mean_pct": "Slope (%)", "shrub_frac": "Shrub",
         "grass_frac": "Grass", "timber_understory_frac": "Woodland with undergrowth", "timber_litter_frac": "Litter",
         "nonburnable_frac": "Does not burn", "foci": "Foci", "foci_separation_km": "Distance between foci (km)", "water_km": "Distance to water (km)"}
CLUSTERED = ("focus_intensity_kw_m", "ros_m_min", "dead_fuel_moisture", "wind_mean_m_s", "wind_turn_deg", "slope_mean_pct", "shrub_frac", "grass_frac",
             "timber_understory_frac", "timber_litter_frac", "nonburnable_frac", "foci", "foci_separation_km", "water_km")


def flights(runs: Path) -> dict:
    """{scenario: {controller: hectares}} from the recorded flights."""
    def read(name):
        return json.loads((runs / name).read_text(encoding="utf-8"))
    out: dict = {}
    for x in read("geographic-free-water-20261126/unseen.json"):
        if x["kind"] in ("v1", "v2", "v3"):
            out.setdefault(x["id"], {})[NETWORKS[int(x["kind"][1]) - 1]] = x["ha"]
    for k, name in enumerate(NETWORKS):
        for x in read(f"geographic-free-water-20261126/flown_v{k + 1}.json"):
            out.setdefault(x["id"], {})[name] = x["ha"]
    for x in read("rules-unseen-20261225/rows.json"):
        out[x["scenario_id"]].update(direct=x["direct"], finishing=x["urgent"])
    for x in read("reserved-rehearsal-20261224.json")["rows"]:
        out[x["scenario_id"]].update(fair=x["fair_rule"], none=x["no_intervention"])
    for x in read("water-free-20261126/results.json"):
        name = {("off", "no_intervention"): "none", ("B", "blind_hold_aware_heuristic"): "fair", ("C", "blind_hold_aware_heuristic"): "direct"}
        if x["id"] in out and (x["config"], x["policy"]) in name:
            out[x["id"]].setdefault(name[x["config"], x["policy"]], x["ha"])
    for stage in ("design", "confirmation", "selection"):
        for x in read(f"rules-20261225/{stage}/finish_urgent_heuristic.json"):
            out[x["id"]]["finishing"] = x["ha"]
    return out


def difficulty(row: dict) -> str:
    """By the fair rule, which is neither of the controllers compared: a class made with one of them would favour the other."""
    growth = row["none"] - row["start"]
    if growth <= 2:
        return CLASSES[0]
    saved = (row["none"] - row["fair"]) / growth
    return CLASSES[1] if saved >= 0.75 else CLASSES[2] if saved >= 0.25 else CLASSES[3]


def kmeans(x: np.ndarray, k: int, seed: int, starts: int = 20) -> np.ndarray:
    rng, best = np.random.default_rng(seed), (np.inf, None)
    for _ in range(starts):
        centres = x[rng.choice(len(x), 1)]
        while len(centres) < k:  # k-means++
            d = ((x[:, None] - centres[None]) ** 2).sum(-1).min(1)
            centres = np.vstack([centres, x[rng.choice(len(x), p=d / d.sum())]])
        for _ in range(100):
            label = ((x[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            moved = np.array([x[label == j].mean(0) if (label == j).any() else centres[j] for j in range(k)])
            if np.allclose(moved, centres):
                break
            centres = moved
        cost = ((x - centres[label]) ** 2).sum()
        if cost < best[0]:
            best = cost, label
    return best[1]


def rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index: 1 for the same groups, about 0 for unrelated ones."""
    table = np.array([[np.sum((a == i) & (b == j)) for j in np.unique(b)] for i in np.unique(a)], float)

    def pairs(v):
        return (v * (v - 1) / 2).sum()
    both, rows, cols, total = pairs(table), pairs(table.sum(1)), pairs(table.sum(0)), len(a) * (len(a) - 1) / 2
    expected = rows * cols / total
    return (both - expected) / ((rows + cols) / 2 - expected)


def subdivide(rows: list[dict]) -> None:
    """Split the dry shrub cluster, where nearly all the area burns, with the same characteristics and the same rule for k."""
    group = [r for r in rows if r["cluster"] == "C5"]
    x = np.array([[np.log1p(r[c]) if c in ("focus_intensity_kw_m", "ros_m_min") else r[c] for c in CLUSTERED] for r in group])
    x = (x - x.mean(0)) / x.std(0)
    incident = np.array([r["incident"] for r in group])
    names, rng, scan = np.unique(incident), np.random.default_rng(0), {}
    parts = [np.isin(incident, rng.choice(names, int(0.8 * len(names)), replace=False)) for _ in range(20)]
    for k in range(2, 7):
        label = kmeans(x, k, 0)
        scan[k] = [rand_index(label[m], kmeans(x[m], k, i + 1)) for i, m in enumerate(parts)]
        print(f"  dry shrub in {k}: stability mean {np.mean(scan[k]):.2f}, worst {min(scan[k]):.2f}, smallest group {np.bincount(label).min()}")
    k = max(scan, key=lambda n: min(scan[n]))
    label = kmeans(x, k, 0)
    order = sorted(range(k), key=lambda j: np.mean([r["growth"] for r, g in zip(group, label) if g == j]))
    for r, g in zip(group, label):
        r["cluster"] = f"C5{'abcdef'[order.index(g)]}"


def interval(d: np.ndarray, groups: list[str]) -> str:
    names, groups = sorted(set(groups)), np.array(groups)
    if len(names) < 5:
        return "(few fires)"
    s = np.array([[d[groups == g].sum(), (groups == g).sum()] for g in names])
    pick = np.random.default_rng(0).integers(0, len(names), (10000, len(names)))
    return "[{:+.2f}, {:+.2f}]".format(*np.percentile(s[pick, 0].sum(1) / s[pick, 1].sum(1), [2.5, 97.5]))


def compare(rows: list[dict], a: str, b: str) -> str:
    d = np.array([r[a] - r[b] for r in rows])
    return f"{d.mean():+7.2f} {interval(d, [r['area'] for r in rows]):16s} {np.sum(d < -1e-9):3d}/{np.sum(abs(d) <= 1e-9):3d}/{np.sum(d > 1e-9):3d}"


def table(rows: list[dict], key: str) -> None:
    print(f"  {'':12s} {'n':>4s} {'fires':>5s} {'none':>6s} {'direct':>6s} {'finish':>6s} {'net':>6s} | growth avoided: direct, net | "
          f"{'net - direct':>14s} (95 % by area) better/equal/worse | {'net - finishing':>16s}")
    for name in sorted({r[key] for r in rows}, key=lambda n: (CLASSES.index(n) if n in CLASSES else 0, n)):
        x = [r for r in rows if r[key] == name]
        mean = {c: np.mean([r[c] for r in x]) for c in ("none", "direct", "finishing", "network", "start")}
        saved = [100 * (mean["none"] - mean[c]) / max(mean["none"] - mean["start"], 1e-9) for c in ("direct", "network")]
        print(f"  {name:12s} {len(x):4d} {len({r['incident'] for r in x}):5d} {mean['none']:6.1f} {mean['direct']:6.1f} {mean['finishing']:6.1f} {mean['network']:6.1f} | "
              f"{saved[0]:3.0f} % {saved[1]:3.0f} % | {compare(x, 'network', 'direct')} | {compare(x, 'network', 'finishing')}")


def hardest(rows: list[dict]) -> dict[str, list[dict]]:
    """The difficult cases, and as many of the most intense and of those that grow most, which are known without flying a rule."""
    difficult = [r for r in rows if r["difficulty"] == CLASSES[3]]
    return {"share avoided": difficult, **{label: sorted(rows, key=lambda r: -r[key])[:len(difficult)]
                                           for label, key in (("intensity", "focus_intensity_kw_m"), ("growth", "growth"))}}


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """Chance that a random member of the second group has a higher value than one of the first."""
    a, b = x[~y], x[y]
    return float(np.mean((b[:, None] > a[None]) + 0.5 * (b[:, None] == a[None])))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    def rank(v):
        order = np.unique(v, return_inverse=True)[1]
        size = np.bincount(order)
        return (np.cumsum(size) - (size - 1) / 2)[order]
    return float(np.corrcoef(rank(x), rank(y))[0, 1]) if np.ptp(x) and np.ptp(y) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--table", type=Path, required=True, help="CSV to write, one row per scenario")
    args = parser.parse_args()
    flown, rows = flights(args.runs), []
    with (args.runs / "geographic-difficulty-clusters-20261124/scenario_table.csv").open(encoding="utf-8") as file:
        for t in csv.DictReader(file):
            r = {"scenario": t["scenario_id"], "incident": t["incident"], "area": t["activation_id"],
                 "set": {"development": "training", "holdout": "unseen", "validation": "unseen"}.get(t["partition"], t["partition"]),
                 "cluster": t["cluster"], **{c: float(t[c]) for c in SHOWN}, "start": float(t["initial_ha"]), **flown[t["scenario_id"]]}
            r["network"] = float(np.mean([r[n] for n in NETWORKS]))
            r["growth"], r["difficulty"] = r["none"] - r["start"], difficulty(r)
            rows.append(r)
    print(f"{len(rows)} scenarios")
    subdivide(rows)
    for title, key, order in (("What each class is like (means)", "difficulty", CLASSES), ("What each cluster is like (means)", "cluster", None)):
        order = order or sorted({r["cluster"] for r in rows})
        print(f"\n== {title}\n  {'':30s}" + "".join(f"{o:>11s}" for o in order))
        print(f"  {'scenarios':30s}" + "".join(f"{sum(r[key] == o for r in rows):11d}" for o in order))
        for c, label in {**SHOWN, "growth": "Growth without aircraft (ha)"}.items():
            print(f"  {label:30s}" + "".join(f"{np.mean([r[c] for r in rows if r[key] == o]):11.2f}" for o in order))
    print("\n== Difficulty in each cluster (%)")
    for c in sorted({r["cluster"] for r in rows}):
        x = [r["difficulty"] for r in rows if r["cluster"] == c]
        print(f"  {c:4s} n={len(x):4d} " + "  ".join(f"{d} {100 * x.count(d) / len(x):3.0f}" for d in CLASSES))
    two = [r for r in rows if r["difficulty"] in (CLASSES[1], CLASSES[3])]
    hard = np.array([r["difficulty"] == CLASSES[3] for r in two])
    print("\n== Difficult against easy, one characteristic at a time (AUC: 0.5 says nothing, 1 or 0 separates)")
    for c, value in sorted(((c, auc(np.array([r[c] for r in two]), hard)) for c in SHOWN), key=lambda v: -abs(v[1] - 0.5)):
        print(f"  {SHOWN[c]:32s} {value:.2f}")
    for name in ("unseen", "selection", "training"):
        part = [r for r in rows if r["set"] == name]
        for key in ("cluster", "difficulty"):
            print(f"\n== {name} fires by {key}")
            table(part, key)
        print(f"\n== {name}: the difficult cases by three definitions\n  {'':14s} {'net - direct':>30s} {'finishing - direct':>38s} {'net - finishing':>38s}")
        for label, chosen in hardest(part).items():
            print(f"  {label:14s}" + "".join(f"   {compare(chosen, a, b)}" for a, b in (("network", "direct"), ("finishing", "direct"), ("network", "finishing"))))
    print("\n== Does any characteristic tell where the network beats direct attack? (Spearman with net - direct, growth over 10 ha)")
    big = {name: [r for r in rows if r["set"] == name and r["growth"] > 10] for name in ("training", "selection", "unseen")}
    for c in (*SHOWN, "growth"):
        value = {n: spearman(np.array([r[c] for r in x]), np.array([r["network"] - r["direct"] for r in x])) for n, x in big.items()}
        print(f"  {SHOWN.get(c, 'Growth without aircraft'):32s}" + "  ".join(f"{n} {v:+.2f}" for n, v in value.items()))
    for name, x in big.items():
        x = sorted(x, key=lambda r: r["network"] - r["direct"])
        print(f"\n== {name}: where the network does best and worst against direct attack")
        for r in x[:5] + x[-5:]:
            print(f"  {r['scenario'][15:]:26s} {r['cluster']:4s} {r['difficulty']:10s} intensity {r['focus_intensity_kw_m']:6.0f} none {r['none']:5.0f} direct {r['direct']:5.0f} "
                  f"finishing {r['finishing']:5.0f} networks {'/'.join(str(int(r[n])) for n in NETWORKS)}  {r['network'] - r['direct']:+.1f}")
    columns = ["scenario", "incident", "area", "set", "cluster", "difficulty", *SHOWN, "start", "none", "growth", "fair", "direct", "finishing", *NETWORKS, "network"]
    args.table.parent.mkdir(parents=True, exist_ok=True)
    with args.table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [*columns, "network - direct", "network - finishing"], extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            r.update({"network - direct": r["network"] - r["direct"], "network - finishing": r["network"] - r["finishing"]})
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
