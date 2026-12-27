"""Fit the three learned maps of D-107 (speed, water effect, arrival) without some fires (D-126).

    fit_maps.py collect --runs RUNS --data DIR [--workers 9] [--every N]
    fit_maps.py fit --data DIR --out DIR [--exclude EMSR538 EMSR898] [--speed-epochs 60] [--turns]
    fit_maps.py compare --data DIR --maps A B
    fit_maps.py check --data DIR --scenarios-dir DIR [--maps DIR]

``collect`` flies the rules once over the 928 training and 128 selection scenarios; every fold then fits on a part of
those rows. It puts in one file the scripts that made the published maps, in runs/ of 2026-11-25 and 26: generate.py and
train.py of learned-hold and learned-arrival, collect.py and spread2.py (variant c, seeds 1 to 3) of the learned spread.
Selection fires only stop the training of the speed map in the original recipe. EMSR837 is never flown.
Use collect --corrected --scenarios-dir DIR and fit --corrected for the corrected family. Collection omits all
protected fires and the comparison areas. The three fits test and stop on whole activations, and the water map reads
the slope and wind that the policy reads in flight. check tells whether a corrected collection, and its maps, still
belong to a family and to this script. As in the original recipe, water only falls ahead of the fire: the water map
describes the effect on cells that do not burn yet.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
import pickle
import random
import shutil
import time

import numpy as np

from pandion.augmentation import NUM_TRANSFORMS, transform_grid, transform_vector
from pandion.cems_catalog import COMPARISON_AREAS, incidents_for_split
from pandion.environment import MOISTURE_KEYS
from pandion.identity import incident_group
from pandion.policy_artifact import file_hash, staged_file

FAMILY = "geographic-multi-ignition-family-d73-20261006"
UNSEEN = "EMSR837"
SELECTION = ("EMSR457", "EMSR632", "EMSR719", "EMSR892")
CORRECTED_EXCLUSIONS = frozenset({UNSEEN, *SELECTION} | {
    incident_group(area)
    for areas in (COMPARISON_AREAS, *map(incidents_for_split, ("validation", "reserved", "final_test")))
    for area in areas
})
MAPS = ("learned_spread.npz", "learned_hold.npz", "learned_arrival.npz")
SPEED_RUNS = (("no_intervention", None), ("heuristic", None), ("containment_heuristic", None),
              ("hold_aware_heuristic", None), ("random_valid", 1), ("random_valid", 2))
HOLD_RULES = ("heuristic", "blind_hold_aware_heuristic", "random_valid")
ARRIVAL_RULES = (*HOLD_RULES, "no_intervention")
HORIZON, NEVER, N, BREAKS = 3600.0, 1e9, 40, 9
DIRS = np.array(((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)))
DROPS = 7                                     # column of the water-effect rows with the number of drops


def _turn_arrival(array: np.ndarray, turn: int, *, channels: bool = False) -> np.ndarray:
    if not turn:
        return array
    result = np.moveaxis(transform_grid(np.moveaxis(array, (-2, -1), (0, 1)), turn), (0, 1), (-2, -1))
    if channels:
        # Both signed permutations are the same as for an (east, north) scenario vector.
        vectors = [transform_vector(axis, turn) for axis in ((1, 0), (0, 1))]
        for east, north in ((6, 7), (15, 16)):
            a, b = result[:, east].copy(), result[:, north].copy()
            result[:, east] = a * vectors[0][0] + b * vectors[1][0]
            result[:, north] = a * vectors[0][1] + b * vectors[1][1]
    return result


def _turn_speed_static(scenario: dict, turn: int) -> dict:
    return {**scenario, "fuel": transform_grid(scenario["fuel"], turn), "elev": transform_grid(scenario["elev"], turn),
            "forcing": [{**g, "midflame_wind_to_m_s": transform_vector(g["midflame_wind_to_m_s"], turn)} for g in scenario["forcing"]]}


def _speed_turn_indices(turn: int, size: int = N) -> tuple[np.ndarray, np.ndarray]:
    cells = np.argsort(transform_grid(np.arange(size ** 2).reshape(size, size), turn).ravel())
    directions = {tuple(d): i for i, d in enumerate(DIRS)}
    before = np.argsort([directions[transform_vector((dc, dr), turn)[::-1]] for dr, dc in DIRS])
    return cells, before


def _turn_speed_batch(samples: dict, index, cells, before, offset: int) -> dict:
    batch = {k: v[index] for k, v in samples.items()}
    batch["s"] += offset
    batch["j"] = cells[batch["j"]]
    batch["src"] = batch["src"][:, before]
    batch["wo"] = batch["wo"][:, before[:4]]
    return batch


# --- flights -------------------------------------------------------------------------------------------------------

def _speed_sample(flown: dict, cell: float) -> dict:
    return {"arrival": np.array([[np.inf if v is None else v for v in line] for line in flown["arrival_time_s"]], np.float32),
            "drops": [(float(d["time_s"]), round(d["target_local_m"][1] / cell), round(d["target_local_m"][0] / cell))
                      for d in flown["drops"]]}


def _speed_record(scenario: dict, runs: list[dict]) -> dict:
    fire = scenario["fire"]
    return {"scenario_id": scenario["scenario_id"], "activation_id": scenario["activation_id"],
            "fuel": np.array(fire["fuel_grid"], np.int16), "elev": np.array(fire["elevation_m"], np.float32),
            "init": np.array(fire["burn_mask"], bool), "forcing": scenario["environment"]["forcing"], "runs": runs}


def _oriented_hold_neighbor(elevation, wind, size, r, c, near) -> tuple[float, float, int, int]:
    east, north = wind

    def projections(dr, dc):
        step = math.hypot(dr, dc)
        return ((float(elevation[r][c]) - float(elevation[r - dr][c - dc])) / (step * size),
                (dc * east + dr * north) / step / 10)

    heat = max(h for h, _, _ in near)
    # Match the flight tie break in action_features.target_feature_array.
    wind_to, slope, dr, dc = max((*projections(dr, dc)[::-1], dr, dc) for h, dr, dc in near if h == heat)
    return slope, wind_to, dr, dc


def _hold_rows(scenario: dict, policy: str, oriented: list | None = None, *, flown: dict | None = None) -> list[tuple]:
    from pandion.geographic_integrated import NEIGHBORS, run_geographic_integrated as run
    from pandion.policies import candidate_cells, treated_counts
    from pandion.policy_inputs import fuel_family
    rng, out = random.Random(1), []
    if flown is None:
        flown = run(scenario, policy, policy_seed=1)
    arrival, horizon, size, last = flown["arrival_time_s"], float(scenario["fire"]["horizon_s"]), 100.0, {}
    for drop in flown["drops"]:
        for cell in map(tuple, drop["treated_cells"]):
            last[cell] = max(last.get(cell, -1.0), drop["time_s"])
    for decision in flown["decisions"]:
        obs = decision["observation"]
        now, cells, have = obs["time_s"], obs["fire"]["cells"], treated_counts(obs)
        candidates = candidate_cells({**obs, "max_stacked_drops": 99})          # cells with every drop included
        if not candidates:
            continue
        rng.shuffle(candidates)
        kept = [c for c in map(tuple, candidates) if last.get(c, -1.0) <= now + 1e-6]
        east, north = obs["midflame_wind_to_m_s"]
        elevation, fuel, moisture = obs["elevation_m"], obs["fuel_model"], obs["fuel_moisture"]
        for r, c in kept[:8] + [c for c in kept[8:] if have.get(c, 0)][:8]:
            near = []
            for dr, dc in NEIGHBORS:
                a, b = r - dr, c - dc
                if 0 <= a < len(cells) and 0 <= b < len(cells[0]) and cells[a][b].get("thermal_byte") is not None:
                    near.append((cells[a][b]["thermal_byte"], dr, dc))
            if not near:
                continue
            heats = [heat for heat, _, _ in near]
            hottest, dr, dc = max(near)
            step = float(np.hypot(dr, dc))
            features = [hottest / 255, sum(heats) / len(heats) / 255, len(heats) / 8,
                        (float(elevation[r][c]) - float(elevation[r - dr][c - dc])) / (step * size),
                        (dc * east + dr * north) / step / 10, float(np.hypot(east, north)) / 10, (horizon - now) / horizon,
                        min(have.get((r, c), 0), 3) / 3, *(float(moisture[k]) for k in MOISTURE_KEYS)]
            family = fuel_family(int(fuel[r][c]))
            row, label = features + [float(family == k) for k in range(7)], float(arrival[r][c] is not None)
            out.append((row, label))
            if oriented is not None:
                projections = _oriented_hold_neighbor(elevation, (east, north), size, r, c, near)[:2]
                oriented.append(projections)
    return out


def _arrival_grids(scenario: dict, policy: str, seed: int, *, flown: dict | None = None) -> list[tuple]:
    from pandion.geographic_integrated import run_geographic_integrated as run
    from pandion.learned_burn import burn_channels
    out = []
    if flown is None:
        flown = run(scenario, policy, policy_seed=seed)
    decisions, arrival = flown["decisions"], flown["arrival_time_s"]
    if not decisions:
        return out
    for i in sorted(random.Random(seed).sample(range(len(decisions)), min(4, len(decisions)))):
        obs = decisions[i]["observation"]
        x = burn_channels(obs, float(scenario["fire"]["horizon_s"]))
        minutes = np.array([[(v - obs["time_s"]) / 60 if v is not None else 999.0 for v in line] for line in arrival], np.float32)
        out.append((x.astype(np.float16), minutes.astype(np.float16), ((x[24] > 0) & (x[0] == 0)).astype(np.uint8)))
    return out


def _fly(item: tuple) -> dict:
    from pandion.geographic_integrated import run_geographic_integrated as run

    scenario, index, training = item
    hold_keys = tuple(_flight_key(rule, 1) for rule in HOLD_RULES) if training else ()
    arrival_keys = {}
    if training:
        for j, rule in enumerate(ARRIVAL_RULES):
            seed = 100 + (4 * index + j) % 5
            arrival_keys[_flight_key(rule, seed)] = seed
    cell = float(scenario["grid"]["cell_size_m"])
    speed, hold, projections, arrival = {}, {}, {}, {}
    for key in dict.fromkeys((*SPEED_RUNS, *hold_keys, *arrival_keys)):
        policy, seed = key
        flown = run(scenario, policy, policy_seed=seed, _record_observations=key in hold_keys or key in arrival_keys)
        if key in SPEED_RUNS:
            speed[key] = _speed_sample(flown, cell)
        if key in hold_keys:
            projections[key] = []
            hold[key] = _hold_rows(scenario, policy, projections[key], flown=flown)
        if key in arrival_keys:
            arrival[key] = _arrival_grids(scenario, policy, arrival_keys[key], flown=flown)
        del flown

    row = {"id": scenario["scenario_id"], "fire": scenario["activation_id"],
           "speed": _speed_record(scenario, [speed[key] for key in SPEED_RUNS])}
    if training:
        # Keep the original sample order even when readers share a flight.
        row["hold_oriented"] = [x for key in hold_keys for x in projections[key]]
        row["hold"] = [x for key in hold_keys for x in hold[key]]
        row["arrival"] = [x for key in arrival_keys for x in arrival[key]]
    return row


def _flight_key(policy: str, seed: int) -> tuple[str, int | None]:
    # Only random_valid consumes the policy RNG. Arrival sampling still uses its own seed.
    return policy, seed if policy == "random_valid" else None


def _partial_folder(target: Path) -> Path:
    if target.exists() or target.is_symlink():
        raise ValueError(f"{target} already exists")
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    return partial


class _Stack:
    """A .npy file written one grid at a time, byte for byte the np.save of np.stack of the grids.

    np.save leaves room in the header for a longer first axis, so ``finish`` can fill in the number of grids."""

    def __init__(self, path: Path) -> None:
        self.path, self.count, self.shape, self.dtype = path, 0, None, None

    def _header(self, file) -> None:
        np.lib.format.write_array_header_1_0(file, {
            "descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False, "shape": (self.count, *self.shape)})

    def add(self, grid: np.ndarray) -> None:
        grid = np.asarray(grid)
        if not self.count:
            self.shape, self.dtype = grid.shape, grid.dtype
        elif (grid.shape, grid.dtype) != (self.shape, self.dtype):
            raise ValueError(f"{self.path.name}: grids differ in shape or type")
        with self.path.open("ab") as file:
            if not self.count:
                self._header(file)
            file.write(grid.tobytes())
        self.count += 1

    def finish(self) -> None:
        if not self.count:
            raise ValueError(f"{self.path.name}: no grids")
        with self.path.open("r+b") as file:
            self._header(file)


def _joined(blocks: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(blocks) if blocks else np.array([], np.float32)


def collection_cases(family: Path, *, corrected: bool) -> list[dict]:
    from pandion.geographic_ppo import load_geographic_split, with_fleet

    excluded = CORRECTED_EXCLUSIONS if corrected else {UNSEEN}
    cases = [s for s in load_geographic_split("development", family) if incident_group(s["activation_id"]) not in excluded]
    if corrected:
        if any(s["fire"].get("spread_distance") != "along_slope"
               or s.get("water_model", {}).get("record_held_burning_drops") is not True for s in cases):
            raise ValueError(f"{family}: expected corrected scenarios")
    return with_fleet(cases, 2)


def collect(runs: Path, data: Path, workers: int, every: int = 1, *, scenarios_dir: Path | None = None,
            corrected: bool = False) -> None:
    if corrected != (scenarios_dir is not None):
        raise ValueError("--corrected and --scenarios-dir must be used together")
    if every < 1:
        raise ValueError("--every must be positive")
    family = scenarios_dir if scenarios_dir is not None else runs / FAMILY
    scenarios = collection_cases(family, corrected=corrected)
    partial = _partial_folder(data)
    items, index = [], 0
    for scenario in scenarios:
        training = incident_group(scenario["activation_id"]) not in SELECTION
        items.append((scenario, index, training))
        index += training
    items = items[::every]
    start = time.time()
    # A case is kept as compact arrays and its arrival grids go to disk, so memory does not hold the whole collection.
    cases, speed, features, labels, projections, hold_fires, arrival_fires = [], [], [], [], [], [], []
    grids = [_Stack(partial / f"arrival_{name}.npy") for name in ("X", "minutes", "mask")]
    training_scenarios = 0

    def record(results) -> None:
        nonlocal training_scenarios
        for i, row in enumerate(results, 1):
            if corrected:
                cases.append({"scenario_id": row["id"], "activation_id": row["fire"]})
            speed.append(row["speed"])
            training_scenarios += "hold" in row
            if hold := row.get("hold"):
                features.append(np.array([x for x, _ in hold], np.float32))
                labels.append(np.array([y for _, y in hold], np.float32))
                hold_fires.extend([row["fire"]] * len(hold))
            if row.get("hold_oriented"):
                projections.append(np.array(row["hold_oriented"], np.float32))
            for sample in row.get("arrival", []):
                for stack, grid in zip(grids, sample):
                    stack.add(grid)
                arrival_fires.append(row["fire"])
            if i % 100 == 0:
                print(f"{i}/{len(items)} scenarios, {time.time() - start:.0f} s", flush=True)

    if corrected and workers == 1:
        record(map(_fly, items))
    else:
        with get_context("spawn").Pool(workers) as pool:
            record(pool.imap(_fly, items, chunksize=2))
    for stack in grids:
        stack.finish()
    np.savez(partial / "hold.npz", X=_joined(features), y=_joined(labels), fire=np.array(hold_fires))
    if training_scenarios:                     # only they have projections
        np.save(partial / "hold_oriented.npy", _joined(projections))
    np.save(partial / "arrival_fire.npy", np.array(arrival_fires))
    (partial / "speed.pkl").write_bytes(pickle.dumps(speed))
    info = {"scenarios": len(speed), "training_scenarios": training_scenarios, "hold_rows": len(hold_fires), "grids": len(arrival_fires),
            "seconds": round(time.time() - start), "family_manifest_sha256": file_hash(family / "manifest.json"),
            "script_sha256": file_hash(__file__)}
    if corrected:
        info.update(corrected=True, every=every, eligible_scenarios=len(scenarios), cases=cases,
                    data_sha256={path.name: file_hash(path) for path in sorted(partial.iterdir())})
    (partial / "collected.json").write_text(json.dumps(info, indent=1))
    partial.rename(data)
    print(json.dumps(info))


# --- speed ---------------------------------------------------------------------------------------------------------

def _speed_samples(data: list[dict]) -> dict:
    """One row for each unreached cell with a reached neighbour: what an observer sees of one ignition, or its absence.

    NumPy finds the neighbours of all cells at once; Python then visits only the cells that give a row. Most cells of
    most flights have no reached neighbour."""
    import torch
    out: dict[str, list] = {k: [] for k in ("s", "j", "a", "src", "brk", "seg", "wt", "wo", "wet")}
    for index, scenario in enumerate(data):
        fuel, init, changes, seen = scenario["fuel"], scenario["init"], scenario["changes"], set()
        cells = np.argwhere((fuel > 0) & ~init)
        row, col = cells[:, 0], cells[:, 1]
        # Indices of the eight neighbours of each cell in an array with a border of one cell, which nothing reaches.
        beside = row[:, None] + 1 - DIRS[:, 0], col[:, None] + 1 - DIRS[:, 1]

        def intervals(mine: list, flank: list) -> tuple[list, list, list, list]:
            """The starts of the intervals between changes of weather or water, and the weather and drops in each."""
            bounds = sorted({0.0, *changes, *mine, *(t for v in flank for t in v)})[:BREAKS]
            bounds += [NEVER] * (BREAKS + 1 - len(bounds))
            starts = bounds[:BREAKS]
            return (bounds, [sum(b >= w for w in changes) if b < NEVER else 3 for b in starts],
                    [sum(t <= b for t in mine) for b in starts], [[sum(t <= b for t in v) for b in starts] for v in flank])

        dry = intervals([], [[]] * 4)             # the same for every cell that no water touches
        for flown in scenario["runs"]:
            arrival, drops = np.where(flown["arrival"] <= HORIZON, flown["arrival"], np.inf), {}
            for t, r, c in sorted(flown["drops"]):
                if t < arrival[r, c] and fuel[r, c] > 0 and len(drops.setdefault((r, c), [])) < 3:
                    drops[r, c].append(t)
            reached = arrival[row, col]
            near = np.pad(np.where(fuel > 0, arrival, np.inf), 1, constant_values=np.inf)[beside]
            sources = np.where(near < np.minimum(reached, HORIZON)[:, None], near, np.inf).astype(np.float32)
            found = np.isfinite(sources).any(1)
            rounded = np.round(sources[found], 2).tolist()
            for (r, c), a, source, close in zip(cells[found].tolist(), reached[found], sources[found], rounded):
                flank = [drops.get((r - DIRS[d][0], c - DIRS[d][1]), []) for d in range(4)]
                mine = drops.get((r, c), [])
                key = (r, c, round(float(a), 2), tuple(close), tuple(mine), tuple(map(tuple, flank)))
                if key in seen:
                    continue
                seen.add(key)
                wet = bool(mine) or any(flank)
                bounds, seg, wt, wo = intervals(mine, flank) if wet else dry
                for name, value in (("s", index), ("j", r * N + c), ("a", a), ("src", source), ("brk", bounds),
                                    ("seg", seg), ("wt", wt), ("wo", wo), ("wet", wet)):
                    out[name].append(value)
    kinds = {"a": torch.float32, "src": torch.float32, "brk": torch.float32, "wet": torch.bool}
    return {k: torch.tensor(np.array(v), dtype=kinds.get(k, torch.long)) for k, v in out.items()}


def _speed_data(folder: Path, *, write_cache: bool = True, corrected: bool = False) -> tuple[list[dict], dict]:
    import torch
    data = pickle.loads((folder / "speed.pkl").read_bytes())
    if corrected:
        _check_corrected_fires(s["activation_id"] for s in data)
    for scenario in data:                     # a station series with three intervals repeats the last one
        scenario["changes"] = [float(g["start_s"]) for g in scenario["forcing"]][1:]
        scenario["forcing"] = scenario["forcing"] + [scenario["forcing"][-1]] * (4 - len(scenario["forcing"]))
    key = file_hash(folder / "speed.pkl")[:16], file_hash(__file__)[:16]
    cache = folder / f"speed_samples-{key[0]}-{key[1]}.pt"
    if not cache.exists():
        samples = _speed_samples(data)
        if not write_cache:
            return data, samples
        with staged_file(cache) as stage:
            torch.save(samples, stage)
    return data, torch.load(cache, weights_only=True)


def _fit_speed(data: list[dict], samples: dict, training: set[int], stopping: set[int], seed: int, epochs: int,
               *, turns: bool = False, measure=None) -> tuple[dict, float]:
    import torch
    from torch import nn
    count = len(data)
    if turns or measure is not None:
        data = data + [_turn_speed_static(s, turn) for turn in range(1, NUM_TRANSFORMS) for s in data]
        indices = [tuple(torch.from_numpy(v) for v in _speed_turn_indices(turn)) for turn in range(NUM_TRANSFORMS)]
    dirs, unit = torch.tensor(DIRS), torch.tensor(DIRS / np.linalg.norm(DIRS, axis=1, keepdims=True), dtype=torch.float32)
    distance = torch.tensor(100.0 * np.linalg.norm(DIRS, axis=1), dtype=torch.float32)
    where = {tuple(d): i for i, d in enumerate(DIRS[:4].tolist())}
    flanks = torch.tensor([[0, 0]] * 4 + [[where[r, 0], where[0, c]] for r, c in DIRS[4:].tolist()])
    fuel = torch.tensor(np.stack([s["fuel"] for s in data]).astype(np.int64)).reshape(len(data), -1)
    height = np.stack([s["elev"] for s in data]).astype(np.float64)
    gx, gy = (torch.tensor(np.gradient(height, 100.0, axis=axis), dtype=torch.float32).reshape(len(data), -1) for axis in (2, 1))
    wind = torch.tensor([[g["midflame_wind_to_m_s"] for g in s["forcing"]] for s in data], dtype=torch.float32)
    moisture = torch.tensor([[[g["moisture"][k] for k in MOISTURE_KEYS] for g in s["forcing"]] for s in data], dtype=torch.float32)
    member = torch.zeros(count, dtype=torch.long)
    member[sorted(training)], member[sorted(stopping)] = 1, 2
    tr, va = ({k: v[member[samples["s"]] == part] for k, v in samples.items()} for part in (1, 2))
    codes = [int(c) for c in torch.unique(fuel[torch.unique(tr["s"])])]
    generator = torch.Generator().manual_seed(seed)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            index = torch.zeros(300, dtype=torch.long)
            index[codes] = torch.arange(1, len(codes) + 1)
            self.register_buffer("idx", index)
            inputs = 16 + 4 + 5 + 6 + 2
            self.emb = nn.Embedding(len(codes) + 1, 8)
            self.dry = nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
            self.wet = nn.Sequential(nn.Linear(2 * inputs + 9, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
            for module in self.modules():     # drawn from this fit's own generator, so fits can run side by side
                if isinstance(module, nn.Linear):
                    bound = 1 / math.sqrt(module.in_features)
                    nn.init.uniform_(module.weight, -bound, bound, generator=generator)
                    nn.init.uniform_(module.bias, -bound, bound, generator=generator)
            nn.init.normal_(self.emb.weight, generator=generator)
            nn.init.constant_(self.dry[-1].bias, math.log(0.05))

        def features(self, s, source, d, segment):
            target = source + dirs[d, 0] * N + dirs[d, 1]
            ux, uy, w = unit[d, 1], unit[d, 0], wind[s, segment]
            along, cross = w[..., 0] * ux + w[..., 1] * uy, -w[..., 0] * uy + w[..., 1] * ux
            sign = torch.where(cross < 0, -1.0, 1.0)
            f = [along / 3, cross.abs() / 3, torch.hypot(along, cross) / 3]
            for c in (source, target):
                f += [(gx[s, c] * ux + gy[s, c] * uy) * 3, (-gx[s, c] * uy + gy[s, c] * ux) * sign * 3]
            sides = ((fuel[s, source + dirs[d, 0] * N] > 0) & (fuel[s, source + dirs[d, 1]] > 0)) | (d < 4)
            f = torch.stack([*f, (d >= 4).float(), sides.float(), (along > 0).float() * along ** 2 / 9, cross * 0], -1)
            return torch.cat([self.emb(self.idx[fuel[s, source]]), self.emb(self.idx[fuel[s, target]]), f,
                              (moisture[s, segment] - 0.3) * 3], -1)

        def forward(self, x, i):
            """Predicted arrival at each target from its observed sources."""
            source_time, brk, seg = x["src"][i], x["brk"][i], x["seg"][i]
            b, e = torch.nonzero(torch.isfinite(source_time), as_tuple=True)
            start, s = source_time[b, e], x["s"][i][b]
            source = x["j"][i][b] - dirs[e, 0] * N - dirs[e, 1]
            segment = seg[b]
            low = torch.maximum(brk[b][:, :BREAKS], start[:, None])
            span = (brk[b][:, 1:] - low).clamp(min=0)
            live = span > 0
            ee, kk = torch.nonzero(live, as_tuple=True)
            f = self.features(s[ee], source[ee], e[ee], segment[ee, kk])
            log_speed = self.dry(f).squeeze(-1).clamp(-16, 2)
            drops, flank, beside = x["wt"][i][b][ee, kk], flanks[e[ee]], x["wo"][i][b][ee]
            row = torch.arange(len(ee))
            side = torch.maximum(beside[row, flank[:, 0], kk], beside[row, flank[:, 1], kk]) * (e[ee] >= 4)
            w, value = torch.nonzero(drops + side > 0).squeeze(-1), log_speed
            if len(w):                        # the water part also sees the interval in which the source was reached
                first = segment[torch.arange(len(segment)), live.int().argmax(1)]
                held = self.features(s[ee[w]], source[ee[w]], e[ee[w]], first[ee[w]])
                wet = torch.cat([held, f[w], (log_speed[w] / 3).unsqueeze(-1), nn.functional.one_hot(drops[w], 4).float(),
                                 nn.functional.one_hot(side[w], 4).float()], -1)
                value = value.index_add(0, w, -nn.functional.softplus(self.wet(wet).squeeze(-1)))
            speed = torch.zeros_like(span).index_put((ee, kk), value.clamp(min=-20).exp())
            progress = torch.cumsum(speed * span.clamp(max=1e7), 1)
            length, before = distance[e][:, None], torch.cat([torch.zeros_like(progress[:, :1]), progress[:, :-1]], 1)
            hit = live & (progress >= length)
            k = torch.where(hit.any(1), hit.int().argmax(1), live.int().cumsum(1).argmax(1))
            r = torch.arange(len(b))
            arrival = low[r, k] + ((length[:, 0] - before[r, k]).clamp(min=0.01) / speed[r, k].clamp(min=1e-9)).clamp(max=1e7)
            return torch.min(torch.full((len(i), 8), 1e8).index_put((b, e), arrival), 1).values

    def loss(net, x, i, turn=0):
        if turn:
            x = _turn_speed_batch(x, i, *indices[turn], turn * count)
            i = torch.arange(len(i))
        start, a = x["src"][i].min(1).values, x["a"][i]
        never = ~torch.isfinite(a)
        error = torch.log((net(x, i) - start).clamp(min=0) + 30) - torch.log(torch.where(never, torch.tensor(HORIZON), a) - start + 30)
        error = torch.where(never, error.clamp(max=0), error)
        return nn.functional.huber_loss(error, torch.zeros_like(error), delta=0.5, reduction="none")

    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), 2e-3)
    wet, dry = torch.nonzero(tr["wet"]).squeeze(-1), torch.nonzero(~tr["wet"]).squeeze(-1)
    dry_count = min(len(dry), 2 * len(wet))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=epochs * ((dry_count + len(wet)) // 1024) + epochs + 5)
    best, state = math.inf, None
    steps = 0
    for epoch in range(epochs):
        pick = torch.cat([wet, dry[torch.randperm(len(dry), generator=generator)[:dry_count]]])
        pick = pick[torch.randperm(len(pick), generator=generator)]
        for i in pick[:len(pick) // 1024 * 1024].split(1024):
            optimizer.zero_grad()
            turn = steps % NUM_TRANSFORMS if turns else 0
            loss(net, tr, i, turn).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            steps += 1
        with torch.no_grad():
            if turns:
                values = torch.empty(len(va["s"]))
                order = torch.arange(len(values))
                for turn in range(NUM_TRANSFORMS):
                    for i in order[turn::NUM_TRANSFORMS].split(4096):
                        if len(i):
                            values[i] = loss(net, va, i, turn)
            else:
                values = torch.cat([loss(net, va, i) for i in torch.arange(len(va["s"])).split(4096)])
        score = float(values[va["wet"]].mean() + values[~va["wet"]].mean()) / 2
        if score < best:
            best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
        if measure is not None:
            measure(epoch + 1, steps, score, net, loss)
    names = {"idx": "idx", "emb.weight": "emb", **{f"dry.{2 * k}.{long}": f"{short}{k}" for k in range(3) for long, short in (("weight", "w"), ("bias", "b"))}}
    return {short: state[long].numpy() for long, short in names.items()}, best


# --- water effect and arrival --------------------------------------------------------------------------------------

def _parts(fires: np.ndarray, rng: np.random.Generator, *, activations: bool = False) -> dict[str, np.ndarray]:
    """A fifth of the mapped areas to test, a fifth to stop the training, the rest to fit.

    With ``activations`` the fifths are of activations, so that two areas of one fire are on the same side."""
    if activations:
        fires = np.array([incident_group(f) for f in fires])
    areas = sorted(set(fires))
    rng.shuffle(areas)
    fifth = len(areas) // 5
    parts = {"test": np.isin(fires, areas[:fifth]), "stop": np.isin(fires, areas[fifth:2 * fifth])}
    return {**parts, "fit": ~(parts["test"] | parts["stop"])}


def _log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _hold_projections(folder: Path, x: np.ndarray, keep: np.ndarray | slice) -> None:
    """Replace, in the kept rows, slope and wind by the ones the policy reads in flight."""
    sidecar = folder / "hold_oriented.npy"
    projections = np.load(sidecar)
    with np.load(folder / "hold.npz") as z:
        rows = len(z["y"])
    if projections.shape != (rows, 2):
        raise ValueError(f"{sidecar}: expected two projections for each water row")
    x[:, 3:5] = projections[keep]


def _policy_range(x: np.ndarray) -> None:
    """The limits that pandion.action_features puts on slope and wind."""
    x[:, 3], x[:, 4] = np.clip(x[:, 3], -1.0, 1.0), np.clip(x[:, 4], -1.5, 1.5)


def _fit_hold(folder: Path, excluded: tuple[str, ...], *, turns: bool = False,
              corrected: bool = False) -> tuple[dict, dict]:
    import torch
    with np.load(folder / "hold.npz") as z:
        keep = ~np.isin([incident_group(f) for f in z["fire"]], excluded)
        x, y, fires = z["X"][keep], z["y"][keep], z["fire"][keep]
    if corrected or (turns and (folder / "hold_oriented.npy").is_file()):
        _hold_projections(folder, x, keep)
    if corrected:
        _policy_range(x)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    parts = _parts(fires, rng, activations=corrected)
    mu, sd = x[parts["fit"]].mean(0), x[parts["fit"]].std(0) + 1e-6
    inputs, target = torch.tensor((x - mu) / sd, dtype=torch.float32), torch.tensor(y)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.SiLU(), torch.nn.Linear(32, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
    optimizer, loss = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-5), torch.nn.BCEWithLogitsLoss()
    fit, stop, best, state, stale = np.flatnonzero(parts["fit"]), torch.tensor(parts["stop"]), math.inf, None, 0
    for _ in range(25):
        rng.shuffle(fit)
        for i in range(0, len(fit), 4096):
            batch = torch.as_tensor(fit[i:i + 4096])
            optimizer.zero_grad()
            loss(net(inputs[batch])[:, 0], target[batch]).backward()
            optimizer.step()
        with torch.no_grad():
            value = loss(net(inputs[stop])[:, 0], target[stop]).item()
        if value < best - 1e-4:
            best, state, stale = value, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 4:
                break
    weights = {"mu": mu, "sd": sd, **{f"{k}/{short}": state[f"{2 * k}.{long}"].numpy() for k in range(3) for long, short in (("weight", "w"), ("bias", "b"))}}
    return weights, {"test_areas": sorted(set(fires[parts["test"]])), "stop_log_loss": round(best, 4)}


def _arrival_logits(net, x):
    import torch
    h = torch.nn.functional.silu(net.inp(x))
    for block in net.blocks:
        h = torch.nn.functional.silu(h + block(h))
    return net.out(h)


def _arrival_net(outputs: int):
    from torch import nn
    net = nn.Module()
    net.inp = nn.Conv2d(25, 32, 3, padding=1)
    net.blocks = nn.ModuleList(nn.Sequential(nn.Conv2d(32, 32, 3, padding=d, dilation=d), nn.SiLU(),
                                             nn.Conv2d(32, 32, 3, padding=d, dilation=d)) for d in (1, 2, 4, 8, 4, 2, 1))
    net.out = nn.Conv2d(32, outputs, 1)
    return net


def _fit_arrival(folder: Path, excluded: tuple[str, ...], *, turns: bool = False, device: str | None = None,
                 every: int = 1, epochs: int = 25, measure=None, corrected: bool = False) -> tuple[dict, dict]:
    import torch
    x, minutes, mask = (np.load(folder / f"arrival_{name}.npy", mmap_mode="r") for name in ("X", "minutes", "mask"))
    fires = np.load(folder / "arrival_fire.npy")
    rows = np.flatnonzero(~np.isin([incident_group(f) for f in fires], excluded))
    limits = np.array([1, 3, 10, 30, 120], np.float32)       # 120 is past the horizon: "by the end"
    torch.manual_seed(0)
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(0)
    split = _parts(fires[rows], np.random.default_rng(0), activations=corrected)
    parts = {name: rows[part] for name, part in split.items()}
    if every != 1:
        sampling = np.random.default_rng(20261225)
        parts = {name: np.sort(sampling.choice(indices, max(1, len(indices) // every), replace=False)) for name, indices in parts.items()}
    total, square, cells = np.zeros(25), np.zeros(25), 0
    for i in range(0, len(parts["fit"]), 256):
        block = x[parts["fit"][i:i + 256]].astype(np.float64)
        total, square, cells = total + block.sum((0, 2, 3)), square + (block ** 2).sum((0, 2, 3)), cells + block[:, 0].size
    mu = (total / cells).astype(np.float32)
    sd = (np.sqrt(np.maximum(square / cells - (total / cells) ** 2, 0)) + 1e-3).astype(np.float32)
    if turns:
        # All eight copies have zero mean and a shared second moment for each vector pair.
        for pair in ([6, 7], [15, 16]):
            mu[pair] = 0
            sd[pair] = math.sqrt(float(square[pair].mean() / cells)) + 1e-3
    net = _arrival_net(len(limits)).to(device)
    optimizer, loss = torch.optim.Adam(net.parameters(), 1.5e-3, weight_decay=1e-5), torch.nn.BCEWithLogitsLoss(reduction="none")

    def batch(index, turn=0):
        index = np.sort(index)
        grids = _turn_arrival(x[index].astype(np.float32), turn, channels=True)
        values = (grids - mu[None, :, None, None]) / sd[None, :, None, None]
        label = (_turn_arrival(minutes[index], turn)[:, None] <= limits[None, :, None, None]).astype(np.float32)
        valid = _turn_arrival(mask[index].astype(np.float32), turn)[:, None]
        return (torch.from_numpy(a).to(device) for a in (values, label, valid))

    best, state, stale = math.inf, None, 0
    steps = 0
    for epoch in range(epochs):
        rng.shuffle(parts["fit"])
        for i in range(0, len(parts["fit"]), 32):
            turn = steps % NUM_TRANSFORMS if turns else 0
            values, label, valid = batch(parts["fit"][i:i + 32], turn)
            optimizer.zero_grad()
            ((loss(_arrival_logits(net, values), label) * valid).sum() / (valid.sum() * len(limits)).clamp(min=1)).backward()
            optimizer.step()
            steps += 1
        error = weight = 0.0
        stop = [(turn, parts["stop"][turn::NUM_TRANSFORMS]) for turn in range(NUM_TRANSFORMS)] if turns else [(0, parts["stop"])]
        with torch.no_grad():
            for turn, indices in stop:
                for i in range(0, len(indices), 64):
                    values, label, valid = batch(indices[i:i + 64], turn)
                    error += float((loss(_arrival_logits(net, values), label) * valid).sum())
                    weight += float(valid.sum()) * len(limits)
        value = error / weight
        if measure is not None:
            measure(epoch + 1, steps, value, net, mu, sd, limits)
        if value < best - 1e-4:
            best, state, stale = value, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 3:
                break
    weights = {"mu": mu, "sd": sd, "minutes": limits, **{f"net/{k}": v.numpy() for k, v in state.items()}}
    return weights, {"test_areas": sorted(set(fires[parts["test"]])), "stop_log_loss": round(best, 4)}


def _check_corrected_fires(areas: Iterable[str]) -> None:
    forbidden = CORRECTED_EXCLUSIONS.intersection(incident_group(area) for area in areas)
    if forbidden:
        raise ValueError("protected fires in corrected map data: " + ", ".join(sorted(forbidden)))


def _check_collection(data: Path, collected: dict) -> None:
    """A corrected collection is complete, was written by this script and has not changed since."""
    if not collected.get("corrected") or collected.get("every") != 1:
        raise ValueError("corrected fitting requires a complete corrected collection")
    if collected.get("script_sha256") != file_hash(__file__):
        raise ValueError(f"{data}: collected by another version of fit_maps.py")
    recorded = collected.get("data_sha256")
    files = {"speed.pkl", "hold.npz", "hold_oriented.npy", "arrival_X.npy", "arrival_minutes.npy",
             "arrival_mask.npy", "arrival_fire.npy"}
    if not recorded or set(recorded) != files or any(file_hash(data / name) != digest for name, digest in recorded.items()):
        raise ValueError(f"{data}: data files differ from the ones collected")


def check(data: Path, family: Path, maps: Path | None = None) -> None:
    """Refuse to reuse a corrected collection, or its maps, that belong to something else."""
    collected = json.loads((data / "collected.json").read_text())
    _check_collection(data, collected)
    if collected.get("family_manifest_sha256") != file_hash(family / "manifest.json"):
        raise ValueError(f"{data}: collected from another family than {family}")
    if maps is not None:
        info = json.loads((maps / "maps.json").read_text())
        if info.get("collected") != collected:
            raise ValueError(f"{maps}: fitted on another collection than {data}")
        if info.get("sha256") != {name: file_hash(maps / name) for name in MAPS}:
            raise ValueError(f"{maps}: a map differs from the one recorded")


def _speed_partition(groups: list[str], excluded: tuple[str, ...], corrected: bool) -> tuple[set[int], set[int]]:
    available = set(groups) - set(SELECTION)
    unknown = set(excluded) - available
    if unknown:
        raise ValueError("not training fires: " + ", ".join(sorted(unknown)))
    training_fires = available - set(excluded)
    stopping_fires = SELECTION
    if corrected:
        _check_corrected_fires(groups)
        areas = sorted(training_fires)
        if len(areas) < 2:
            raise ValueError("corrected speed fit needs at least two eligible fires")
        np.random.default_rng(0).shuffle(areas)
        stopping_fires = tuple(areas[:max(1, len(areas) // 5)])
        training_fires.difference_update(stopping_fires)
    return ({i for i, g in enumerate(groups) if g in training_fires},
            {i for i, g in enumerate(groups) if g in stopping_fires})


def fit(data: Path, out: Path, excluded: tuple[str, ...], speed_epochs: int = 60, *, turns: bool = False,
        corrected: bool = False) -> dict:
    """Write the three maps and maps.json, which lists the fires that each one has seen."""
    collected = json.loads((data / "collected.json").read_text())
    if corrected != collected.get("corrected", False):
        raise ValueError("corrected fitting requires a complete corrected collection")
    if corrected:
        _check_collection(data, collected)
        _check_corrected_fires(np.load(data / "arrival_fire.npy"))
        with np.load(data / "hold.npz") as hold:
            _check_corrected_fires(hold["fire"])
    partial = _partial_folder(out)
    import torch
    scenarios, samples = _speed_data(data, write_cache=not turns, corrected=corrected)
    groups = [incident_group(s["activation_id"]) for s in scenarios]
    training, stopping = _speed_partition(groups, excluded, corrected)
    start, seconds = time.time(), {}
    torch.set_num_threads(3)
    with ThreadPoolExecutor(3) as pool:
        nets = list(pool.map(lambda seed: _fit_speed(scenarios, samples, training, stopping, seed, speed_epochs, turns=turns), (1, 2, 3)))
    np.savez(partial / MAPS[0], **{f"{i}/{k}": v for i, (weights, _) in enumerate(nets) for k, v in weights.items()})
    seconds["speed"], start = round(time.time() - start), time.time()
    hold, hold_info = _fit_hold(data, excluded, turns=turns, corrected=corrected)
    np.savez(partial / MAPS[1], **hold)
    seconds["hold"], start = round(time.time() - start), time.time()
    arrival, arrival_info = _fit_arrival(data, excluded, turns=turns, corrected=corrected)
    np.savez(partial / MAPS[2], **arrival)
    seconds["arrival"] = round(time.time() - start)
    info = {"excluded": sorted(excluded), "training_fires": sorted({groups[i] for i in training}), "stopping_fires": sorted({groups[i] for i in stopping}) if corrected else sorted(SELECTION),
            "training_scenarios": len(training), "speed_epochs": speed_epochs, "speed_stop_loss": [round(v, 5) for _, v in nets],
            "hold": hold_info, "arrival": arrival_info, "seconds": seconds, "collected": collected,
            "sha256": {name: file_hash(partial / name) for name in MAPS}}
    if turns:
        info["turns"] = NUM_TRANSFORMS
        info["hold_oriented"] = (data / "hold_oriented.npy").is_file()
    if corrected:
        info["hold_oriented"] = True
    (partial / "maps.json").write_text(json.dumps(info, indent=1))
    partial.rename(out)
    print(json.dumps(info))
    return info


def compare(data: Path, folders: list[Path]) -> dict:
    """Errors of several sets of maps on the same rows: the areas that a fit with no excluded fire keeps for testing."""
    import torch
    from pandion.learned_burn import load_net
    from pandion.learned_hold import burn_probability
    from pandion.learned_spread import learned_head_speed
    names = {folder: folder.name for folder in folders}
    if len(set(names.values())) < len(folders):  # maps-all of two experiments
        names = {folder: str(folder) for folder in folders}
    result: dict[str, dict] = {name: {} for name in names.values()}
    record = data / "collected.json"
    corrected = record.is_file() and json.loads(record.read_text()).get("corrected", False)
    with np.load(data / "hold.npz") as z:
        test = _parts(z["fire"], np.random.default_rng(0), activations=corrected)["test"]
        x, y = z["X"][test], z["y"][test]
    if corrected:
        _hold_projections(data, x, test)
        _policy_range(x)
    for folder in folders:
        p = burn_probability(x, folder / MAPS[1])
        result[names[folder]]["hold_log_loss"] = round(_log_loss(p, y), 4)
        result[names[folder]]["hold_risk_by_drops"] = [round(float(p[np.abs(x[:, DROPS] - k / 3) < 1e-3].mean()), 3) for k in range(4)]
    fires = np.load(data / "arrival_fire.npy")
    test = _parts(fires, np.random.default_rng(0), activations=corrected)["test"]
    rows = np.flatnonzero(test)[::4]
    grids, minutes, mask = (np.load(data / f"arrival_{name}.npy", mmap_mode="r")[rows] for name in ("X", "minutes", "mask"))
    reached = torch.from_numpy((grids[:, 0] > 0).astype(np.float32))[:, None]
    near = (torch.nn.functional.max_pool2d(reached, 7, 1, 3)[:, 0].numpy() > 0) & (mask > 0)
    for folder in folders:
        net, mu, sd, limits = load_net(str(folder / MAPS[2]))
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(_arrival_logits(net, torch.from_numpy((grids[i:i + 64].astype(np.float32) - mu[None, :, None, None]) / sd[None, :, None, None])))
                           for i in range(0, len(grids), 64)]).numpy()
        result[names[folder]]["arrival_near_log_loss"] = {f"{limit:g} min": round(_log_loss(p[:, k][near], (minutes <= limit)[near]), 4) for k, limit in enumerate(limits)}
    speeds = {folder: [] for folder in folders}
    areas = set(fires[test].tolist())
    for scenario in pickle.loads((data / "speed.pkl").read_bytes()):
        if scenario["activation_id"] not in areas:
            continue
        first = scenario["forcing"][0]
        observation = {"fuel_model": scenario["fuel"].tolist(), "elevation_m": scenario["elev"].tolist(), "cell_size_m": 100.0,
                       "midflame_wind_to_m_s": first["midflame_wind_to_m_s"], "fuel_moisture": first["moisture"]}
        for folder in folders:
            speeds[folder].append(learned_head_speed(observation, folder / MAPS[0]).ravel())
    reference = np.concatenate(speeds[folders[0]])
    burnable = reference > 0
    for folder in folders:
        ratio = np.log(np.concatenate(speeds[folder])[burnable] / reference[burnable])
        result[names[folder]]["speed_log_ratio_to_first"] = {"mean": round(float(ratio.mean()), 4), "mean_abs": round(float(np.abs(ratio).mean()), 4),
                                                           "p99_abs": round(float(np.percentile(np.abs(ratio), 99)), 4)}
    print(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    collecting = commands.add_parser("collect")
    collecting.add_argument("--runs", type=Path, default=Path("runs"))
    collecting.add_argument("--scenarios-dir", type=Path)
    collecting.add_argument("--corrected", action="store_true", help="Use corrected physics and omit all protected fires")
    collecting.add_argument("--workers", type=int, default=9)
    collecting.add_argument("--every", type=int, default=1, help="Fly one scenario in N, to try the script")
    fitting = commands.add_parser("fit")
    fitting.add_argument("--out", type=Path, required=True)
    fitting.add_argument("--exclude", nargs="+", default=[], metavar="FIRE")
    fitting.add_argument("--speed-epochs", type=int, default=60)
    fitting.add_argument("--corrected", action="store_true", help="Require a complete corrected collection")
    fitting.add_argument("--turns", action="store_true", help="Cycle through the eight scenario symmetries during fitting")
    comparing = commands.add_parser("compare")
    comparing.add_argument("--maps", nargs="+", type=Path, required=True)
    checking = commands.add_parser("check", help="Verify a corrected collection, and its maps, before reusing them")
    checking.add_argument("--scenarios-dir", type=Path, required=True)
    checking.add_argument("--maps", type=Path)
    for command in (collecting, fitting, comparing, checking):
        command.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "collect":
            collect(args.runs, args.data, args.workers, args.every, scenarios_dir=args.scenarios_dir, corrected=args.corrected)
        elif args.command == "fit":
            fit(args.data, args.out, tuple(args.exclude), args.speed_epochs, turns=args.turns, corrected=args.corrected)
        elif args.command == "check":
            check(args.data, args.scenarios_dir, args.maps)
        else:
            compare(args.data, args.maps)
    except (OSError, ValueError) as error:
        raise SystemExit(" ".join(str(error).splitlines())) from None


if __name__ == "__main__":
    main()
