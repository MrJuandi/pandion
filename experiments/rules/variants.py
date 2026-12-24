"""Rules under development. A variant is a name made of ranking terms, "started+dim": the candidate with the lowest tuple wins.

Every term reads the observation only. Ties always end in the downwind rank of the published rules.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import hypot

from pandion.policies import _downwind_rank, _is_burnable_fuel, _observed_burning, treated_counts

AROUND = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
CRUISE_M_S = 80.0
REFILL_S = 180.0


@lru_cache(maxsize=None)
def burnable(code: str) -> bool:
    return _is_burnable_fuel(code)


class View:
    """What the terms read, computed once per decision."""

    def __init__(self, obs: dict, candidates: list[list[int]]):
        self.obs, self.cells, self.fuel, self.size = obs, obs["fire"]["cells"], obs["fuel_model"], float(obs["cell_size_m"])
        self.now, self._open = obs["time_s"], {}
        self.rows, self.cols = len(self.cells), len(self.cells[0])
        self.drops = Counter(map(tuple, obs.get("known_burning_drops", [])))
        self.wet = treated_counts(obs)
        self.height = obs["elevation_m"]
        self.wind = obs["midflame_wind_to_m_s"]
        self.burning = {(r, c) for r in range(self.rows) for c in range(self.cols) if _observed_burning(self.cells[r][c])}
        self.front = {cell for cell in self.burning if self.open(cell)}
        self.focus = {}
        self.focus_front = {}
        for start in sorted(self.front):
            if start in self.focus:
                continue
            group, queue = {start}, [start]
            while queue:
                r, c = queue.pop()
                for dr, dc in AROUND:
                    near = (r + dr, c + dc)
                    if near in self.front and near not in group:
                        group.add(near)
                        queue.append(near)
            for cell in group:
                self.focus[cell] = start
            self.focus_front[start] = group
        self.others = [o for o in obs.get("fleet", []) if o["index"] != obs.get("aircraft_index", 0)]
        self.taken = {(int(round(o["target_m"][1] / self.size)), int(round(o["target_m"][0] / self.size)))
                      for o in self.others if o["phase"] == "transit_to_drop"}

    def unburned(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols and not self.cells[r][c]["fire_detected"] and burnable(self.fuel[r][c])

    def open(self, cell: tuple) -> tuple:
        """Unburned neighbours the fire of this cell can still reach (diagonals need both orthogonal cells)."""
        r, c = cell
        if cell not in self._open:
            self._open[cell] = self._find_open(r, c)
        return self._open[cell]

    def _find_open(self, r: int, c: int) -> tuple:
        return tuple((dr, dc) for dr, dc in AROUND if self.unburned(r + dr, c + dc)
                     and not (dr and dc and not (burnable(self.fuel[r + dr][c]) and burnable(self.fuel[r][c + dc]))))

    def source(self, cell: tuple) -> tuple:
        """The burning cell a target belongs to: itself, or its brightest burning neighbour."""
        if cell in self.burning:
            return cell
        near = [(cell[0] + dr, cell[1] + dc) for dr, dc in AROUND if (cell[0] + dr, cell[1] + dc) in self.burning]
        return max(near, key=self.heat, default=cell)

    def heat(self, cell: tuple) -> int:
        return self.cells[cell[0]][cell[1]].get("thermal_byte") or 0

    def push(self, cell: tuple, step: tuple) -> float:
        """How much wind and slope push the fire along a step: wind component (m/s) plus ten times the slope."""
        (r, c), (dr, dc) = cell, step
        length = hypot(dr, dc)
        slope = (self.height[r + dr][c + dc] - self.height[r][c]) / (length * self.size)
        return (dc * self.wind[0] + dr * self.wind[1]) / length + 10.0 * slope

    def distance(self, cell: tuple, x: float, y: float) -> float:
        return hypot(cell[1] * self.size - x, cell[0] * self.size - y)


def _heat(v, cell):
    return v.heat(v.source(cell))


def _open(v, cell):
    return len(v.open(v.source(cell)))


def _focus_size(v, cell):
    return len(v.focus_front.get(v.focus.get(v.source(cell)), ()))


def _cycle(v, cell):
    """Seconds from here to the target, back to the water and refilled."""
    return (v.distance(cell, *v.obs["aircraft"]["position_m"]) + v.distance(cell, *v.obs["water_source_m"])) / CRUISE_M_S + REFILL_S


def _age(v, cell):
    r, c = v.source(cell)
    return v.now - (v.cells[r][c]["arrival_time_s"] or 0.0)


TERMS = {
    "burning": lambda v, cell: cell not in v.burning,
    "started": lambda v, cell: not (v.drops[cell] or v.wet.get(cell, 0)),
    "fresh": lambda v, cell: bool(v.drops[cell] or v.wet.get(cell, 0)),
    "fewest": lambda v, cell: v.drops[cell] or v.wet.get(cell, 0),
    "dim": _heat,
    "bright": lambda v, cell: -_heat(v, cell),
    "small": _focus_size,
    "large": lambda v, cell: -_focus_size(v, cell),
    "open": lambda v, cell: -_open(v, cell),
    "closed": _open,
    "push": lambda v, cell: -max((v.push(v.source(cell), step) for step in v.open(v.source(cell))), default=0.0),
    "near": lambda v, cell: v.distance(cell, *v.obs["aircraft"]["position_m"]),
    "young": _age,
    "old": lambda v, cell: -_age(v, cell),
}


class Variants(dict):
    """Builds a rule from its name; explicitly registered rules take precedence."""

    def __missing__(self, name: str):
        terms = [TERMS[term] for term in name.split("+")]

        def choose(obs: dict, candidates: list[list[int]]) -> list[int]:
            view = View(obs, candidates)
            return min(candidates, key=lambda cell: tuple(term(view, tuple(cell)) for term in terms) + _downwind_rank(obs, cell))

        self[name] = choose
        return choose


VARIANTS = Variants()


def _reaches_first(v, cell):
    """Whether the other aircraft's focus is another one (0) or this one (1)."""
    return any(v.focus.get(t) == v.focus.get(v.source(cell)) for t in v.taken)


def _potential(v, cell):
    """Unburned burnable cells within ten cells of the target, on the side wind and slope push to."""
    r, c = v.source(cell)
    total = 0
    for dr in range(-10, 11):
        for dc in range(-10, 11):
            if dr * dr + dc * dc <= 100 and dc * v.wind[0] + dr * v.wind[1] >= 0 and v.unburned(r + dr, c + dc):
                total += 1
    return total


def _edges(v, cell):
    """Open paths of the fire that a drop on this cell would close if it held."""
    if cell in v.burning:
        return len(v.open(cell))
    r, c = cell
    return sum(1 for dr, dc in AROUND if (r + dr, c + dc) in v.burning and (-dr, -dc) in v.open((r + dr, c + dc)))


def _resisted(v, cell):
    """Whether a cell no brighter than this one already took as many drops as this one plus one and still burns."""
    n, heat = v.drops[cell], v.heat(cell)
    return any(m > n and other in v.front and v.heat(other) <= heat for other, m in v.drops.items() if other != cell)


TERMS |= {
    "elsewhere": _reaches_first,
    "together": lambda v, cell: not _reaches_first(v, cell),
    "potential": lambda v, cell: -_potential(v, cell),
    "lowpotential": _potential,
    "edges": lambda v, cell: -_edges(v, cell),
    "unproven": _resisted,
    "headheat": lambda v, cell: -_heat(v, cell) * _open(v, cell),
    "leastheat": lambda v, cell: _heat(v, cell) * _open(v, cell),
    "heatperopen": lambda v, cell: _heat(v, cell) / max(_open(v, cell), 1),
    "cycle": _cycle,
}


TERMS |= {
    "most": lambda v, cell: -v.drops[cell] if cell in v.burning else 0,
    "heatband": lambda v, cell: _heat(v, cell) // 10,
    "grown": lambda v, cell: sum(1 for r in range(v.rows) for c in range(v.cols) if v.cells[r][c]["fire_detected"]
                                 and hypot(r - cell[0], c - cell[1]) <= 5),
}


def _need(v, cell):
    """Drops this cell still needs, learned in flight: one more than any cell no brighter than it has taken without going out."""
    source, heat = v.source(cell), _heat(v, cell)
    resisted = max((n for other, n in v.drops.items() if other in v.front and v.heat(other) <= heat), default=0)
    return 1 + resisted - v.drops[source]


def _focus_need(v, cell):
    """Drops needed to put out the whole focus, with the same estimate."""
    return sum(_need(v, other) for other in v.focus_front.get(v.focus.get(v.source(cell)), ()))


def _spread_time(v, cell):
    """Seconds left before this cell lights a neighbour, from how long the cells already reached took to do it.

    The cells whose brightness is closest to this one's are the guide; with none, the brighter cell is taken as the faster.
    """
    source = v.source(cell)
    if not hasattr(v, "took"):
        v.took = []
        for r, c in v.burning:
            start = v.cells[r][c]["arrival_time_s"]
            later = [v.cells[r + dr][c + dc]["arrival_time_s"] - start for dr, dc in AROUND
                     if 0 <= r + dr < v.rows and 0 <= c + dc < v.cols and v.cells[r + dr][c + dc]["fire_detected"]
                     and v.cells[r + dr][c + dc]["arrival_time_s"] > start]
            if later:
                v.took.append((v.heat((r, c)), min(later)))
    if not v.took:
        return None
    heat = v.heat(source)
    return min(v.took, key=lambda item: (abs(item[0] - heat), item[1]))[1] - _age(v, cell)


def _late(v, cell):
    """Whether the cell will have lit a neighbour before the aircraft arrives."""
    left = _spread_time(v, cell)
    return left is not None and left < v.distance(cell, *v.obs["aircraft"]["position_m"]) / CRUISE_M_S


TERMS |= {
    "need": _need,
    "focusneed": _focus_need,
    "intime": _late,
    "soonest": lambda v, cell: _spread_time(v, cell) or 0.0,
    "touched": lambda v, cell: len(v.focus_front.get(v.focus.get(v.source(cell)), ())) - 4 * v.drops[cell],
}


def _exposure(v, cell):
    """How directly wind and slope push the fire of this cell towards fuel: cosine of the best open direction, from -1 to 1."""
    r, c = source = v.source(cell)
    north, south = v.height[min(r + 1, v.rows - 1)][c], v.height[max(r - 1, 0)][c]
    east, west = v.height[r][min(c + 1, v.cols - 1)], v.height[r][max(c - 1, 0)]
    px = v.wind[0] + 10.0 * (east - west) / (2 * v.size)
    py = v.wind[1] + 10.0 * (north - south) / (2 * v.size)
    norm = hypot(px, py)
    return max(((dc * px + dr * py) / (hypot(dr, dc) * norm) for dr, dc in v.open(source)), default=1.0) if norm else 1.0


def _calm(weight):
    return lambda v, cell: _heat(v, cell) + weight * _exposure(v, cell)


TERMS |= {f"calm{w}": _calm(w) for w in (10, 20, 40, 80)}
TERMS["tooDim"] = lambda v, cell: _heat(v, cell) < 100


def _score(minute: float, age: float, calm: float = 0.0):
    """Brightness plus `minute` levels per minute of flight to the target, minus `age` levels per minute the cell has burned."""
    return lambda v, cell: (_heat(v, cell) + minute * v.distance(cell, *v.obs["aircraft"]["position_m"]) / CRUISE_M_S / 60
                            - age * _age(v, cell) / 60 + calm * _exposure(v, cell))


TERMS |= {f"score{m}_{a}_{c}": _score(m, a, c) for m in (0, 5, 10, 20, 40) for a in (0, 1, 2, 4) for c in (0, 20, 40)}


TERMS |= {f"score{m}_{a}_{c}": _score(m, a, c) for m in (0, 2, 5, 10, 20, 40) for a in (0, .5, 1, 1.5, 2, 3, 4) for c in (0, 10, 20, 40)}
TERMS |= {f"plus{b}": (lambda b: lambda v, cell: _score(5, 1)(v, cell) - b * v.drops[cell])(b) for b in (10, 20, 40)}
TERMS |= {f"ahead{b}": (lambda b: lambda v, cell: _score(5, 1)(v, cell) - b * len(v.open(v.source(cell))))(b) for b in (1, 2, 4)}


def _quit(limit):
    """Whether a cell has taken `limit` drops and still burns."""
    return lambda v, cell: cell in v.burning and v.drops[cell] >= limit


def _quit_learned(margin):
    """Whether a cell still burns with `margin` more drops than any cell that went out took."""
    def term(v, cell):
        out = max((n for (r, c), n in v.drops.items() if (r, c) not in v.burning), default=0)
        return out > 0 and v.drops[cell] >= out + margin
    return term


def _left(weight):
    def term(v, cell):
        left = _spread_time(v, cell)
        return _heat(v, cell) + weight * ((left if left is not None else -_age(v, cell)) / 60)
    return term


TERMS |= {f"quit{n}": _quit(n) for n in (2, 4, 5, 6)} | {f"learnquit{n}": _quit_learned(n) for n in (1, 2, 3)}
TERMS |= {f"left{w}": _left(w) for w in (.5, 1, 2)}
TERMS["leftover"] = lambda v, cell: _open(v, cell) <= 2


def _no_pocket(least):
    """Burning cells, and unburned ones whose watering would close at least `least` paths of the fire; anything else last."""
    return lambda v, cell: cell not in v.burning and _edges(v, cell) < least


TERMS |= {f"pocket{n}": _no_pocket(n) for n in (3, 4, 5)}


def _wait(obs, candidates):
    """Like most+score5_1_0, but wait when the other aircraft is about to water a started cell: follow it instead of starting another."""
    view = View(obs, candidates)
    if not any(view.drops[tuple(cell)] for cell in candidates) and any(view.drops[cell] for cell in view.taken):
        return None
    return VARIANTS["most+score5_1_0"](obs, candidates)


VARIANTS["wait"] = _wait
