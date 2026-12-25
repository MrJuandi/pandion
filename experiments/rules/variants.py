"""Rules under development. A variant is a name made of ranking terms, "most+dim": the candidate with the lowest tuple wins.

Every term reads the observation only. Ties always end in the downwind rank of the published rules. README.md lists the terms.
"""
from __future__ import annotations

from collections import Counter
from functools import cached_property, lru_cache
from math import hypot
import re

from pandion.policies import _downwind_rank, _is_burnable_fuel, _observed_burning, treated_counts

AROUND = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
WITHIN_TWO = tuple((dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if 0 < dr * dr + dc * dc <= 4)
CRUISE_M_S = 80.0


@lru_cache(maxsize=None)
def burnable(code: str) -> bool:
    return _is_burnable_fuel(code)


class View:
    """What the terms read, computed once per decision."""

    def __init__(self, obs: dict):
        self.obs, self.cells, self.fuel, self.size = obs, obs["fire"]["cells"], obs["fuel_model"], float(obs["cell_size_m"])
        self.rows, self.cols = len(self.cells), len(self.cells[0])
        self.height, self.wind = obs["elevation_m"], obs["midflame_wind_to_m_s"]
        self.drops = Counter(map(tuple, obs.get("known_burning_drops", [])))
        self.wet = treated_counts(obs)
        self._open: dict[tuple, tuple] = {}
        self._took: list[tuple] | None = None
        self._wind_bounds: dict[int, tuple[float, float]] = {}
        self._focus_gains: dict[int, tuple[float, tuple]] = {}
        self.taken = {(int(round(o["target_m"][1] / self.size)), int(round(o["target_m"][0] / self.size)))
                      for o in obs.get("fleet", []) if o["index"] != obs.get("aircraft_index", 0) and o["phase"] == "transit_to_drop"}

    @cached_property
    def burning(self) -> set[tuple]:
        return {(r, c) for r, row in enumerate(self.cells) for c, record in enumerate(row) if _observed_burning(record)}

    @cached_property
    def front(self) -> set[tuple]:
        return {cell for cell in self.burning if self.open(cell)}

    @cached_property
    def focus(self) -> dict[tuple, set]:
        """Front cells connected to each front cell, including itself."""
        foci: dict[tuple, set] = {}
        for start in sorted(self.front):
            if start in foci:
                continue
            group, queue = {start}, [start]
            while queue:
                r, c = queue.pop()
                for near in ((r + dr, c + dc) for dr, dc in AROUND):
                    if near in self.front and near not in group:
                        group.add(near)
                        queue.append(near)
            foci.update(dict.fromkeys(group, group))
        return foci

    @cached_property
    def wind_projection(self) -> dict[tuple, float]:
        east, north = self.wind
        return {(r, c): c * east + r * north for r, c in self.burning}

    def wind_bounds(self, group) -> tuple[float, float]:
        key = id(group)
        if key not in self._wind_bounds:
            along = [self.wind_projection[cell] for cell in group]
            self._wind_bounds[key] = (min(along), max(along))
        return self._wind_bounds[key]

    @cached_property
    def head(self) -> tuple[tuple, ...]:
        if not any(self.wind) or not self.burning:
            return ()
        _, foremost = self.wind_bounds(self.burning)
        return tuple(cell for cell, along in self.wind_projection.items() if along == foremost)

    @cached_property
    def completed_drops(self) -> int:
        return self.drops.total()

    def unburned(self, r: int, c: int) -> bool:
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        record = self.cells[r][c]
        return isinstance(record, dict) and record.get("fire_detected") is False and burnable(self.fuel[r][c])

    def open(self, cell: tuple) -> tuple:
        """Unburned neighbours the fire of this cell can still reach (diagonals need both orthogonal cells)."""
        if cell not in self._open:
            r, c = cell
            self._open[cell] = tuple(
                (dr, dc) for dr, dc in AROUND if self.unburned(r + dr, c + dc)
                and not (dr and dc and not (burnable(self.fuel[r + dr][c]) and burnable(self.fuel[r][c + dc]))))
        return self._open[cell]

    def heat(self, cell: tuple) -> int:
        return self.cells[cell[0]][cell[1]].get("thermal_byte") or 0

    def source(self, cell: tuple) -> tuple:
        """The burning cell a target belongs to: itself, or its brightest burning neighbour."""
        if cell in self.burning:
            return cell
        near = [(cell[0] + dr, cell[1] + dc) for dr, dc in AROUND if (cell[0] + dr, cell[1] + dc) in self.burning]
        return max(near, key=self.heat, default=cell)

    def flight_s(self, cell: tuple) -> float:
        x, y = self.obs["aircraft"]["position_m"]
        return hypot(cell[1] * self.size - x, cell[0] * self.size - y) / CRUISE_M_S

    def took(self) -> list[tuple]:
        """Brightness of each burning cell that has lit a neighbour, and the seconds it took."""
        if self._took is None:
            self._took = []
            for r, c in self.burning:
                start = self.cells[r][c]["arrival_time_s"]
                later = [self.cells[r + dr][c + dc]["arrival_time_s"] - start for dr, dc in AROUND
                         if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols and self.cells[r + dr][c + dc]["fire_detected"]
                         and self.cells[r + dr][c + dc]["arrival_time_s"] > start]
                if later:
                    self._took.append((self.heat((r, c)), min(later)))
        return self._took


def _drops(v, cell):
    return v.drops[cell] or v.wet.get(cell, 0)


def _heat(v, cell):
    return v.heat(v.source(cell))


def _open(v, cell):
    return len(v.open(v.source(cell)))


def _focus(v, cell):
    return v.focus.get(v.source(cell), ())


def _isolated(v, cell):
    r, c = v.source(cell)
    return sum((r + dr, c + dc) in v.burning for dr, dc in WITHIN_TWO)


def _rear(v, cell, group):
    """Wind position from 0 at the rear to 1 at the head of the given burning group."""
    source = v.source(cell)
    if source not in group:
        return 0.5
    rear, head = v.wind_bounds(group)
    return (v.wind_projection[source] - rear) / (head - rear) if head > rear else 0.5


def _far_head(v, cell):
    """Negative distance in cells to the nearest foremost burning cell."""
    r, c = v.source(cell)
    return -min((hypot(r - hr, c - hc) for hr, hc in v.head), default=0.0)


def _age(v, cell):
    r, c = v.source(cell)
    return v.obs["time_s"] - (v.cells[r][c]["arrival_time_s"] or 0.0)


def _push(v, cell):
    """Strongest push towards an open neighbour: wind along the step (m/s) plus ten times the slope."""
    r, c = source = v.source(cell)
    return max(((dc * v.wind[0] + dr * v.wind[1]) / hypot(dr, dc)
                + 10.0 * (v.height[r + dr][c + dc] - v.height[r][c]) / (hypot(dr, dc) * v.size) for dr, dc in v.open(source)), default=0.0)


def _exposure(v, cell):
    """How directly wind and slope push the fire of this cell towards fuel: cosine of the best open direction, from -1 to 1."""
    r, c = source = v.source(cell)
    north, south = v.height[min(r + 1, v.rows - 1)][c], v.height[max(r - 1, 0)][c]
    east, west = v.height[r][min(c + 1, v.cols - 1)], v.height[r][max(c - 1, 0)]
    px = v.wind[0] + 10.0 * (east - west) / (2 * v.size)
    py = v.wind[1] + 10.0 * (north - south) / (2 * v.size)
    norm = hypot(px, py)
    return max(((dc * px + dr * py) / (hypot(dr, dc) * norm) for dr, dc in v.open(source)), default=1.0) if norm else 1.0


def _potential(v, cell):
    """Unburned burnable cells within ten cells of the target, on the side the wind blows to."""
    r, c = v.source(cell)
    return sum(1 for dr in range(-10, 11) for dc in range(-10, 11)
               if dr * dr + dc * dc <= 100 and dc * v.wind[0] + dr * v.wind[1] >= 0 and v.unburned(r + dr, c + dc))


def _edges(v, cell):
    """Open paths of the fire that a drop on this cell would close if it held."""
    if cell in v.burning:
        return len(v.open(cell))
    r, c = cell
    return sum(1 for dr, dc in AROUND if (r + dr, c + dc) in v.burning and (-dr, -dc) in v.open((r + dr, c + dc)))


def _same_focus(v, cell):
    """Whether the other aircraft is flying to this focus."""
    return any(target in _focus(v, cell) for target in v.taken)


def _unproven(v, cell):
    """Whether a cell no brighter than this one has taken more drops and still burns."""
    n, heat = v.drops[cell], v.heat(cell)
    return any(m > n and other in v.front and v.heat(other) <= heat for other, m in v.drops.items() if other != cell)


def _need(v, cell):
    """Drops this cell still needs, learned in flight: one more than any cell no brighter than it has taken without going out."""
    source, heat = v.source(cell), _heat(v, cell)
    return 1 + max((n for other, n in v.drops.items() if other in v.front and v.heat(other) <= heat), default=0) - v.drops[source]


def _focus_gain(v, cell):
    """Rank foci by open spread edges per estimated remaining drop, including shared edges."""
    group = _focus(v, cell)
    if not group:
        return 0.0, cell
    key = id(group)
    if key not in v._focus_gains:
        edges = sum(len(v.open(other)) for other in group)
        drops = sum(_need(v, other) for other in group)
        v._focus_gains[key] = (-edges / drops, min(group))
    return v._focus_gains[key]


def _seconds_left(v, cell):
    """Seconds before this cell lights a neighbour, as long as the burning cell closest to it in brightness took; None without one."""
    if not v.took():
        return None
    heat = _heat(v, cell)
    return min(v.took(), key=lambda item: (abs(item[0] - heat), item[1]))[1] - _age(v, cell)


def _late(v, cell):
    """Whether the cell will have lit a neighbour before the aircraft arrives."""
    left = _seconds_left(v, cell)
    return left is not None and left < v.flight_s(cell)


def _left(v, cell, weight):
    left = _seconds_left(v, cell)
    return _heat(v, cell) + weight * ((left if left is not None else -_age(v, cell)) / 60)


def _learned_quit(v, cell, margin):
    """Whether a cell still burns with `margin` more drops than any cell that went out took."""
    out = max((n for other, n in v.drops.items() if other not in v.burning), default=0)
    return out > 0 and v.drops[cell] >= out + margin


def _score(v, cell, minute, age, exposure=0.0):
    """Brightness, plus `minute` levels per minute of flight, minus `age` levels per minute it has burned, plus `exposure` levels."""
    return _heat(v, cell) + minute * v.flight_s(cell) / 60 - age * _age(v, cell) / 60 + exposure * _exposure(v, cell)


TERMS = {
    "burning": lambda v, cell: cell not in v.burning,
    "started": lambda v, cell: not _drops(v, cell),
    "fresh": lambda v, cell: bool(_drops(v, cell)),
    "most": lambda v, cell: -v.drops[cell] if cell in v.burning else 0,
    "dim": _heat,
    "bright": lambda v, cell: -_heat(v, cell),
    "heatband": lambda v, cell: _heat(v, cell) // 10,
    "tooDim": lambda v, cell: _heat(v, cell) < 100,
    "near": View.flight_s,
    "young": _age,
    "old": lambda v, cell: -_age(v, cell),
    "small": lambda v, cell: len(_focus(v, cell)),
    "large": lambda v, cell: -len(_focus(v, cell)),
    "isolated": _isolated,
    "focusrear": lambda v, cell: _rear(v, cell, _focus(v, cell)),
    "firerear": lambda v, cell: _rear(v, cell, v.burning),
    "farhead": _far_head,
    "open": lambda v, cell: -_open(v, cell),
    "leftover": lambda v, cell: _open(v, cell) <= 2,
    "leastheat": lambda v, cell: _heat(v, cell) * _open(v, cell),
    "heatperopen": lambda v, cell: _heat(v, cell) / max(_open(v, cell), 1),
    "push": lambda v, cell: -_push(v, cell),
    "potential": lambda v, cell: -_potential(v, cell),
    "edges": lambda v, cell: -_edges(v, cell),
    "elsewhere": _same_focus,
    "together": lambda v, cell: not _same_focus(v, cell),
    "unproven": _unproven,
    "need": _need,
    "focusneed": lambda v, cell: sum(_need(v, other) for other in _focus(v, cell)),
    "focusgain": _focus_gain,
    "intime": _late,
}
# Terms with numbers in their name.
PATTERNS = {
    r"score([\d.]+)_([\d.]+)_([\d.]+)": _score,
    r"sparse(\d+)": lambda v, cell, weight: _score(v, cell, 0, 1) + weight * _isolated(v, cell),
    r"rear(\d+)": lambda v, cell, weight: _score(v, cell, 0, 1) + weight * _rear(v, cell, v.burning),
    r"calm(\d+)": lambda v, cell, weight: _heat(v, cell) + weight * _exposure(v, cell),
    r"plus(\d+)": lambda v, cell, bonus: _score(v, cell, 5, 1) - bonus * v.drops[cell],
    r"ahead(\d+)": lambda v, cell, bonus: _score(v, cell, 5, 1) - bonus * _open(v, cell),
    r"left(\d+)": _left,
    r"quit(\d+)": lambda v, cell, limit: cell in v.burning and v.drops[cell] >= limit,
    r"learnquit(\d+)": _learned_quit,
    r"pocket(\d+)": lambda v, cell, least: cell not in v.burning and _edges(v, cell) < least,
}


def term(name: str):
    """The function (view, cell) -> value of one term; lower goes first."""
    if name in TERMS:
        return TERMS[name]
    if early := re.fullmatch(r"early(\d+)_(.+)", name):
        drop_limit, part = int(early[1]), term(early[2])
        return lambda v, cell: part(v, cell) if v.completed_drops < drop_limit else 0
    for pattern, function in PATTERNS.items():
        if found := re.fullmatch(pattern, name):
            numbers = [float(n) for n in found.groups()]
            return lambda v, cell: function(v, cell, *numbers)
    raise ValueError(f"unknown term: {name}")


@lru_cache(maxsize=None)
def variant(name: str):
    """The rule of this name: (observation, candidates) -> target cell, or None to wait."""
    if name == "wait":
        return _wait
    terms = [term(part) for part in name.split("+")]

    def choose(obs: dict, candidates: list[list[int]]) -> list[int]:
        view = View(obs)
        return min(candidates, key=lambda cell: tuple(value(view, tuple(cell)) for value in terms) + _downwind_rank(obs, cell))

    return choose


def _wait(obs: dict, candidates: list[list[int]]) -> list[int] | None:
    """most+score5_1_0, but wait when it would start a cell while the other aircraft is about to water a started one."""
    view = View(obs)
    if not any(view.drops[tuple(cell)] for cell in candidates) and any(view.drops[cell] for cell in view.taken):
        return None
    return variant("most+score5_1_0")(obs, candidates)
