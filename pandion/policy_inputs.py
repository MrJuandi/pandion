"""Image-based policy inputs for geographic real-time observations (D-49).

Splits each controller observation into three tensors:

- ``rgb`` [3, rows*px, cols*px]: pre-fire Sentinel-2 base with the current
  burning/burned/treated state drawn over it (``imagery_composite``). Fire
  state reaches the policy only through this image.
- ``cells`` [C, rows, cols]: per-cell state known without the image:
  normalized elevation, elevation gradient (east, north), one-hot fuel family
  from the prior fuel map, treated cells, aircraft distance, and optionally the
  Rothermel head-fire rate of spread (ROS) under the current wind and moisture.
- ``vector`` [V]: quantities uniform over the grid: wind, station temperature
  and RH (with a validity flag), the six fuel moisture classes, aircraft water
  and phase, refill time remaining and elapsed time.
- ``actions`` [A, 1 + F] (optional, with ``action_features``): per parametric drop
  action, its flat target cell and F per-action features (``action_feature_array``).

Everything is computed from the observation dict; nothing reads simulator truth.
Fuel moisture is uniform in the current simulator; if it becomes per-cell it
belongs in ``cells``, not ``vector``.
"""
from __future__ import annotations

from math import atan2, degrees, hypot, log1p
from typing import Any

import numpy as np

from .environment import MOISTURE_KEYS
from .geographic_integrated import DEFAULT_CAPACITY_L
from .imagery_composite import compose_view, state_masks, thermal_view
from .action_features import (BURNING_FEATURE_NAMES, NUM_ACTION_FEATURES, NUM_TARGET_FEATURES, TARGET_STATE_NAMES,
                              ObservedFireBehavior, action_feature_array, target_feature_array, target_state_array)
from .parametric_actions import (MAX_BURNING_FRONTIER, MAX_FRONTIER, MAX_SLOTS, FrontierActionMapper,
                                 ParametricActionMapper, fire_slots)
from .policies import candidate_cells, drop_count_scale
from .team_model import alone

# Fuel families from Scott & Burgan (2005) code ranges and Anderson (1982) 1-13.
FUEL_FAMILIES = ("nonburnable", "grass", "grass_shrub", "shrub", "timber_understory", "timber_litter", "slash_blowdown")
ANDERSON_FAMILY = {1: 1, 2: 1, 3: 1, 4: 3, 5: 3, 6: 3, 7: 3, 8: 5, 9: 5, 10: 4, 11: 6, 12: 6, 13: 6}
ROS_SCALE_M_MIN = 100.0
GRADIENT_SCALE = 1.0  # tan(45°)
WIND_SCALE_M_S = 10.0
TEMPERATURE_SCALE_C = 50.0


def fuel_family(code: int) -> int:
    """Index into FUEL_FAMILIES for a Scott & Burgan or Anderson fuel code."""
    if code in ANDERSON_FAMILY:
        return ANDERSON_FAMILY[code]
    for low, high, family in ((101, 109, 1), (121, 124, 2), (141, 149, 3),
                              (161, 165, 4), (181, 189, 5), (201, 204, 6)):
        if low <= code <= high:
            return family
    return 0  # 0, 91-99 and unknown codes are nonburnable


def elevation_gradient(elevation: np.ndarray, cell_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference dz/dx (east) and dz/dy (north, rows increase north)."""
    rows, cols = elevation.shape
    gx = np.zeros_like(elevation)
    gy = np.zeros_like(elevation)
    if cols > 1:
        gx = np.gradient(elevation, cell_size_m, axis=1)
    if rows > 1:
        gy = np.gradient(elevation, cell_size_m, axis=0)
    return gx, gy


class GeographicInputTensorizer:
    """Builds (rgb, cells, vector) policy inputs for one geographic scenario."""

    BASE_CELL_CHANNELS = 3 + len(FUEL_FAMILIES) + 2
    NUM_VECTOR_FEATURES = 2 + 3 + len(MOISTURE_KEYS) + 4

    FIRE_CHANNELS = 3  # burning, burned, time since front arrival (ablation without image)
    FLEET_CHANNELS = 2  # distance to the nearest other aircraft, other aircraft drop targets
    FLEET_VECTOR = 3  # share of other aircraft idle, their mean water, min time until one is free

    def __init__(self, scenario: dict, base_image: np.ndarray | None, *, include_ros: bool = False,
                 explicit_fire: bool = False, include_thermal: bool = False,
                 focus_slots: bool = False, fleet_features: bool = False,
                 action_features: bool = False, drop_distances: Any = (0,),
                 measured_intensity: bool = False, learned_speed: Any = None, learned_hold: Any = None,
                 learned_burn: Any = None, frontier: bool = False,
                 blind_team: bool = False, aircraft_number: bool = False, target_state: bool = False) -> None:
        """``base_image=None`` with ``explicit_fire=True`` is the no-image ablation:
        fire state enters as per-cell channels and ``extract`` returns (cells, vector).
        ``blind_team`` gives every input the value it has without other aircraft; ``aircraft_number``
        ends the vector with the index of the aircraft that decides (``team_model``).
        ``target_state`` ends each action's features with ``TARGET_STATE_NAMES``."""
        grid = scenario["grid"]
        self.rows, self.cols = int(grid["rows"]), int(grid["cols"])
        self.cell_size_m = float(grid["cell_size_m"])
        fire = scenario.get("fire", scenario)
        self.horizon_s = float(fire.get("horizon_s", scenario.get("horizon_s", 3600.0)))
        self.capacity_l = float(scenario.get("aircraft", {}).get("tank_capacity_l", DEFAULT_CAPACITY_L))
        burning_enabled = scenario.get("water_model", {}).get("burning_cells", False)
        self.frontier_ceiling = MAX_BURNING_FRONTIER if burning_enabled else MAX_FRONTIER
        if base_image is None and not explicit_fire:
            raise ValueError("without a base image, fire state must enter as explicit channels")
        self.px_per_cell = 0
        if base_image is not None:
            if base_image.ndim != 3 or base_image.shape[2] != 3 or base_image.dtype != np.uint8:
                raise ValueError("base image must be uint8 [H, W, 3]")
            if base_image.shape[0] % self.rows or base_image.shape[1] % self.cols:
                raise ValueError("base image size must be a multiple of the grid")
            self.px_per_cell = base_image.shape[0] // self.rows
            if base_image.shape[:2] != (self.rows * self.px_per_cell, self.cols * self.px_per_cell):
                raise ValueError("base image must use the same pixels per cell on both axes")
        self.base_image = base_image
        if include_ros and learned_speed:
            raise ValueError("include_ros and learned_speed both fill the spread channel")
        self.include_ros = include_ros
        self.learned_speed = learned_speed
        self.learned_hold = learned_hold
        self.learned_burn = learned_burn
        self.arrival_outputs = 0
        if learned_burn:
            from .learned_burn import load_net
            self.arrival_outputs = len(load_net(str(learned_burn))[3])  # 1: burn map only (D-100); more: arrival (D-102)
        self.cruise_speed = float((scenario.get("aircraft") or {}).get("cruise_speed_m_s", 80.0))
        self.measured_intensity = measured_intensity
        self.explicit_fire = explicit_fire
        if include_thermal and base_image is None:
            raise ValueError("the thermal band is part of the image input; it needs a base image")
        self.include_thermal = include_thermal
        self.image_channels = 4 if include_thermal else 3
        self.focus_slots = focus_slots
        self.fleet_features = fleet_features
        self.blind_team, self.aircraft_number = blind_team, aircraft_number
        if action_features and not focus_slots:
            raise ValueError("action features belong to parametric actions (focus_slots)")
        if target_state and not action_features:
            raise ValueError("target state columns are action features")
        self.action_features = action_features
        self.target_state = target_state
        self.num_action_features = 0
        if action_features:
            self.num_action_features = NUM_ACTION_FEATURES
            if measured_intensity:
                self.num_action_features = NUM_TARGET_FEATURES + (4 if learned_hold else 0) + (2 if self.arrival_outputs > 1 else 0)
            if burning_enabled:
                self.num_action_features += len(BURNING_FEATURE_NAMES)
            if target_state:
                self.num_action_features += len(TARGET_STATE_NAMES)
            self._action_mapper = (FrontierActionMapper(self.cell_size_m, ceiling=self.frontier_ceiling)
                                   if frontier  # D-104
                                   else ParametricActionMapper(self.cell_size_m, drop_distances))
            self._behavior = None if measured_intensity else ObservedFireBehavior()
        self.num_vector_features = self.NUM_VECTOR_FEATURES + (self.FLEET_VECTOR if fleet_features else 0) + int(aircraft_number)
        self.num_cell_channels = (self.BASE_CELL_CHANNELS + (1 if include_ros or learned_speed else 0) + (1 if learned_burn else 0)
                                  + (1 if self.arrival_outputs > 1 else 0) + int(burning_enabled)
                                  + (self.FLEET_CHANNELS if fleet_features else 0)
                                  + (self.FIRE_CHANNELS if explicit_fire else 0)
                                  + (MAX_SLOTS if focus_slots else 0))
        self._static: np.ndarray | None = None
        self._ros_cache: dict[tuple, np.ndarray] = {}
        self._diagonal_m = hypot(self.rows * self.cell_size_m, self.cols * self.cell_size_m)
        anchors_y, anchors_x = np.meshgrid(np.arange(self.rows) * self.cell_size_m,
                                           np.arange(self.cols) * self.cell_size_m, indexing="ij")
        self._anchors = (anchors_x, anchors_y)

    def _static_channels(self, observation: dict) -> np.ndarray:
        if self._static is None:
            elevation = np.asarray(observation["elevation_m"], dtype=np.float64)
            fuel = np.asarray([[int(v) for v in row] for row in observation["fuel_model"]])
            if elevation.shape != (self.rows, self.cols) or fuel.shape != (self.rows, self.cols):
                raise ValueError("observation grid disagrees with scenario")
            span = max(float(elevation.max() - elevation.min()), 1.0)
            gx, gy = elevation_gradient(elevation, self.cell_size_m)
            families = np.vectorize(fuel_family)(fuel)
            channels = [(elevation - elevation.min()) / span,
                        np.clip(gx / GRADIENT_SCALE, -1.0, 1.0),
                        np.clip(gy / GRADIENT_SCALE, -1.0, 1.0)]
            channels += [(families == k).astype(np.float64) for k in range(len(FUEL_FAMILIES))]
            self._static = np.stack(channels).astype(np.float32)
        return self._static

    def ros_channel(self, observation: dict) -> np.ndarray:
        """Normalized head-fire ROS per cell: log1p(ros) / log1p(100 m/min)."""
        moisture = observation.get("fuel_moisture")
        if moisture is None:
            raise ValueError("ROS channel needs fuel_moisture in the observation")
        wind = tuple(float(v) for v in observation["midflame_wind_to_m_s"])
        moisture_values = tuple(float(moisture[k]) for k in MOISTURE_KEYS)
        key = (wind, moisture_values)
        if key not in self._ros_cache:
            from pyretechnics import fuel_models, surface_fire

            elevation = np.asarray(observation["elevation_m"], dtype=np.float64)
            gx, gy = elevation_gradient(elevation, self.cell_size_m)
            upwind = degrees(atan2(-wind[0], -wind[1])) % 360 if wind != (0.0, 0.0) else 0.0
            wind_m_min = hypot(*wind) * 60.0
            base: dict[int, Any] = {}
            out = np.zeros((self.rows, self.cols), dtype=np.float32)
            for r, line in enumerate(observation["fuel_model"]):
                for c, value in enumerate(line):
                    code = int(value)
                    if code == 0:
                        continue
                    if code not in base:
                        model = fuel_models.moisturize(fuel_models.get_fuel_model(code), moisture_values)
                        base[code] = (surface_fire.calc_surface_fire_behavior_no_wind_no_slope(model)
                                      if model.get("burnable", True) else None)
                    if base[code] is None:
                        continue
                    slope = hypot(gx[r, c], gy[r, c])
                    aspect = degrees(atan2(-gx[r, c], -gy[r, c])) % 360 if slope > 0 else 0.0
                    ros = float(surface_fire.calc_surface_fire_behavior_max(
                        base[code], wind_m_min, upwind, slope, aspect)["max_spread_rate"])
                    out[r, c] = min(log1p(max(ros, 0.0)) / log1p(ROS_SCALE_M_MIN), 1.0)
            self._ros_cache[key] = out
        return self._ros_cache[key]

    def learned_channel(self, observation: dict) -> np.ndarray:
        """Like ``ros_channel`` but with the head speed learned from observed arrivals (D-92)."""
        from .learned_spread import cached_head_speed

        wind = tuple(float(v) for v in observation["midflame_wind_to_m_s"])
        key = (wind, tuple(float(observation["fuel_moisture"][k]) for k in MOISTURE_KEYS))
        if key not in self._ros_cache:
            ros = cached_head_speed(observation, self.learned_speed) * 60.0  # m/min
            self._ros_cache[key] = np.minimum(np.log1p(ros) / log1p(ROS_SCALE_M_MIN), 1.0).astype(np.float32)
        return self._ros_cache[key]

    def _state_key(self, observation: dict) -> str:
        """Fire label every input draws. With the measured sensor or water on burning cells it is the
        camera's, which does not tell whether water holds the front (D-95)."""
        return ("visible_state" if self.measured_intensity or observation.get("water_on_burning", False)
                else "fire_state")

    def fire_channels(self, observation: dict) -> np.ndarray:
        """Explicit [3, H, W] burning, burned and time-since-arrival / horizon."""
        state_key = self._state_key(observation)
        out = np.zeros((self.FIRE_CHANNELS, self.rows, self.cols), dtype=np.float32)
        now = float(observation.get("time_s", 0.0))
        for r, line in enumerate(observation["fire"]["cells"]):
            for c, cell in enumerate(line):
                state = cell[state_key]
                out[0, r, c] = state == "burning"
                out[1, r, c] = state == "burned"
                if cell.get("arrival_time_s") is not None:
                    out[2, r, c] = min(max(now - float(cell["arrival_time_s"]), 0.0) / max(self.horizon_s, 1.0), 1.0)
        return out

    def extract(self, observation: dict) -> tuple[np.ndarray, ...]:
        """Return (rgb [3, H*px, W*px], cells [C, H, W], vector [V]) as float32 arrays,
        or (cells, vector) when there is no base image (explicit-fire ablation)."""
        return self._extract_arrays(observation, byte_image=False)

    def extract_arrays(self, observation: dict) -> tuple[np.ndarray, ...]:
        """Return NumPy policy arrays ready for tensor conversion.

        Image channels remain exact uint8 RGB (and thermal, when enabled);
        cells and vector are float32. Shapes match ``extract`` without batching.
        """
        return self._extract_arrays(observation, byte_image=True)

    def _extract_arrays(self, observation: dict, *, byte_image: bool) -> tuple[np.ndarray, ...]:
        """Build policy arrays, optionally retaining image channels as exact bytes."""
        if observation.get("observation_mode") != "realtime":
            raise ValueError("image inputs require real-time observations (D-49)")
        if self.blind_team:
            observation = alone(observation)
        burning_enabled = observation.get("water_on_burning", False)
        rgb = None
        if self.base_image is not None:
            state_key = self._state_key(observation)
            masks = (state_masks(observation, state_key)
                     if self.include_thermal or state_key == "visible_state" else None)
            view = compose_view(self.base_image, observation, self.px_per_cell, masks=masks)
            rgb = np.moveaxis(view, -1, 0)
            if self.include_thermal:
                heat = thermal_view(observation, self.px_per_cell, self.cell_size_m, masks=masks,
                                    measured=self.measured_intensity, state_key=state_key)
                thermal_bytes = np.rint(heat * 255.0).astype(np.uint8)
                rgb = np.concatenate([rgb, thermal_bytes[None]])
            if not byte_image:
                rgb = rgb.astype(np.float32) / 255.0

        treated = np.zeros((self.rows, self.cols), dtype=np.float32)
        limit = drop_count_scale(observation)
        for r, c in observation.get("known_treated_cells", []):  # one entry per stacked drop (D-76)
            treated[r, c] = min(treated[r, c] + 1.0 / limit, 1.0)
        aircraft = observation["aircraft"]
        ax, ay = (float(v) for v in aircraft.get("position_m", [0.0, 0.0]))
        distance = np.hypot(self._anchors[0] - ax, self._anchors[1] - ay) / self._diagonal_m
        dynamic = [treated, np.clip(distance, 0.0, 1.5).astype(np.float32)]
        if self.include_ros:
            dynamic.append(self.ros_channel(observation))
        elif self.learned_speed:
            dynamic.append(self.learned_channel(observation))
        arrival = None
        if self.learned_burn:
            from .learned_burn import burn_outputs
            probs, minutes = burn_outputs(observation, self.horizon_s, self.learned_burn)
            dynamic.append(probs[-1])
            if self.arrival_outputs > 1:
                dynamic.append(probs[int(np.argmin(np.abs(minutes - 10.0)))])  # reached within ten minutes (D-102)
                arrival = (probs, minutes, self.cruise_speed)
        if self.fleet_features:
            dynamic.extend(self.fleet_channels(observation))
        if burning_enabled:
            direct = np.zeros_like(treated)
            for r, c in observation.get("known_burning_drops", []):
                direct[r, c] += 1
            dynamic.append(np.minimum(direct / limit, 1.0))
        parts = [self._static_channels(observation), np.stack(dynamic)]
        if self.explicit_fire:
            parts.append(self.fire_channels(observation))
        if self.focus_slots:
            # Last channels: masks of the parametric-action focus slots (D-61).
            candidates = candidate_cells(observation)
            slots = np.zeros((MAX_SLOTS, self.rows, self.cols), dtype=np.float32)
            for k, cluster in enumerate(fire_slots(observation, candidates=candidates)):
                slots[k][tuple(zip(*cluster))] = 1.0
            parts.append(slots)
        cells = np.concatenate(parts).astype(np.float32)

        wind = observation.get("midflame_wind_to_m_s", [0.0, 0.0])
        station = (observation.get("environment_weather") or {}).get("station_weather") or {}
        temperature, humidity = station.get("air_temperature_c"), station.get("relative_humidity_pct")
        weather_known = temperature is not None and humidity is not None
        moisture = observation.get("fuel_moisture") or {}
        vector = [float(wind[0]) / WIND_SCALE_M_S, float(wind[1]) / WIND_SCALE_M_S,
                  float(temperature) / TEMPERATURE_SCALE_C if weather_known else 0.0,
                  float(humidity) / 100.0 if weather_known else 0.0,
                  1.0 if weather_known else 0.0]
        vector += [min(float(moisture.get(k, 0.0)), 3.0) for k in MOISTURE_KEYS]
        vector += [float(aircraft.get("water_l", 0.0)) / self.capacity_l,
                   1.0 if aircraft.get("phase", "idle") == "idle" else 0.0,
                   min(float(aircraft.get("refill_remaining_s", 0.0)) / max(self.horizon_s, 1.0), 1.0),
                   min(float(observation.get("time_s", 0.0)) / max(self.horizon_s, 1.0), 1.0)]
        vector_array = np.asarray(vector, dtype=np.float32)
        if self.fleet_features:
            vector_array = np.concatenate([vector_array, self.fleet_vector(observation)]).astype(np.float32)
        if self.aircraft_number:
            vector_array = np.append(vector_array, np.float32(observation.get("aircraft_index", 0)))
        arrays = [cells, vector_array] if rgb is None else [rgb, cells, vector_array]
        if self.action_features:
            details = self._action_mapper.target_details(observation, candidates)  # action features need focus_slots
            features = (target_feature_array(observation, self._action_mapper, fuel_family, self.learned_hold,
                                             self.horizon_s, arrival, details) if self.measured_intensity
                        else action_feature_array(observation, self._action_mapper, self._behavior, details))
            if self.target_state:
                features = np.concatenate([features, target_state_array(observation, self._action_mapper, details)], axis=1)
            arrays.append(features)
        return tuple(arrays)

    def _others(self, observation: dict) -> list[dict]:
        ego = observation.get("aircraft_index", 0)
        return [a for a in observation.get("fleet", []) if a["index"] != ego]

    def fleet_channels(self, observation: dict) -> list[np.ndarray]:
        """Distance to the nearest other aircraft (1.5 when none) and their drop-target cells."""
        distance = np.full((self.rows, self.cols), 1.5, dtype=np.float32)
        targets = np.zeros((self.rows, self.cols), dtype=np.float32)
        for other in self._others(observation):
            ox, oy = other["position_m"]
            d = np.hypot(self._anchors[0] - ox, self._anchors[1] - oy) / self._diagonal_m
            distance = np.minimum(distance, np.clip(d, 0.0, 1.5).astype(np.float32))
            if other.get("phase") == "transit_to_drop" and other.get("target_m") is not None:
                c = int(round(other["target_m"][0] / self.cell_size_m))
                r = int(round(other["target_m"][1] / self.cell_size_m))
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    targets[r, c] = 1.0
        return [distance, targets]

    def fleet_vector(self, observation: dict) -> np.ndarray:
        others = self._others(observation)
        if not others:
            return np.zeros(self.FLEET_VECTOR, dtype=np.float32)
        idle = sum(a["phase"] == "idle" for a in others) / len(others)
        water = sum(float(a["water_l"]) for a in others) / len(others) / self.capacity_l
        free = min(float(a["busy_remaining_s"]) for a in others) / max(self.horizon_s, 1.0)
        return np.asarray([idle, water, min(free, 1.0)], dtype=np.float32)

    def to_torch(self, observation: dict, device: Any = None) -> tuple[Any, ...]:
        """Batched tensors matching ``extract`` with a leading batch dimension of 1.

        The RGB view is returned as exact uint8 (the composite is uint8), a quarter
        of the float32 memory in stored rollouts; ``ImageActorCritic`` rescales it.
        """
        import torch

        arrays = self.extract_arrays(observation)
        return tuple(torch.from_numpy(a).unsqueeze(0).to(device) for a in arrays)
