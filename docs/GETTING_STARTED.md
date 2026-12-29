# Getting started

From a clean clone to your own rule flying against a simulated fire. Words you do not know are in the [glossary](GLOSSARY.md).

You need Git, **Python 3.12**, a C compiler and a browser with WebGL. Step 1 also works with later versions of Python and without a compiler; the simulator does not, because the NumPy and SciPy versions it needs were never packaged for them. Nothing here downloads maps or needs a graphics card. Every command below was run in order, in a new clone and a new environment, on 2026-12-24 (Apple M3 Pro, busy with other work). Your times will differ; the hectares should not.

| Step | Extra packages | Time measured |
|---|---|---|
| [1. First replay](#1-first-replay) | None | 1 s |
| [2. Install the simulator](#2-install-the-simulator) | Downloads NumPy, Pyretechnics and what they need (284 MB on disk) | 2 min the first time |
| [3. Compare two rules](#3-compare-two-rules) | Those of step 2 | 10 s |
| [4. Read the result](#4-read-the-result) | None | — |
| [5. Write your own rule](#5-write-your-own-rule) | Those of step 2 | 3 s |
| [6. Run the tests](#6-run-the-tests) | Those of step 2; PyTorch for all of them (981 MB on disk in total) | 1 min; 3 to 4 min with PyTorch, plus 1 min to install it |

## 1. First replay

```sh
git clone https://github.com/MrJuandi/pandion.git
cd pandion
mkdir -p runs
python3.12 -m pandion.integrated examples/synthetic_integrated.json --policy heuristic --output runs/first.json
python3.12 -m pandion.viewer runs/first.json --output runs/first.html
```

```text
Generated Pandion 3D viewer at: runs/first.html
```

Open `runs/first.html` in a browser and press the play button. You see a small invented fire and one aircraft that flies, drops, refills and returns. The page works without a connection. To rebuild it, pass `runs/first.json` to the viewer command. `runs/` is ignored by Git, so you can delete anything in it.

This first example is a separate, simpler simulator. The next steps use the one behind the results in the [README](../README.md).

## 2. Install the simulator

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[standard]"
```

`standard` brings [Pyretechnics](https://github.com/pyregence/pyretechnics), the fire-spread library. It is published only as source, so `pip` compiles it: on macOS run `xcode-select --install` first, and on Debian or Ubuntu `sudo apt install build-essential python3.12-dev`. Windows has not been tried. PyTorch is only needed for the networks.

## 3. Compare two rules

The scenarios behind the results use real maps and are not published yet. This command makes invented maps with the same file format:

```sh
.venv/bin/python -m pandion.geographic_family --synthetic --output-dir runs/synthetic-family
```

```text
Wrote manifest -> runs/synthetic-family/manifest.json
Generated 24 geographic scenarios across splits:
  Development: 8 scenarios
  Validation:  8 scenarios
  Reserved:    8 scenarios
```

The names contain real Copernicus codes such as `emsr578`, but every map here is invented: random vegetation on flat ground. Fly two rules on the same fire. `heuristic` drops where the wind pushes the fire. `hold_aware_heuristic` also knows which flames water can stop.

```sh
.venv/bin/python -m pandion.geographic_integrated runs/synthetic-family/development/geographic-dev-emsr578-06.json --policy heuristic --output runs/downwind.json
.venv/bin/python -m pandion.geographic_integrated runs/synthetic-family/development/geographic-dev-emsr578-06.json --policy hold_aware_heuristic --output runs/hold-aware.json
.venv/bin/python -m pandion.viewer runs/downwind.json runs/hold-aware.json --output runs/compare.html
```

```text
Policy: heuristic
Initial Burned Area: 21.0 ha
Final Burned Area:   33.0 ha (+12.0 ha)
Drops: 14 | Refills: 13 | Water: 85918 L

Policy: hold_aware_heuristic
Initial Burned Area: 21.0 ha
Final Burned Area:   27.0 ha (+6.0 ha)
Drops: 14 | Refills: 13 | Water: 85918 L
```

To fly four simple controllers, and no aircraft at all, on one scenario (the fair rule of the README is `--policy blind_hold_aware_heuristic` in the command above):

```sh
.venv/bin/python -m pandion.geographic_benchmark runs/synthetic-family/development/geographic-dev-emsr578-06.json --output runs/benchmark.json
```

```text
Policy                   Burned (ha)    Saved (ha)   Drops    Flight (km)
------------------------------------------------------------------------
no_intervention          40.00          0.00         0        0.0
random_valid_mean        35.60          4.40         14       87.2
heuristic                33.00          7.00         14       93.2
containment_heuristic    27.00          13.00        14       93.8
hold_aware_heuristic     27.00          13.00        14       88.5
```

## 4. Read the result

- **Lower is better.** The result is the area burned after one hour. One cell is one hectare. This fire starts with 21 ha burned and reaches 40 ha if nobody acts.
- **Compare on the same fire.** Here the second rule burns 6 ha less than the first with the same number of drops. The place of each drop makes the difference, not the amount of water.
- **One fire proves nothing.** In numbers 00 and 02 of this family neither rule saves anything, and in 00 the fire does not grow at all. The project compares averages over hundreds of scenarios, with intervals ([EVALUATION.md](EVALUATION.md)).
- **These are not the conditions of the README.** One aircraft flies here, water cannot fall on burning cells and a cell takes three drops at most. The main configuration has two aircraft and lifts both limits; [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md#water_model) says which fields do that.

In `runs/compare.html`, **Comparison** shows both flights and says how much less area the better rule burned. The maps are side by side on desktop and stacked on phones. Open **Map key** to read the colors and use **Jump to drop** to see a water release. The aircraft panel shows the latest order for the selected aircraft. **First spread** is the first time a new cell burns after the start. **Details** lists the recorded decisions. Open **Conditions** to see the wind reported to the aircraft. It is 2.8 m/s towards the north in these invented scenarios.

[SCENARIO_FORMAT.md](SCENARIO_FORMAT.md#replay) explains every field of the replay files.

## 5. Write your own rule

A rule is a function that receives an observation and returns an order. Save this as `runs/my_rule.py`:

```python
import json
from math import dist

from pandion.geographic_integrated import geographic_episode
from pandion.policies import candidate_cells


def score(target, observation):
    """Lower is better: the cell nearest to the aircraft."""
    return dist(target, observation["aircraft"]["position_m"])


def my_rule(observation):
    aircraft = observation["aircraft"]
    if aircraft["water_l"] < aircraft["capacity_l"]:
        return {"type": "RETURN_TO_REFILL"}
    size = observation["cell_size_m"]
    targets = [[col * size, row * size] for row, col in candidate_cells(observation)]
    if not targets:
        return {"type": "HOLD"}
    return {"type": "DROP", "target_m": min(targets, key=lambda target: score(target, observation))}


with open("runs/synthetic-family/development/geographic-dev-emsr578-06.json") as source:
    scenario = json.load(source)
episode = geographic_episode(scenario, "my_rule")
observation, area_ha, drops = next(episode)
while True:
    try:
        observation, area_ha, drops = episode.send(my_rule(observation))
    except StopIteration as finished:
        replay = finished.value
        break
with open("runs/my-rule.json", "w") as output:
    json.dump(replay, output)
print(replay["outcomes"]["final_burned_ha"], "ha with", replay["aircraft_metrics"]["drops_count"], "drops")
```

```sh
.venv/bin/python runs/my_rule.py
.venv/bin/python -m pandion.viewer runs/my-rule.json runs/downwind.json --output runs/my-rule.html
```

```text
40.0 ha with 15 drops
```

That is as bad as sending no aircraft. The water is south-west of the fire and the wind blows north, so the nearest cells are the ones the fire was not going to reach. Replace the last line of `score` to choose the cell farthest downwind:

```python
    east, north = observation["midflame_wind_to_m_s"]
    return -(target[0] * east + target[1] * north)
```

Run the same two commands again:

```text
33.0 ha with 14 drops
```

`candidate_cells` lists the cells where a drop is allowed now. Read only `observation` in your rule: it holds what a controller may know. The scenario and the replay also hold things it must not know ([what is seen and what is hidden](SCENARIO_FORMAT.md#what-a-controller-sees)).

## 6. Run the tests

```sh
.venv/bin/python -m unittest discover -s tests
```

```text
Ran 617 tests in 42.902s

OK (skipped=99)
```

Most skips in this example are for tests that need PyTorch. Tests that need downloaded source files also skip when those files are absent. To run with PyTorch (the count grows as tests are added):

```sh
.venv/bin/python -m pip install -e ".[standard,rl]"
.venv/bin/python -m unittest discover -s tests
```

```text
Ran 648 tests in 177.495s

OK (skipped=4)
```

## Where to go next

The [index of documents](README.md) gives a reading order for understanding the project, repeating the results or changing the code.
