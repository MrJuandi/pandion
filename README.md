# Pandion

[![Tests](https://github.com/MrJuandi/pandion/actions/workflows/tests.yml/badge.svg)](https://github.com/MrJuandi/pandion/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-RL-EE4C2C?logo=pytorch&logoColor=white)

**Where should the next drop go?** Pandion is a research simulator for wildfire response. A reinforcement-learning policy decides where and when water-dropping aircraft act, and is evaluated against transparent rules that receive the same observation. In the reported experiments that observation is an idealised real-time sensor: the whole grid's current fire state and the current weather interval, with no delay or noise (D-49, D-85; each D-number is an entry of the [decision record](docs/DECISIONS.md)).

![The same fire under the learned policy, a written rule with the same observation and no aircraft](docs/assets/three-controllers.gif)

*One illustrative held-out episode (Plasencia, Spain; two aircraft, one hour). The learned policy is the first of the three trained networks of the main configuration (141 ha; the written rule 152 ha, no aircraft 336 ha). The second network only ties the rule on this fire, and this is not the average result: see [Results](#results). Contains modified Copernicus Sentinel data 2025 and Copernicus EMS products. Wind and ignitions are synthetic.*

**Status:** early research prototype. Physical validation is out of scope (D-109), the water-effect rule is provisional, and this is not an operational decision tool.

## Research question

Can a learned policy choose where and when to deploy firefighting resources more effectively than transparent baselines when all controllers receive the same observation? The results below use perfect, instantaneous observation; delayed and partial observation exist in the code (`observation_mode="scheduled"`) but are not part of the reported results.

## Results

**Main configuration (D-107).** Final burned area on 312 scenarios from two Copernicus activations the policy never saw: EMSR837, nine separate burnt areas in six provinces, and EMSR590, one area. An activation is one request to the Copernicus emergency mapping service; it can cover several separate fires. Two aircraft, mean of three training seeds. The networks trained on 928 scenarios from 24 other Spanish activations (29 mapped areas) and chose their weights on 128 scenarios from 4 more. They see a thermal image, terrain, fuel and weather, plus maps of fire speed, water effect and arrival learned from watching simulated fires. The spread formula is never an input, but the brightness of the thermal image is computed from the simulator's own fire intensity. The rules read that brightness too. Paired difference, policy − rule, in hectares; lower is better.

| Rule | Rule burns | Policy (35.02 ha) − rule | 95 % by mapped area | 95 % by scenario |
|---|---|---|---|---|
| Fair rule: same observation, without the learned maps; any target | 38.68 | **−3.66** | [−5.38, −2.21] | [−4.46, −2.97] |
| Fair rule, burning cells only (direct attack) | 35.35 | −0.33 | [−0.68, −0.01] | [−0.66, +0.06] |
| Hold-aware rule, burning cells only (knows the water limits) | 35.51 | −0.49 | [−0.78, −0.23] | [−0.88, −0.07] |
| Finishing rule (D-131, written later): burning cells only, a started cell before a new one | 35.31 | −0.29 | [−0.77, +0.06] | |
| Downwind heuristic | 39.70 | −4.68 | [−7.09, −2.57] | [−5.74, −3.72] |
| No aircraft | 46.13 | −11.11 | [−17.23, −5.87] | [−13.43, −9.13] |

The interval by scenario treats the ignition variants of one base configuration as independent. Grouped by base configuration, the intervals are [−4.73, −2.73] for the fair rule, [−0.67, +0.03] for direct attack and [−0.89, −0.08] for the hold-aware rule. No conclusion changes.

The policy clearly beats the fair rule, but **most of that margin is a weakness of the rule**: it ranks burning and unburned cells together by brightness, and 70 % of its drops go ahead of the fire. Told to take burning cells first, with nothing else changed, it burns 35.45 ha and the policy is 0.42 ha better ([−0.72, −0.15] by mapped area, [−0.75, −0.05] by scenario). That variant was written after seeing these results ([audit](docs/EVALUATION.md#audit-of-the-simulator-and-the-training-d-128-2026-12-24)). Part of the rest may come from the learned maps, which the rule does not have; this has not been measured with D-107. Against **direct attack alone, the simplest strong rule, it is only about as good**: a third of a hectare better on average, tied in 189 of 312 scenarios, with an interval that includes zero when scenarios or training seeds are resampled too. In this configuration water may fall on burning cells, with no cap on drops per cell, and a cell that is put out never rekindles, which **favours direct attack**. Limits of this table: two unseen activations, both used in earlier comparisons of this project (EMSR590 also chose the weights of earlier policies); three seeds; simulator only. Two more, found in the same audit: the simulated fire runs too fast on slopes, which makes every area here about 3 % too large and leaves the differences as they are; and one of the ten areas, EMSR837 AOI17, is almost one fire repeated 32 times, without which the margins are −3.05 against the fair rule and −0.42 against direct attack. [REPRODUCING.md](docs/REPRODUCING.md) gives the commands; the weights and scenarios they need are not published yet.

**The networks are not shown to beat a simple rule.** The finishing rule was designed later, on half of the training fires, and chosen among six on the other half; it was frozen before it flew over the selection and the unseen fires (D-131). It goes first to the burning cell that has taken most drops and is still alight, and among equals to the one that is weak and has burned longest. On average the networks are not shown to beat it on any set of fires: −0.29 ha on the unseen ones, −0.64 [−1.48, +0.20] on the fires that chose their weights and −0.19 [−0.58, +0.20] on their own training fires ([table](docs/EVALUATION.md#the-networks-against-the-best-written-rule-d-131-2026-12-25)). What this project shows so far is that a network can learn, without being told, to attack much like a good written rule. On average it is not shown to be better: on the unseen fires the 95 % interval runs from 0.8 ha better to 0.1 ha worse.

**Reserved test, opened once.** Two more fires, in France (EMSR592) and Italy (EMSR600), 24 scenarios, were kept until the end and flown once, with a [criterion written before](docs/RESERVED_TEST.md). Same networks and conditions.

| Rule | Rule burns | Policy (3.56 ha) − rule | 99 % upper limit | Better / equal / worse |
|---|---|---|---|---|
| Fair rule: same observation, without the learned maps; any target | 5.25 | **−1.69** | −0.50 | 12 / 12 / 0 |
| Fair rule, burning cells only (direct attack) | 3.50 | +0.06 | +0.15 | 0 / 21 / 3 |
| Hold-aware rule, burning cells only | 3.54 | +0.01 | +0.04 | 1 / 21 / 2 |
| Downwind heuristic | 5.21 | −1.65 | −0.58 | 12 / 12 / 0 |
| No aircraft | 10.58 | −7.03 | −2.25 | 23 / 1 / 0 |

The criterion was met: the policy burned less than the fair rule in both fires. It is not worse than direct attack alone by more than 1 ha, and not better either. **These fires were easy:** direct attack stopped 22 of the 24 with no growth, so the test says little about how the two compare on difficult fires.

### Earlier configurations

Water only ahead of the fire, at most three drops per cell. These numbers are not comparable with the table above.

- **With the spread formula as an input (D-85),** on the 288 scenarios of EMSR837, three seeds: −3.09 ha against the downwind heuristic (95 % by scenario [−4.52, −1.88], by mapped area [−6.24, −0.80]) and a tie with the hold-aware rule (−0.03 [−0.44, +0.35]). Without branched advantages (D-84): −1.03 [−1.62, −0.53] and +2.02 [+1.04, +3.28].
- **Without the formula, any cell of the front (D-104),** one seed, development scenarios only: 77.45 against 79.52 ha for the fair rule on selection (−2.06 [−3.93, −0.70]) and 47.03 against 49.01 on training (−1.98 [−2.81, −1.16]). Its weights and flight records were lost, so these figures [cannot be recomputed](docs/EVALUATION.md#runs-that-no-longer-exist).

[EVALUATION.md](docs/EVALUATION.md) has the full tables, with the D-107 figures on development scenarios; [EVALUATION_HISTORY.md](docs/EVALUATION_HISTORY.md) keeps what came before, including what did not work.

## What is built

- **Simulator:** surface-fire spread from standard fuel models, and a CL-415 reference aircraft that travels, drops, returns and refills.
- **Real geography:** scenarios from Copernicus EMS activations, with sourced elevation, land cover and pre-fire Sentinel-2 imagery, recorded with provenance and hashes.
- **Policies:** a PPO training pipeline and transparent references (downwind, containment and hold-aware rules).
- **3D workspace:** an offline viewer to replay and compare episodes.

![3D replay of a simulated fire on the real terrain near Plasencia](docs/assets/viewer-3d.jpg)

*The bundled viewer 36 minutes into the Plasencia episode above (learned policy). Flames, smoke and the smooth fire outline are illustrative; the figures come from the simulated 100 m cells. Orthophoto and terrain: PNOA, MDT CC BY 4.0 scne.es © IGN España.*

## Quick start

The synthetic example needs only Python 3 and the standard library:

```sh
mkdir -p runs
python3 -m pandion.integrated examples/synthetic_integrated.json --policy heuristic --output runs/integrated-heuristic.json
python3 -m pandion.viewer runs/integrated-heuristic.json --output runs/heuristic-viewer.html
```

Open `runs/heuristic-viewer.html` in a browser. For the geographic and learning paths, install the pinned extras with `python3.12 -m pip install -e ".[standard,rl]"` (Python 3.12 and a C compiler are needed); [REPRODUCING.md](docs/REPRODUCING.md) explains how the results table is rebuilt. With the extras installed, run the tests with `python3.12 -m unittest discover -s tests -v`.

To see the project page and the bundled 3D replay, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory site` and open `http://127.0.0.1:8000/`. Real-terrain scenarios, training and evaluation are covered in [USAGE.md](docs/USAGE.md).

## How it works

```text
Data sources ──> scenario builder ──> simulator true state
                    │                       │
                    └──> observation model <─┘
                              │
                    controller or baseline
                              │
                    mission and action order
                              │
                      resource dynamics
                              │
                     evaluation and replay
```

The simulator's true state is kept separate from what a controller can observe. See [system architecture](docs/ARCHITECTURE.md).

## Design principles

- **Physical state and observed state are separate.** The simulator tracks the best justified approximation of the fire and resources. A controller sees only information that its specified sensors and data feeds could have delivered by that time.
- **Spatial data has provenance.** Every terrain, land-cover, weather, population, and fire-observation layer records its source, resolution, timestamp, transformation, and uncertainty. A real elevation layer does not make every other layer real.
- **Actions have operational consequences.** Orders consume time and resources. Aircraft travel, drop, return, and refill; they do not teleport.
- **Results are reproducible.** Scenarios, seeds, simulator version, controller version, training settings, and evaluation splits are recorded. Checkpoints are selected on validation data; the reserved test was opened once, after everything was frozen, and is not used for tuning.
- **Claims follow evidence.** A policy can outperform a baseline in a simulator without being safe or effective in a real incident. Failures and worst cases are reported alongside averages.

## Roadmap

The project moves from one aircraft to two, and then to heterogeneous resources. Each stage has its own evidence gate; none is claimed complete. See [ROADMAP.md](docs/ROADMAP.md).

## Documentation

[docs/README.md](docs/README.md) lists the documents in reading order.

- [GETTING_STARTED.md](docs/GETTING_STARTED.md) — from a clean clone to a replay, a comparison of two rules and a rule of your own.
- [GLOSSARY.md](docs/GLOSSARY.md) — the words the documents use: activation, mapped area, fair rule, direct attack, fold and others.
- [SCENARIO_FORMAT.md](docs/SCENARIO_FORMAT.md) — every field of the scenario and replay files, and what a controller sees.
- [USAGE.md](docs/USAGE.md) — full command reference: scenario families, training, evaluation, 3D workspace and interface notes.
- [REPRODUCING.md](docs/REPRODUCING.md) — pinned environment, input hashes and the commands that rebuild the results tables from the stored weights, which are not published yet.
- [RESEARCH_WORKFLOWS.md](docs/RESEARCH_WORKFLOWS.md) — reproducible scenario seeds, current checkpoint inference, multi-aircraft replay, searchable artifact catalog and incident-group report audits.
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — state, observation, actions, reward, policy, and growth to multiple resources.
- [PHYSICAL_MODEL_V0.md](docs/PHYSICAL_MODEL_V0.md) — sourced surface-fire and CL-415 references, implemented FM1 subset, and remaining validation limits.
- [STANDARD_FUEL_PATH.md](docs/STANDARD_FUEL_PATH.md) — standard-fuel scenario, reproduction command, boundaries, and ordered steps toward real maps.
- [DATA_AND_VALIDATION.md](docs/DATA_AND_VALIDATION.md) — candidate data, provenance, calibration, and validation requirements.
- [VALIDATION_EMSR578.md](docs/VALIDATION_EMSR578.md) — audited independent burned-area snapshots and the reasons they cannot yet validate FM1 spread.
- [VALIDATION_ANNABURROO.md](docs/VALIDATION_ANNABURROO.md) — no-fit comparison of FM1 head rate with experimental grass fires.
- [TRAINING_READINESS.md](docs/TRAINING_READINESS.md) — evidence gate for physical claims and the separate scope of exploratory synthetic training.
- [TRAINING_PERFORMANCE.md](docs/TRAINING_PERFORMANCE.md) — measured training costs, acceleration alternatives, and the quality checks needed before adopting them.
- [EVALUATION.md](docs/EVALUATION.md) — where the evidence stands, the results of the main configuration and the protocol.
- [RESERVED_TEST.md](docs/RESERVED_TEST.md) — the reserved test: criterion fixed before opening it, and result.
- [GENERALISATION_PLAN.md](docs/GENERALISATION_PLAN.md) — experiment in training, no result yet: does the advantage on difficult fires hold on fires left out of training?
- [ROADMAP.md](docs/ROADMAP.md) — milestones and acceptance criteria.
- [DECISIONS.md](docs/DECISIONS.md) — settled choices and open decisions.
- [RELATED_WORK.md](docs/RELATED_WORK.md) — what other studies found, what it means for Pandion, and ranked next steps.
- [REFERENCES.md](docs/REFERENCES.md) — related research and official data sources.
- [PUBLICATION_CHECKLIST.md](docs/PUBLICATION_CHECKLIST.md) — checks before creating and publishing the GitHub repository.
- [MAINTENANCE.md](docs/MAINTENANCE.md) — documentation ownership and change review rules.
- [site/](site/index.html) — static project page. Serve `site/` locally with `python3 -m http.server 8000 --bind 127.0.0.1 --directory site` and open `http://127.0.0.1:8000/`. Its replay is copied, not recomputed, from a built workspace by `python3 site/extract_episode.py <workspace>/index.html` ([how to rebuild it](docs/USAGE.md#rebuilding-the-project-page)), which writes `site/data/` and `site/viewer.html`, the offline 3D viewer for the same scenario that the page links to. The page's videos are recorded from that viewer by `node site/render_media.cjs`, and the two pictures in this README by `node site/render_readme.cjs`.

## Scope and limitations

Pandion is a research environment. Scenarios use a mixture of observed and modeled data, with each layer labeled. The fire model is the conventional surface-fire model (Rothermel spread, Scott & Burgan fuels) used as is. Crown fire, spotting, rekindling after direct attack and independent validation against observed perimeters are outside this project's scope (D-108, D-109). Results compare controllers inside this simulator. No model should be used to direct real firefighting operations without independent physical validation, operational review, and appropriate human oversight.

## License and citation

The code and documentation are released under the [MIT license](LICENSE), © 2026 Juan Diego Díaz. It does not cover third-party material, which keeps its own terms:

- **Three.js** in `pandion/viewer_assets/vendor/`: MIT, [its own notice](pandion/viewer_assets/vendor/THREE-LICENSE.txt).
- **Maps, imagery and terrain** in `docs/assets/`, `site/` and any data you download: PNOA and MDT, CC BY 4.0 scne.es © IGN España; modified Copernicus Sentinel data and Copernicus EMS products, under the Copernicus terms; CORINE Land Cover 2018.

To cite Pandion, use [CITATION.cff](CITATION.cff). Trained weights and scenario data are not published yet, and the weights have no license.
