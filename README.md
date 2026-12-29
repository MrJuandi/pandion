# Pandion

[![Tests](https://github.com/MrJuandi/pandion/actions/workflows/tests.yml/badge.svg)](https://github.com/MrJuandi/pandion/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-RL-EE4C2C?logo=pytorch&logoColor=white)

**Where should the next drop go?** Pandion simulates water-dropping aircraft on wildfires on real terrain, for research. Small neural networks learn where and when to drop by flying simulated fires, and are compared with rules written by people. So far, in this simulator, they do about as well as a good simple rule, and are not shown to do better.

![The same fire under a learned network, the fair rule and no aircraft](docs/assets/three-controllers.gif)

*One hour near Plasencia, Spain, two aircraft, a fire not used in training: one network burns 141 ha, a weak written rule (the "fair rule") 152 ha, no aircraft 336 ha. Not the average: a second network only ties the rule here. Modified Copernicus Sentinel data 2025 and Copernicus EMS products; synthetic wind and ignitions.*

Early research prototype, **not an operational tool**.

## Results

Inside this simulator, with three networks trained from different random seeds (configuration D-107). These figures come from the simulator before its slope error was corrected, except where it says so:

- On unseen fires the networks clearly burn less than the **fair rule**, which gets the same observation without the learned maps. Most of that margin is a weakness of the rule: told to take burning cells first (a check made afterwards), it comes within 0.42 ha of them. Part of the rest may come from learned maps the rule lacks (not measured).
- They are about as good as **direct attack**, which only drops on burning cells.
- They are **not shown to beat a two-line rule** that finishes a started cell before a new one, on average, on any set of fires, their training fires included.
- Three more networks, trained twice as long with a corrected simulator and more areas, [tie with that rule too](docs/NEXT_TRAINING.md#step-3-in-detail) (+0.07 ha, on the fires that choose the weights). The next three, with more corrections and longer training, [burn 0.79 ha less than it](docs/NEXT_TRAINING.md#result-of-step-5-2026-12-27) on ten areas set apart. That met the criterion written before, but the interval over areas [−3.19, +1.61] includes zero.
- The latest three, which [practise every decision, with new fires and weather in each flight](docs/NEXT_TRAINING.md#step-8-in-detail), burn 0.91 ha less than those and 1.70 ha less than the rule on the same ten areas. Against the rule the interval [−4.00, +0.60] still includes zero.
- So a network can learn, without being told, to attack much like a good written rule. That it does better is not shown.

**312 scenarios from two Copernicus activations the networks never saw** (EMSR837, nine separate burnt areas, and EMSR590, one; an activation is one request to the Copernicus emergency mapping service). Areas are mean hectares burned after one hour. The networks burned **35.02 ha**. A negative difference means the networks burn less. Intervals are 95 %.

| Reference | Reference burns (ha) | Networks − reference (ha) | By mapped area | By mapped area and training seeds |
|---|---|---|---|---|
| Fair rule: same observation, without the learned maps | 38.68 | −3.66 | [−5.38, −2.21] | [−5.39, −2.20] |
| Direct attack: the fair rule on burning cells only | 35.35 | −0.33 | [−0.68, −0.01] | [−0.71, +0.03] |
| Finishing rule: burning cells only, started cell first; written later (D-131) | 35.31 | −0.29 | [−0.77, +0.06] | [−0.82, +0.10] |
| No aircraft | 46.13 | −11.11 | [−17.23, −5.87] | not reported |

- **Direct attack:** not established, since resampling seeds or single scenarios ([−0.66, +0.06]) includes zero. 189 of 312 scenarios tie.
- **Finishing rule:** designed on half of the training fires and frozen before flying the unseen ones, but a similar rule had flown there before. No established difference does not prove the two are equal. Given the three-drop limit of the water model, which the networks can learn, the rule burns 0.27 ha less on the training fires and 0.02 less on the unseen ones, where the networks are again level with it (−0.27 [−0.76, +0.08]).
- In 178 of the 312 the fire grows 10 ha or less without aircraft, and nothing separates good controllers.

**Reserved test, flown once** on 24 scenarios from two fires in France and Italy, with a [criterion written before](docs/RESERVED_TEST.md). The networks burned 1.69 ha less than the fair rule (99 % upper limit −0.50), so the criterion was met. Against direct attack they were not worse by more than 1 ha (+0.06 ha, upper limit +0.15) and not better. **These fires were easy:** direct attack stopped 22 of the 24 with no growth. The limits cover variation within these fires, not between fires.

## Scope and limitations

- **Nothing about real fires.** No model here should direct firefighting without independent physical validation, operational review and human oversight. Wind and ignitions are synthetic, and the water-effect rule is provisional.
- **Nothing about imperfect information.** Controllers see the whole grid's fire and the current weather, with no delay or noise (D-49).
- **The water rules favour direct attack.** Water may fall on burning cells, with no limit on drops per cell, and a cell that is put out never lights again. Crown fire and spotting are not modelled (D-108, D-109).
- **Few test fires.** Both unseen activations had been used before, and EMSR590 chose the weights of earlier networks. One area, EMSR837 AOI17, is almost one fire repeated 32 times; without it the margins are −3.05 against the fair rule and −0.42 against direct attack.
- **A known error.** Fire runs too fast on slopes: areas are about 3 % too large, but differences hold ([audit](docs/EVALUATION.md#audit-of-the-simulator-and-the-training-d-128-2026-12-24)). The latest training has it corrected, and there [the rules keep their order](experiments/corrected-family/README.md#results).
- **An open question.** An experiment on fires left out of training gave [no clear answer](docs/GENERALISATION_PLAN.md#result-2026-12-25-not-clear) on whether the networks memorised theirs.

## Try it in two minutes

With Git and Python 3.12, no extra packages:

```sh
git clone https://github.com/MrJuandi/pandion.git
cd pandion
mkdir -p runs
python3.12 -m pandion.integrated examples/synthetic_integrated.json --policy heuristic --output runs/integrated-heuristic.json
python3.12 -m pandion.viewer runs/integrated-heuristic.json --output runs/heuristic-viewer.html
```

Open `runs/heuristic-viewer.html` in a browser. This invented fire uses a simpler simulator than the results. [GETTING_STARTED.md](docs/GETTING_STARTED.md) goes on to that one (Python 3.12 and a C compiler).

### The 3D viewer

![3D replay of a simulated fire on the real terrain near Plasencia](docs/assets/viewer-3d.jpg)

*The bundled viewer 36 minutes into the fire near Plasencia at the top of this page (a learned network). Flames, smoke and the smooth fire outline are illustrative; the figures come from the simulated 100 m cells. Orthophoto and terrain: PNOA, MDT CC BY 4.0 scne.es © IGN España.*

Open [site/viewer.html](site/viewer.html) in a browser: it is one file and works offline. The invented fire of the two-minute example has no photographs, so it is drawn on a plain square.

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

- **Fire:** the standard surface-fire model (Rothermel spread, Scott & Burgan fuels) on 100 m cells.
- **Aircraft:** a CL-415 reference; it travels, drops and refills.
- **Maps:** Copernicus fire maps, elevation, land cover and pre-fire Sentinel-2 imagery, with sources recorded.
- **Networks:** reinforcement learning (PPO). They see a thermal image, terrain, fuel, weather and maps of fire speed, water effect and arrival learned from simulated fires. The spread formula is never an input, but the thermal brightness comes from the simulator's fire intensity, and the rules read it too.
- **Training:** 928 scenarios from 24 Spanish activations; 128 from 4 others chose the weights.

The simulator's true state is kept apart from the controller's view ([architecture](docs/ARCHITECTURE.md)).

## Read more

- [EVALUATION.md](docs/EVALUATION.md): results and protocol. [EVALUATION_HISTORY.md](docs/EVALUATION_HISTORY.md): earlier and negative results.
- [REPRODUCING.md](docs/REPRODUCING.md): rebuilding the results (needs unpublished files).
- [USAGE.md](docs/USAGE.md): commands, 3D viewer and [project page](site/index.html).
- [ROADMAP.md](docs/ROADMAP.md): what comes next.
- [docs/README.md](docs/README.md): all documents. [GLOSSARY.md](docs/GLOSSARY.md): terms.

## License and citation

Code and documentation: [MIT license](LICENSE), © 2026 Juan Diego Díaz. Third-party material keeps its own terms:

- **Three.js** in `pandion/viewer_assets/vendor/`: MIT, [its own notice](pandion/viewer_assets/vendor/THREE-LICENSE.txt).
- **Maps, imagery and terrain** in `docs/assets/`, `site/` and downloaded data: PNOA and MDT, CC BY 4.0 scne.es © IGN España; modified Copernicus Sentinel data and Copernicus EMS products, under the Copernicus terms; CORINE Land Cover 2018.

Cite with [CITATION.cff](CITATION.cff). Trained weights and scenario data are not published yet, and the weights have no license.
