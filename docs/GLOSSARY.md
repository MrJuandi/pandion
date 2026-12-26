# Glossary

Words the documents use without explaining them. Field names are in [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md).

## Fires and scenarios

- **Activation:** one request to the Copernicus emergency mapping service, with a code such as EMSR837. It can cover several separate fires.
- **Mapped area:** one burnt area drawn by Copernicus inside an activation, also called AOI (area of interest). EMSR837 has nine in this project.
- **Scenario:** one starting situation: a map, the cells already burning, the wind and the aircraft. Every controller starts from the same file.
- **Base configuration:** a map with its weather and moisture. Several scenarios share one and differ in where the fire starts and how the wind shifts, so they are not independent.
- **Cell:** a square of 100 m by 100 m, one hectare. Fire and water are counted in whole cells.
- **Front:** the burning cells from which the fire can still advance.
- **Fireline intensity:** the heat a metre of front gives off, in kW/m. Strong fronts cannot be stopped with water.
- **Spread formula:** the Rothermel equations that give the speed and intensity of a fire from vegetation, slope, wind and moisture.
- **Family:** a folder of scenarios made with one recipe, with a list of their hashes.

## Flying

- **Episode:** one simulated hour of one scenario. The **horizon** is its end.
- **Controller** or **policy:** whatever gives the orders: a written rule or a trained network. In the results tables, "policy" means the network.
- **Observation:** what a controller receives at each decision. See [what it contains](SCENARIO_FORMAT.md#what-a-controller-sees).
- **Candidate:** a cell where a drop is allowed at that moment.
- **Direct attack:** dropping on cells that are burning, instead of on the ground ahead of them.
- **Hold limits:** the strongest front that water stops in this simulator: 1,000 kW/m with one drop on a cell and 3,200 kW/m with three. Controllers are not told, except the hold-aware rule.
- **Corrected physics:** the simulator with the slope error fixed (D-129). The published results do not use it; the training of 2026-12-26 does.
- **Free water:** the setting of the main configuration: drops may fall on burning cells and there is no limit per cell (D-107).
- **Replay:** the record of an episode: every decision, drop and burned cell.

## Rules used as references

- **Downwind heuristic** (`heuristic`): drops where the wind pushes the fire most, then on the nearest cell.
- **Fair rule** (`blind_hold_aware_heuristic`): gets the same observation as the network, without its learned maps. It takes cells without water first, and among them the one next to the weakest flames.
- **Direct-attack rule:** the fair rule allowed to drop only on burning cells. The tables call it "burning cells only".
- **Finishing rule** (`finish_urgent_heuristic`): drops only on burning cells, first on the one that has taken most drops and is still alight, and among equals on the one that is weak and has burned longest. The best rule of a search that was not allowed to use the three-drop limit (D-131). `finish_limited_heuristic` is the same rule told that limit: a cell still alight after three drops goes last. It is the reference of every new training (D-146).
- **Hold-aware rule** (`hold_aware_heuristic`): the downwind heuristic that also knows the hold limits. It is a reference with privileged information, not a fair rival.

## Training

- **PPO:** the learning method used here. It repeats simulated flights and makes the orders that turned out better a little more likely.
- **Learned maps:** three maps the main network receives, estimated by small models that watched simulated fires: fire speed, water effect and arrival. The rules do not get them.
- **Vine** or **branched advantage:** a way to score one order. The simulator returns to a decision, tries several orders from it, follows each to the end and compares the areas burned. It is used only while training (D-85).
- **Seed:** the number that fixes the random choices. The main configuration has three networks, trained with seeds 42, 43 and 44 and also called v1, v2 and v3.
- **Checkpoint** or **weights:** the stored numbers of a trained network.

## Separating fires

- **Development:** scenarios that may be used to train and to look at results.
- **Selection:** the fires that choose which stored weights to keep. They are not used to train, but the choice favours them, so a result on them is optimistic. Older documents say **validation**.
- **Unseen** or **held out:** fires a network neither trained on nor was selected with. For the main configuration they are EMSR837 and EMSR590; the project had used both in earlier comparisons.
- **Reserved:** two fires, EMSR592 and EMSR600, kept until the end and [flown once](RESERVED_TEST.md). They cannot confirm anything again.
- **Final test:** 22 difficult areas that no rule or network has flown (D-152 and D-163). They are opened once, with the next recipe already fixed.
- **Fold:** one repetition of training with some fires left out. With several folds, each fire is judged by a network that never saw it.

## Results

- **Paired difference:** the area burned by one controller minus the area burned by another in the same scenario, averaged. Negative means the first burned less.
- **95 % interval:** the range of averages found when the scenarios are drawn again many times at random. If it includes zero, the difference is not established.
- **Block interval** or **interval by mapped area:** the same, but drawing whole mapped areas instead of single scenarios. Scenarios on one map resemble each other, so this is usually the more cautious choice.
- **Difficult fire:** in most analyses, a scenario that grows by more than 50 ha without aircraft. [FIRE_TYPES.md](FIRE_TYPES.md) uses another definition, by the share of the growth that a rule avoids, and says so.

## Labels

- **D-number:** a decision, listed with its reason in [DECISIONS.md](DECISIONS.md). A configuration takes the number of its decision: D-107 is the main one, D-85 the previous one.
- **O-number:** an open question, in the same document.
