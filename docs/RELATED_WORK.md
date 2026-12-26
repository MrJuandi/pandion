# Related work, and what Pandion should learn from it

Written on 2026-12-24; sections 6 and 7 on 2026-12-25. Forty-eight sources, all opened for this document. It is a targeted search, not a systematic review.

**How to read it.** Numbers in brackets point to the [source list](#sources), which says for each one whether the text or only the abstract was
available and whether it is a preprint. "Text" means that the full text was open and that the parts used here were read, not every page.
Sentences under "What this means for Pandion" are our reading, not something the sources say about Pandion.

## Short answers

1. **Does anybody beat a good direct-attack rule on unseen real terrain?** We found no study that shows it on several unseen real landscapes.
   The closest one ties with its nearest-fire rule on two held-out regions [2]. Another beats direct attack in its training conditions and loses
   when the fire spreads faster [1]. Pandion's own result, a tie or a very small advantage over direct attack, fits that pattern.
2. **Is the water rule reasonable?** Its limits are of the right order. Its reliability is not: the guide it comes from calls its own figures
   idealised minimums [18], and field records say that more drops are needed than theory predicts [14].
3. **Are there stronger simple rules?** Yes, at least one worth flying: direct attack that prefers the burning cells with most to lose
   downstream [10]. Most operations-research work solves other problems: where to base aircraft, and shifts.
4. **Are 24 training activations enough?** The literature cannot say, but it gives reasons to doubt it. In games, agents overfit with hundreds
   or thousands of levels [27, 28]. Intervals from about ten fires are also too narrow.
5. **Is there data for new scenarios?** Yes: 80 large Portuguese fires with sub-daily progression, open licence [35].

## 1. Learning and optimisation for wildfire suppression

### What was found

| Study | What it controls | Fire model and terrain | Baseline | Tested on unseen fires? | Result |
|---|---|---|---|---|---|
| Bardtke et al. 2026 [1] | Aircraft, multi-agent PPO | Cellular automaton; Sintra, Portugal | Direct attack, its best rule | Other spread rates, same place | About 5,000 m² less burned near training conditions; about 20,000 m² **more** when fire spreads faster |
| Saliba 2026 [2], software project | Helicopters, engines, crews, drones; imitation and PPO | Rothermel with spotting; real Lebanese terrain | Nearest fire; line ahead | **Yes: 60 fires in 2 held-out regions** | Tie: +0.150 reward against the nearest-fire rule (−0.122 to +0.422) |
| Mathur et al. 2026 [3], preprint | One helicopter, PPO | Rothermel-based automaton; real US layers | A rule that does not look at the fire | Held-out maps | 1,529 against 4,931 cells burned, in one comparison |
| Matei et al. 2026 [4], preprint | Drops of a fleet, by gradient optimisation, not RL | Neural network and automaton; one real fire | Random, tactical, greedy, CMA-ES | No, one fire that also trained the fire model | 74 % less extent against 36 % for the tactical rule |
| Çetinkaya et al. 2025 [5], preprint | Tactic every 10 minutes, PPO | DLR simulator | Random tactics | No | Score of 0.862 against 0.755 |
| Haksar and Schwager 2018 [6] | Drones, multi-agent DQN | 50 × 50 synthetic forest, flat | Hand-tuned rule | Other fire sizes, team sizes and spread | Better than the rule |
| Shen and Curtis, about 2022 [7], report | Cells to treat, PPO | Cell2Fire examples | Two distance rules, random | New ignitions on the same 20 × 20 map | Best of four in 46.8 % of 1,000 ignitions, against 36 % for the next; no general policy at 40 × 40 |
| Murray et al. 2024 [8], preprint | Firebreaks before the fire | Cell2Fire | Random; a value-based rule | Same landscape | Better than the rule, after pre-training on the rule's own choices |
| Xie et al. 2026 [9] | Ten amphibious drones, hierarchical PPO | Hotspots; scenario based on Dali, China | Greedy, A*, genetic, flat PPO | 50 random instances of the scenario | 29.7 % less burned area than flat PPO |
| Bertsimas et al. 2017 [10] | Teams on a grid, tree search and optimisation | Synthetic | A shortest-path rule | Synthetic cases | Both beat the rule; optimisation scales better |

Three points stand out.

- **Baselines are often weak.** Some learned methods are compared with random choice [5] or with a rule that does not see the fire [3].
- **The strict comparisons are the modest ones.** Backburn [2] is the nearest to Pandion: real terrain, Rothermel and regions kept apart. Its
  authors write that no learned policy beats the nearest-fire rule on their test. They also note that one windy fire moves every mean.
- **Training conditions matter.** Bardtke et al. [1] attribute their loss at faster spread to overfitting. They also found that rewarding an
  aircraft for finishing a stretch of front works better than rewarding single cells.

Two DLR studies compare written tactics instead of learning them. In Salamis and Sardinia, a line around the fire followed by direct attack was
reported better than more direct tactics [11]. A master's thesis adds a warning: tactics that surround the fire succeed more often, but building
the line first lets more land burn [12].

### What this means for Pandion

- **The honest headline is already the right one.** The README says that the policy is about as good as direct attack. Nothing we read supports a
  stronger claim, and very few studies report a comparison as strict.
- **Direct attack is the baseline to beat**, not the fair rule. The audit reached the same conclusion from the flights
  ([D-128](EVALUATION.md#audit-of-the-simulator-and-the-training-d-128-2026-12-24)).
- **Finishing a started front is a repeated finding.** Bardtke et al. saw it in the reward; the audit saw it in the rule. Check whether the
  network leaves cells half treated before changing anything.
- **Test other spread conditions.** All our unseen scenarios come from the same generator of wind and moisture. A frozen network can be flown
  with faster fire at no training cost.
- **Matei et al. [4] is not a route for us.** It plans by running the fire model, which the owner has ruled out at decision time.

**Searched and not found:** a learned policy that beats direct attack on several unseen real landscapes; a shared benchmark with real terrain and
a strong rule; any flight of a learned policy on a real fire. One candidate paper (OpenReview `ldJvKeDQ5A`) refused access and is not used.

## 2. How skimmers and airtankers work in practice

### What was found

| Evidence | What it says |
|---|---|
| US Forest Service field study, 2015–2018 [13] | 18,929 helicopter, 3,303 scooper and 5,379 airtanker drops. Of the scooper drops that touched the fire, 72 to 90 % met their objective. In initial attack, helicopters and scoopers reached 86 to 98 %; multi-engine scoopers fell to 38 % in extended attack |
| Same study, by objective [13] | Multi-engine scoopers did well at reducing intensity (0.89). Neither type of scooper was effective at building a line that halts the fire |
| Ontario, 17 years of air-attack records [14], abstract | More drops raise the chance of reaching smouldering. The CL-415 needs fewer than a Twin Otter and can work even with active crowning. Fires often need **more** effort than theoretical models predict |
| Canadian overview [15] | Skimmers are used for direct attack on flames. The 2023 drop guide is described as a theoretical model |
| Australian review [16] | Retardant held for up to an hour below 2,000 kW/m, or 3,000 with ground crews within the hour. Drops hold much more often when crews arrive within two hours |
| Australian field data [17] | Containment by aircraft alone was seen in under 2 % of 300 observations, all on fires smaller than 0.5 ha |
| Canadian drop guide [18] | Source of our limits. Drops are assumed to be on target and perfectly stacked. "Hold" means at least one hour before water is applied again |
| 62 Oregon fires [19] | Real and synthetic retardant drops were hard to tell apart by their effect: limited evidence that drops slowed the spread |
| Drop trials in Ontario [20], abstract | Extra humidity lasts 25 to 76 minutes and matters little. Wetting the fuel is what counts |
| Catalonia, 1998–2015 [21], abstract | Early detection, ground access and air support explain where initial attack works; weather and simultaneous fires explain when it fails |

The success rates of [13] are not the chance that a drop holds. They count only drops that touched the fire, and success means that the objective
of that drop was met. The sample was chosen on purpose, not at random.

### Is our water rule reasonable?

The rule ([ARCHITECTURE.md](ARCHITECTURE.md), D-74, D-76, D-78 and D-105 in [DECISIONS.md](DECISIONS.md)): one drop holds a 100 m cell up to
1,000 kW/m, three hold it up to 3,200, and above that the front is only delayed.

| Part of the rule | Judgement | Why |
|---|---|---|
| Limits of 1,000 and 3,200 kW/m | Right order of magnitude | Field limits for retardant are 2,000 to 3,000 [16] |
| Every drop lands on target and always works | **Optimistic** | The guide assumes it for simplicity and calls its drop counts idealised minimums [18]; practice needs more drops [14] |
| Water holds until the end of the hour | At the edge | The guide's own criterion is one hour [18]. A hold for the full hour also needs crews in most field evidence [16, 17] |
| A burning cell, once held, never lights again | **Optimistic**, already stated in the README | Aircraft alone rarely put a fire out [17] |
| Nothing holds above 3,200 kW/m | Perhaps **pessimistic** | The CL-415 has worked with active crowning [14]; the abstract gives no intensity |
| Aiming at burning cells | Supported | It is how scoopers are used [13, 15] |

### What this means for Pandion

- **Do not change the rule now.** The errors go in both directions, and no source gives a better number for Mediterranean shrub.
- **Measure whether the comparison depends on it.** Direct attack relies on water that never fails. If one drop in five failed, the order
  between policy and rules could change in either direction. This needs flights only, with the frozen networks.
- **Say "theoretical guide" when citing the limits.** They come from an energy balance, not from observed holding on real fires.
- **Read the full text of Wheatley and Wotton [14].** It has fitted curves for the CL-415, by number of drops. It is the best available
  replacement for the hard limits if the water model is ever reopened.

**Searched and not found:** field measurements of CL-415 water drops in Mediterranean fuels; an open table of how long plain water holds. The
Australian report [17] has a burn-through chart for water, but we could not read its values from the text.

## 3. Operations research and simple rules

### What was found

| Source | Decision | Relevance |
|---|---|---|
| Skorin-Kapov et al. 2024 [22] | Daily schedule of aircraft over areas of a large fire, under a target water flow | Does not model the fire's response. Useful if the fleet grows |
| Rodríguez-Veiga et al. 2018 [23] | Which resources to use and when, with Spanish rules on flight and rest | Same |
| Rodríguez Barreiro et al. 2024 [24], preprint | Water point, work zone and base for each helicopter | Same; its circuits are a more realistic water cycle |
| Bertsimas et al. 2017 [10] | Which burning cells to attack | **Directly usable rule** |
| US suppression guide [25] | Where to attack: where escape is most likely; always from an anchor point; direct attack for flames under 4 feet | Doctrine to turn into rules |
| Fried and Fried 2010 [26] | Containment by a crew that starts at the head, at the tail or in parallel | Defines the classic tactics |

The rule in [10] gives each cell a weight: the sum of the value of every other cell divided by how long fire takes to get there. Teams go to the
burning cells with the highest weight. The authors say that it performs fairly well, although search and optimisation beat it.

### Candidate rules

| Rule | Uses | Why it could be stronger |
|---|---|---|
| **A. Direct attack by downstream value** | Burning cells, fuel, and the learned speed map the network already reads | Prefers the front with most fuel close ahead. It also shows what the maps give without a policy |
| **B. Finish a started cell first** | Burning cells, drops so far | Already measured (D-128): helps in training and selection, not on the unseen fires |
| **C. Head first if small, anchored flanks if large** | Burning cells, wind | Doctrine [25, 26]. Avoids isolated drops on a wide front |
| **D. Surround, then attack** | Burning cells, wind, fuel | Better in two DLR cases [11], with more land burned in another analysis [12]. Two aircraft in one hour are probably too few |

### What this means for Pandion

- **Rule A is the most informative experiment in this document.** The README says that part of the advantage may come from the learned maps and
  that this has not been measured. If rule A matches the network, the maps explain the result. If it does not, the policy adds something.
- Rule A does not simulate candidate actions, read hidden state or know the water limits. But it does use travel times over a predicted fire
  speed, so **ask the owner** whether it respects the ban on simulating before deciding. It would only be a
  comparison rule, never the start of a policy.
- Fix the rule and its settings on training scenarios before any unseen flight. The fair rule turned out to be weak because of its order;
  Patterson et al. [32] warn about exactly this kind of poorly prepared baseline.

**Searched and not found:** a published rule for choosing the next drop of a skimmer, tested against direct attack on real terrain; a written
Spanish or French doctrine for that choice that is open to the public.

## 4. Generalisation with few training environments

### What was found

| Source | Finding |
|---|---|
| Cobbe et al. 2019 [27] | Large overfitting with fewer than 4,000 training levels, still visible at 16,000. Regularisation and data augmentation reduce it |
| Cobbe et al. 2020 [28] | Strong overfitting to small training sets in almost all 16 games; up to 10,000 levels needed to close the gap |
| Kirk et al. 2023 [29] | Survey. Where new environments are expensive, test with a deliberately small number of them and measure how many are needed |
| Packer et al. 2019 [30] | Plain algorithms generalised better than two methods designed for it. Tests inside and outside the training range are separate questions |
| Agarwal et al. 2021 [31] | Report intervals, not only means. With three runs, bootstrap intervals are too narrow; about ten runs are enough in their benchmark |
| Patterson et al. 2024 [32] | Guide to experiments in RL, including the bias of baselines that receive less care than the new method |
| Cameron et al. 2008 [33] | With 5 to 30 groups, standard tests reject too often. A bootstrap of the t statistic corrects it |
| Roberts et al. 2017 [34], abstract | When data are grouped in space or time, whole blocks must be left out, not random rows |

### What this means for Pandion

- **We have 24 contexts, not 928.** The 928 scenarios vary ignition, wind and moisture over 24 activations (29 mapped areas). The figures from
  games do not carry over directly, because part of our network reads local features and it trains with turned copies. But they make
  memorising a likely explanation of the fall from 5.6 to 0.9 ha.
- **[GENERALISATION_PLAN.md](GENERALISATION_PLAN.md) uses the right design.** It leaves whole fires out [34] and compares networks on the same
  fires. Two weak points remain. One seed per fold mixes the luck of the seed with the effect of the fire. And it says whether the advantage
  is lost, not how many fires would be enough.
- **Our intervals by area are too narrow.** We checked it for this document with invented normal data: a 95 % percentile bootstrap covers the
  true mean 89 % of the time with ten groups and 84 % with five. With ten, a t interval is 1.2 times as wide and covers 95 %. Scaled that
  way, the advantage over direct attack ([−0.68, −0.01] by area) would include zero, and the other two published conclusions would hold.
- **Do not change the criterion of the plan,** which was fixed before the result. Its simulated error rates already include this bootstrap.
  Report a t interval and a sign-flip test over the ten fires beside it.
- **Three seeds describe three networks,** not the recipe. Keep showing each seed.

**Searched and not found:** a study of generalisation in wildfire RL that varies the number of training landscapes; a recommended minimum
number of landscapes.

## 5. Learned spread and open data on real fires

### Datasets

| Dataset | Fires | Time step | Licence and access | Use for Pandion |
|---|---|---|---|---|
| **PT-FireSprd v1** [35] | 80 large fires, Portugal, 2015–2021 | Sub-daily, irregular; built from satellite, aircraft and ground data | CC BY 4.0, [open](https://doi.org/10.5281/zenodo.7495506) | **Best option.** Similar fuels and climate, next to our training area |
| PT-FireSprd v2 [35] | 155 fires, 2015–2024, with fire intensity | Same | CC BY 4.0, [open](https://doi.org/10.5281/zenodo.16279793), but its page asks not to use it before its paper is published | Wait for the paper, or ask the authors |
| FireSpread_MedEU [36] | 103 fires, Mediterranean and Europe, 2017–2023 | 320 steps, mostly daily; about 3 m | CC BY 4.0, [open](https://doi.org/10.5281/zenodo.18200075) | Good starting shapes; too coarse in time |
| Unified European dataset [37] | 11 extreme fires, with isochrones | Hours | Not public yet; on request | **Contains Massarosa 2022, our reserved fire EMSR600** |
| FEDS, NASA [38] | Continental US and Canada in near real time | 12 hours, 375 m | [Open documentation](https://earth-information-system.github.io/fireatlas/docs/data.html); licence not checked | No European archive found |

**Warning about the reserved fires.** Any European collection may contain Landiras (EMSR592) or Massarosa (EMSR600), and also the areas of
EMSR837 and EMSR590. Filter by place and date from the index, before opening any perimeter. We have not opened the data files of any dataset.

### Learned spread models

- A graph network trained on European daily fires overlaps poorly with the real ones: IoU of 0.37 in Portugal and 0.36 in the Mediterranean.
  The authors consider it not accurate enough [39].
- Networks that copy a simulator work better, but lose accuracy in a new place. Trained on 10,584 simulations in Catalonia and moved to a second
  Spanish site, they lose a small but systematic amount [40].

### What this means for Pandion

- **New fires are available without new agreements.** For a scenario we need a place, a date and a plausible starting shape, all of which
  PT-FireSprd v1 has. Terrain, fuel, image and water points would still come from our own pipeline, which has not been tried in Portugal.
- **These data cannot check our one-hour horizon.** None has a regular step under an hour. This fits D-109, which leaves physical validation out.
- **Our learned maps face the problem of [40].** They copy one simulator and are used on new terrain. Refitting them in each fold, as the
  generalisation plan does, is the right control.
- **Do not replace the fire model with one learned from satellites.** Current accuracy does not justify it.

**Searched and not found:** open sub-daily perimeters from Spanish services (INFOCA, Bombers, Castilla y León); a European archive of FEDS. The
licence of EFFIS perimeters was not checked.

## 6. One agent for the fleet, or one for each aircraft

Pandion's network gives the orders of both aircraft, one at a time, and sees where the other one is. It is a central agent, not two. The question
came from the owner; only the abstracts of these papers were read.

### What was found

- **Sharing one network among equal agents is the usual starting point.** It needs fewer parameters and has been linked to more efficient learning
  [42]. An input that says which agent is deciding lets a shared network behave differently for each one [41].
- **Sharing everything can also hurt.** How well it works depends a lot on the environment; sharing only among agents with similar abilities and
  goals is one answer [42]. Other methods train one network per agent, one after another, and keep the guarantee of not getting worse [45].
- **Plain PPO is a strong baseline for teams that cooperate,** with little tuning [43].
- **Deciding one after another is a recognised way of handling a team.** A method that orders the agents and lets each one see what the previous ones
  chose turns the joint problem into a sequence [46]. Pandion does something close to it because of its clock: each aircraft decides when it becomes free.
- **Orders of different length need care.** Most methods assume that all agents decide at the same time; there are versions, central and separate,
  for agents that finish at different moments [44], which is the case here.

### What this means for Pandion

- The two aircraft are identical and share the aim, which is where sharing a network is expected to work best. Nothing read here suggests that separate
  networks should do better; they could need more samples, because each one learns from half of the decisions.
- The [flights without training](EVALUATION.md#one-network-for-both-aircraft-or-one-for-each-what-can-be-said-without-training-2026-12-25) point the same
  way: mixing networks shows no cost, and hiding the other aircraft costs about half a hectare, just under what the criterion asked for. Whether separate networks learn better needs the
  [trainings of that comparison](../experiments/teams/README.md), not started on 2026-12-26.
- Separate networks would make sense with aircraft that do different work, such as a coordinator or a retardant aircraft beside the two skimmers.

## 7. Teaching a network with plans made by someone who knows the future

Our [ceiling search](../experiments/ceiling/README.md) finds plans that burn far less than any controller, because it knows the weather of the whole
hour. No controller may do that. The question here is only whether such plans can be used **while training**, for a network that then decides with
what it observes.

### What was found

- **There is a method for problems like this one.** When the rules of the world are known and the only uncertainty comes from outside, such as demand
  or weather, past episodes can be solved again knowing how they went, and the solutions teach the policy. It beat rules written for the problem and
  standard reinforcement learning in assigning machines in a data centre [47].
- **It works when the "hindsight bias" is small:** when the best order knowing the future is also a good order without knowing it. The authors find it small in
  many resource problems and say that combining it with ordinary reinforcement learning can help when it is not [47].
- **The danger has a name too.** If the teacher decides with something the student cannot see, the student learns an average of the teacher's orders
  that can be poor, the "imitation gap". Mixing the teacher with the ordinary reward, more or less of each depending on the moment, did better than either [48].
- **Fixed plans are fragile.** The closest study in wildfires optimises whole schedules of drops with a fire model and finds them sensitive to small changes
  in the place and the effect of each drop [4].

### What this means for Pandion

- The structure is the same: in our simulator the only thing outside the control of the aircraft is the weather, and a training hour can be solved again.
- The bias can be measured before training anything. Flown in hours with another wind or moisture, our plans keep 41 to 53 % of their gain
  ([results](../experiments/ceiling/README.md#is-it-luck-with-the-exact-future)). So about half of it is hindsight. Plans
  searched over five possible hours at once still burn 4.2 ha less than the rule [2.6, 6.2] in hours that the search did not see
  ([results](../experiments/ceiling/README.md#can-fixed-orders-gain-without-the-exact-weather)); those would be the examples to use.
- It would be a change of rules for this project. D-139 keeps the plans as a measurement, and the owner does not want a policy that starts from a written rule,
  which is where the search starts. It needs a decision, not only a test.

## Ranked actions

Costs are estimates from times recorded in this repository: about 2.4 hours to train one network, minutes to fly the rules. Action 3 is done. The options for 2 and 4 are ready and the written rules have flown them ([results](EVALUATION.md#does-the-finishing-rule-survive-other-conditions-d-130-and-d-132-2026-12-25)); the networks have not.

| # | Action | Cost | Benefit |
|---|---|---|---|
| 1 | **Fly rule A,** direct attack by downstream value with the learned speed map. Settle it on training scenarios, then fly it once on the unseen ones | About a day of code, minutes of flights, no training. Needs the owner's yes | Separates what the maps give from what the policy adds. Gives the strongest fair baseline |
| 2 | **Test the water that never fails:** drops that fail 10, 20 and 30 % of the time, as an option off by default, for the frozen networks and the rules | A small option in the environment, tests, and one evaluation per level. No training | Shows whether the comparison survives the assumption that field evidence disputes most |
| 3 | **Add intervals suited to few groups:** t interval and sign-flip test, by area and by fire, beside the bootstrap | Hours; uses stored flights | Avoids presenting a narrow interval as proof |
| 4 | **Fly the frozen networks and direct attack with faster spread and stronger wind** than in training | New scenarios on known fires, minutes of flights | Finds the failure that Bardtke et al. saw, before others do |
| 5 | **Add a second seed to each generalisation fold,** if the first verdict is not clear. It was not clear, and the owner decided on 2026-12-25 not to do it ([plan](GENERALISATION_PLAN.md#settled-before-any-fold-was-flown-2026-12-25-three-folds-trained)) | About 12 hours of training | Separates seed from fire |
| 6 | **Train with 6 and 12 activations,** same recipe, and compare with 24 | Six networks for three seeds, about 14 hours | Says whether more fires would help, before paying for them |
| 7 | **Build new difficult reserved fires,** from the Copernicus catalogue first and PT-FireSprd v1 if it is not enough ([NEW_FIRES.md](NEW_FIRES.md)), with the criterion written first | Several days: selection, terrain, fuel, images, water points | The only way to confirm an advantage over direct attack. EMSR592 and EMSR600 are used up. **Built** with ten areas on 2026-12-25 and expanded to 22 in D-163, still closed |
| 8 | **Fly rule C,** head first on small fires and anchored flanks on large ones | About a day of code, no training | Represents real doctrine; answers the first objection of a firefighter |

Actions 1 to 4 need no training and should come first. Action 6 should come before 7: if the curve is flat, more fires of the same kind will not
help training, although new test fires are still needed.

## Sources

"Text": full text open, relevant parts read. "Abstract": only the abstract was available to us. Consulted on 2026-12-24; sources 41 to 48 on 2026-12-25.

Every link was checked that day. Some sites block automated requests: CSIRO, Wiley, MIT Press, Nature, IEEE, Elsevier, Zenodo, the US Forest
Service, Natural Hazards Research Australia and the Canadian government. For those, title and authors were matched with the Crossref or DataCite
record of the DOI, or with the Internet Archive copy, instead of the page itself.

**Learning, optimisation and tactics**

1. Bardtke, L., Naeem, N., Kalliatakis, N., Prakasha, P. S. and Clemen, T. (2026). *Multi-Agent Deep Reinforcement Learning Framework for
   Efficient Aerial Wildfire Fighting*. Engineering Proceedings 133, 188. <https://doi.org/10.3390/engproc2026133188>. Text.
2. Saliba, A. (2026). *Backburn*, final models report. Open-source project, not peer reviewed.
   <https://github.com/ajsaliba/Backburn/blob/main/docs/FINAL_MODELS.md>. Text.
3. Mathur, S., Bellary Manjunath, S., Kulkarni, N. and Vereshchaka, A. (2026). *Spatiotemporal Wildfire Prediction and Reinforcement Learning
   for Helitack Suppression*. **Preprint.** <https://arxiv.org/abs/2601.14238>. Text.
4. Matei, I., Zhenirovskyy, M., Kurihana, T., Vuppala, R. and Wong, H. Y. (2026). *Aerial Wildfire Suppression Planning with a Hybrid CNN and
   Cellular Automaton Fire Model*. **Preprint**, version 3. <https://arxiv.org/abs/2606.13633>. Text.
5. Çetinkaya, İ. O., Khodadadian, S. and Topcu, T. G. (2025). *Leveraging High-Fidelity Digital Models and Reinforcement Learning for Mission
   Engineering: A Case Study of Aerial Firefighting Under Perfect Information*. **Preprint**, version 2. <https://arxiv.org/abs/2512.20589>. Text.
6. Haksar, R. N. and Schwager, M. (2018). *Distributed Deep Reinforcement Learning for Fighting Forest Fires with a Network of Aerial Robots*.
   IROS 2018, 1067–1074. <https://doi.org/10.1109/IROS.2018.8593539>; [open copy](https://msl.stanford.edu/papers/haksar_distributed_2018.pdf). Text.
7. Shen, W. and Curtis, A. (undated, about 2022 from its references). *Firehose: Wildfire Prevention and Management using Deep Reinforcement
   Learning*. Report, not peer reviewed as far as we know. <https://williamshen-nz.github.io/firehose/firehose-paper.pdf>. Text.
8. Murray, L., Castillo, T., Carrasco, J., Weintraub, A., Weber, R., Martín de Diego, I., González, J. R. and García-Gonzalo, J. (2024).
   *Advancing Forest Fire Prevention: Deep Reinforcement Learning for Effective Firebreak Placement*. **Preprint.**
   <https://arxiv.org/abs/2404.08523>. Text. A later version is in Applied Soft Computing 175, 113043 (2025), not read.
9. Xie, J., Han, Y., Yang, Q., Zhang, J., Wang, S. and Dai, S. (2026). *Hierarchical Multi-Agent Reinforcement Learning for Cooperative Wildfire
   Suppression with Amphibious Firefighting UAVs*. Drones 10(10), 730. <https://doi.org/10.3390/drones10100730>. Text.
10. Bertsimas, D., Griffith, J. D., Gupta, V., Kochenderfer, M. J. and Mišić, V. V. (2017). *A comparison of Monte Carlo tree search and rolling
    horizon optimization for large-scale dynamic resource allocation problems*. European Journal of Operational Research 263(2), 664–678.
    <https://doi.org/10.1016/j.ejor.2017.05.032>. We read the text of the 2014 preprint, which also lists R. Moss:
    <https://arxiv.org/abs/1405.5498>.
11. Kalliatakis, N., Naeem, N., Shiva Prakasha, P. and Nagel, B. (2024). *Improving Aerial Wildfire Fighting Effectiveness Using Future Climate
    Sensitivities and Novel Aircraft Concepts*. DLR, conference paper. <https://elib.dlr.de/208343/>. Text. The comparison of tactics is quoted
    there from an earlier study of theirs, which we did not read.
12. Cigal, N. (2023). *Sensitivity Analysis of Aerial Wildfire Fighting Tactics with Heterogeneous Fleets Using an Agent Based Simulation
    Framework*. Master's thesis, DLR-IB-SL-HF-2023-80. <https://elib.dlr.de/196143/>. Text.

**Effectiveness in practice**

13. USDA Forest Service (2020). *Aerial Firefighting Use and Effectiveness (AFUE) Report*.
    <https://www.fs.usda.gov/sites/default/files/2020-08/08242020_afue_final_report.pdf>. Text, from the Internet Archive copy.
14. Wheatley, M. J. and Wotton, B. M. (2026). *Empirical models of initial attack fire behaviour reduction by skimmer airtankers in Ontario's
    boreal forest*. International Journal of Wildland Fire 35(10), WF25311. <https://doi.org/10.1071/WF25311>. **Abstract.**
15. Wheatley, M., McFayden, C., Refai, R., Hope, E. and Simpson, B. (2025). *Canada: Aerial Suppression Effectiveness Research*. Wildfire Magazine,
    IAWF. <https://www.iawfonline.org/article/canada-aerial-suppression-effectiveness-research/>. Text; magazine article.
16. Plucinski, M. (2025). *Review of aerial suppression effectiveness research literature*. Natural Hazards Research Australia, Report 45.2025.
    <https://naturalhazards.com.au/sites/default/files/2025-03/Review-of-aerial-suppression-effectiveness-literature_final.pdf>. Text, from the
    Internet Archive copy.
17. Plucinski, M., Gould, J., McCarthy, G. and Hollis, J. (2007). *The effectiveness and efficiency of aerial firefighting in Australia, Part 1*.
    Bushfire CRC Technical Report A0701.
    [Copy at the State of Colorado](https://cdpsdocs.state.co.us/coe/Website/Data_Repository/The%20Effectiveness%20and%20Efficiency%20of%20Aerial%20Firefighting%20in%20Australia_Plucinski,%20et%20al..pdf). Text.
18. McFayden, C. et al. (2023). *Reference Guide to the Drop Effectiveness of Skimmer and Rotary Wing Airtankers*. Natural Resources Canada.
    <https://publications.gc.ca/collections/collection_2023/rncan-nrcan/Fo123-2-35-2023-eng.pdf>. Text, from the Internet Archive copy.
19. Wiard-Greene, L., Johnson, J., Hogland, J., Bunt, F. and Bova, J. (2026). *Investigating the Impact of Aerial Firefighting on Rate of Wildfire
    Spread*. Fire 9(1), 2. <https://doi.org/10.3390/fire9010002>. Text.
20. Wheatley, M. J., Cotton-Gagnon, A., Boucher, J., Wotton, B. M., McFayden, C. B., Jurko, N. and Robinson, J. (2023). *Exploring the impact of
    airtanker drops on in-stand temperature and relative humidity*. International Journal of Wildland Fire 32(8), 1269–1276.
    <https://doi.org/10.1071/WF22218>. **Abstract.**
21. Rodrigues, M., Alcasena, F. and Vega-García, C. (2019). *Modeling initial attack success of wildfire suppression in Catalonia, Spain*.
    Science of the Total Environment 666, 915–927. <https://doi.org/10.1016/j.scitotenv.2019.02.323>. **Abstract**, from
    [FRAMES](https://www.frames.gov/catalog/57414).

**Operations research and doctrine**

22. Skorin-Kapov, N., Mesarić, L., Pereñíguez García, F. and Skorin-Kapov, L. (2024). *Scheduling aerial resource operations for the extinction of
    large-scale wildfires*. Omega 122, 102941. <https://doi.org/10.1016/j.omega.2023.102941>. Text.
23. Rodríguez-Veiga, J., Ginzo-Villamayor, M. J. and Casas-Méndez, B. (2018). *An Integer Linear Programming Model to Select and Temporally
    Allocate Resources for Fighting Forest Fires*. Forests 9(10), 583. <https://doi.org/10.3390/f9100583>. Text.
24. Rodríguez Barreiro, M., Ginzo Villamayor, M. J., Pérez Porras, F., Carpente Rodríguez, M. L. and Lorenzo Freire, S. M. (2024). *On an
    optimization model for firefighting helicopter planning*. **Preprint.** <https://arxiv.org/abs/2409.07937>. Text.
25. National Wildfire Coordinating Group. *Wildland Fire Suppression Tactics Reference Guide*.
    [Copy at Colorado Firecamp](https://www.coloradofirecamp.com/suppression-tactics/suppression-tactics-guide.pdf). Text. Written for ground crews.
26. Fried, J. S. and Fried, B. O. (2010). *A Foundation for Initial Attack Simulation: The Fried and Fried Fire Containment Model*. USDA Forest
    Service. <https://www.fs.usda.gov/pnw/pubs/journals/pnw_2010_fried001.pdf>. Text, from the Internet Archive copy.

**Generalisation and statistics**

27. Cobbe, K., Klimov, O., Hesse, C., Kim, T. and Schulman, J. (2019). *Quantifying Generalization in Reinforcement Learning*.
    <https://arxiv.org/abs/1812.02341>. Text.
28. Cobbe, K., Hesse, C., Hilton, J. and Schulman, J. (2020). *Leveraging Procedural Generation to Benchmark Reinforcement Learning*. ICML 2020.
    <https://arxiv.org/abs/1912.01588>. Text.
29. Kirk, R., Zhang, A., Grefenstette, E. and Rocktäschel, T. (2023). *A Survey of Zero-shot Generalisation in Deep Reinforcement Learning*.
    Journal of Artificial Intelligence Research 76, 201–264. <https://doi.org/10.1613/jair.1.14174>. Text.
30. Packer, C., Gao, K., Kos, J., Krähenbühl, P., Koltun, V. and Song, D. (2019). *Assessing Generalization in Deep Reinforcement Learning*.
    **Preprint.** <https://arxiv.org/abs/1810.12282>. Text.
31. Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. and Bellemare, M. G. (2021). *Deep Reinforcement Learning at the Edge of the
    Statistical Precipice*. NeurIPS 2021. <https://arxiv.org/abs/2108.13264>. Text.
32. Patterson, A., Neumann, S., White, M. and White, A. (2024). *Empirical Design in Reinforcement Learning*. Journal of Machine Learning
    Research 25, 1–63. <https://arxiv.org/abs/2304.01315>. Text.
33. Cameron, A. C., Gelbach, J. B. and Miller, D. L. (2008). *Bootstrap-Based Improvements for Inference with Clustered Errors*. Review of Economics
    and Statistics 90(3), 414–427. <https://doi.org/10.1162/rest.90.3.414>. We read the 2007 working paper: <https://www.nber.org/papers/t0344>.
34. Roberts, D. R. et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*.
    Ecography 40(8), 913–929. <https://doi.org/10.1111/ecog.02881>. **Abstract.**

**Data and learned spread**

35. Benali, A. et al. (2023). *The Portuguese Large Wildfire Spread database (PT-FireSprd)*. Earth System Science Data 15(8), 3791–3818.
    <https://doi.org/10.5194/essd-15-3791-2023>. Text, and the pages of both data versions.
36. Müller, S., Hofmann-Böllinghaus, A., Chen, Z., Vogel, K. and Benner, P. (2026). *A high-resolution spatiotemporal wildfire propagation dataset
    for the Mediterranean and Europe*. Scientific Data 13(1), 389. <https://doi.org/10.1038/s41597-026-06965-2>. **Abstract**, and the data page.
37. Olivera Prieto, P. et al. (2026). *A Unified Observational Dataset of Extreme Wildfire Events in Europe*. Environmental and Earth Sciences
    Proceedings 46(1), 13. <https://doi.org/10.3390/eesp2026046013>. Text.
38. NASA Earth Information System. *Fire Event Data Suite (FEDS)*, data documentation.
    <https://earth-information-system.github.io/fireatlas/docs/data.html>. Text.
39. Rösch, M., Nolde, M., Ullmann, T. and Riedlinger, T. (2024). *Data-Driven Wildfire Spread Modeling of European Wildfires Using a Spatiotemporal
    Graph Neural Network*. Fire 7(6), 207. <https://doi.org/10.3390/fire7060207>. Text.
40. Lawenda, M., Krasicka, A., Caballero, D., Torres, L. and Szustak, Ł. (2026). *Interpretable Patch-Based Deep Learning for Wildfire Spread
    Prediction from Ensemble Simulations*. **Preprint.** <https://arxiv.org/abs/2609.18555>. Text.

**Several agents**

41. Terry, J. K., Grammel, N., Son, S., Black, B. and Agrawal, A. (2020). *Revisiting Parameter Sharing in Multi-Agent Deep Reinforcement Learning*.
    **Preprint.** <https://arxiv.org/abs/2005.13625>. **Abstract.**
42. Christianos, F., Papoudakis, G., Rahman, A. and Albrecht, S. V. (2021). *Scaling Multi-Agent Reinforcement Learning with Selective Parameter
    Sharing*. <https://arxiv.org/abs/2102.07475>. **Abstract.**
43. Yu, C. et al. (2021). *The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games*. <https://arxiv.org/abs/2103.01955>. **Abstract.**
44. Xiao, Y., Tan, W. and Amato, C. (2022). *Asynchronous Actor-Critic for Multi-Agent Reinforcement Learning*. NeurIPS 2022.
    <https://arxiv.org/abs/2209.10113>. **Abstract.**
45. Kuba, J. G. et al. (2021). *Trust Region Policy Optimisation in Multi-Agent Reinforcement Learning*. <https://arxiv.org/abs/2109.11251>. **Abstract.**
46. Wen, M. et al. (2022). *Multi-Agent Reinforcement Learning is a Sequence Modeling Problem*. <https://arxiv.org/abs/2205.14953>. **Abstract.**

**Teachers that know the future**

47. Sinclair, S. R., Frujeri, F., Cheng, C.-A., Marshall, L., Barbalho, H., Li, J. et al. (2023). *Hindsight Learning for MDPs with Exogenous Inputs*.
    ICML 2023. <https://proceedings.mlr.press/v202/sinclair23a.html>. Text.
48. Weihs, L., Jain, U., Liu, I.-J., Salvador, J., Lazebnik, S. and Kembhavi, A. (2020). *Bridging the Imitation Gap by Adaptive Insubordination*.
    <https://arxiv.org/abs/2007.12173>. **Abstract.**
