# New fires: which ones could Pandion use?

Criteria written on 2026-12-24, before looking at any candidate. **Status on 2026-12-26:** 22 difficult areas are in the [closed final test](#larger-final-test-2026-12-26), and 23 are for training. The test includes the ten from the first draw and the 12 older difficult areas added by D-163. No rule or network has flown any of the 22.

## Why

The two reserved fires have been opened ([RESERVED_TEST.md](RESERVED_TEST.md)) and cannot serve as a test again. Whatever the [generalisation check](GENERALISATION_PLAN.md) says, more difficult fires are needed: to confirm the advantage of D-107 on new ground, or to train on more variety. The search covers all of Europe, because few unused fires are left in mainland Spain.

It began as an inventory: no aircraft, network or rule flies over a candidate, and none is assigned to testing or training until the owner decides.

## Criteria

Source: wildfires in the public Copernicus Rapid Mapping catalogue (2023 on, EMSR656 and later) in a European country, as the catalogue labels it, and between 10° W and 30° E, where CORINE 2018 gives the fuel. Each mapped area is judged with the scenario builder and the 4 km window that the current fires use. It is a candidate if:

1. It has a finished burnt-area product: the first delineation or, without one, the grading.
2. The burnt area is at least 300 ha.
3. The area is at least 4 km wide and tall, and its window holds at least 100 burnt cells (1 ha each).
4. At least half of the window is burnable.
5. Two separate ignitions fit in it, by the rule of the current family.
6. A CL-415 can scoop from water mapped by CORINE within 30 km. In the first two passes only fresh water counted; [since the third](#the-sea-counts-as-water-2026-12-25) the sea counts too.
7. Its window centre is at least 10 km from every window centre already used, the reserved ones included, and from any candidate accepted before it. EMSR667, EMSR682, EMSR887 and EMSR905 were rejected in D-75 and stay out.

**Likely difficult:** at least 30 % of the window is dry shrub (fuel model SH5). Difficult means growth above 50 ha without aircraft, and that needs a simulation; the share of dry shrub is known from the map alone. In the 42 development areas already used (EMSR590 not included), 66 % of the cases are difficult above that share (15 areas) and 9 % below it (27 areas). The threshold was chosen on those same areas, so it is a guide, not a validated predictor.

## First pass (2026-12-24)

Of 131 wildfires in the catalogue, 16 are outside the search and 16 were used or reviewed before. The other 99 have 133 mapped areas. The recorded pass had one more fire, EMSR903 in Tunisia (AOI01), because it searched a box and not countries; these counts leave it out:

| Result | Areas |
|---|---|
| Pass every criterion that does not need the fuel | 83, in 72 fires |
| Burnt area under 300 ha | 42 |
| Under 100 burnt cells in the window | 4 |
| No finished burnt-area product | 3 |
| Within 10 km of a fire already used | 1 |

Of the 83, 43 are in Greece, 8 in Spain, 8 in Portugal and 1 in both Spain and Portugal; 15 have only a grading product. They are not candidates yet: burnable ground, room for two ignitions, water, distance between them and dry shrub need CORINE. Its public service (EEA) answered 403 to every request of that pass since at least 20:25. An area whose fuel could not be asked for stays pending, and the command tries again every half hour.

Not checked by this inventory: terrain, satellite images, weather and the real growth without aircraft.

## If the catalogue is not enough (2026-12-25)

Other sources of real burnt areas were compared on paper. Nothing was built or flown, and their fuel was not checked.

| Source | What it gives | Licence | What to know |
|---|---|---|---|
| [PT-FireSprd v1](https://zenodo.org/records/7495506) | 80 Portuguese fires of 2015–2021 with their progression | CC BY 4.0 | 79 are at least 300 ha, leave room for two ignitions and are 10 km from every used fire; 63 are also 10 km apart, 31 of them from 2019 on |
| [PT-FireSprd v2](https://zenodo.org/records/16279793) | 155 fires, 2015–2024 | CC BY 4.0 | Its authors ask to wait for their paper |
| [FireSpread_MedEU](https://zenodo.org/records/18200075) | 103 Mediterranean fires, 2017–2023 | CC BY 4.0 | Only 9 areas 10 km apart are at least 30 % shrub in its own land cover |
| [ICNF](https://geocatalogo.icnf.pt/metadados/area_ardida.html) and [EFFIS](https://forest-fire.emergency.copernicus.eu/applications/data-and-services) | Perimeters for Portugal and for Europe | Open, with credit | They need the filter against used fires |

United States, Chile, Australia and South Africa have no CORINE. Their fuel would come from another system, and the results would not be comparable.

**Expected yield, a guess:** about 20 likely difficult areas from the 83 above (10–30) and about 5 from PT-FireSprd (0–10), because Portuguese heath is another fuel model. Fires before 2018 have one more problem: CORINE 2018 may already show their scar.

## Rules for choosing and using them (2026-12-25)

Written before reading the fuel of any of the 83 areas. The owner approved the four choices in bold; the rest are the details needed to apply them without choosing later.

1. **Choosing.** First by the map: a candidate of the criteria above with at least 30 % of dry shrub. Then by simulation **without aircraft only**: 16 cases per area, made with the recipe of the current family. No rule and no network flies to choose an area.
2. **Difficult** means that the fire grows **more than 10 ha** without aircraft. An area is difficult if at least 8 of its 16 cases do. The 50 ha used above belong to the map guide, which was measured with them, and do not decide anything here.
3. **Sharing out in the first draw.** **About 10 difficult areas are for the final test, drawn at random; the rest are for training.** The fires with difficult areas are sorted by code and shuffled with `random.Random(20261225)`; whole fires go to the test, in that order, until it has at least 10 areas. A fire is never in both sets. If there are 10 areas or fewer, all are for the test.
4. **Success.** On the cases of the test that grow more than 10 ha, the networks burn **at least 1 ha less than `finish_limited_heuristic`, with the whole 95 % t interval over mapped areas below 0**. The same interval over fires is reported beside it.
5. **The test is flown once,** after the recipe and the weights are fixed. Until then no rule or network flies over its areas.

Ten areas show a difference of 2 ha about four times out of five; 1 ha needs about 31 ([NEXT_TRAINING](NEXT_TRAINING.md#what-a-next-training-has-to-show)). So a real advantage of 1 ha would probably end without a conclusion.

## Second pass (2026-12-25)

Fuel and water of the 83 pending areas, read from the [CORINE file](#corine-from-a-local-file) after the rules above were committed. No area failed or is left pending.

| Result | Areas |
|---|---|
| Candidate | 53, in 44 fires |
| No fresh water to scoop within 30 km | 21 |
| Under half of the window is burnable | 7 |
| No room for two separate ignitions | 1 |
| Within 10 km of another candidate | 1 |

**Only 8 candidates have at least 30 % of dry shrub,** in 8 fires; the guess was about 20.

| Area | Country | Dry shrub | Fresh water |
|---|---|---:|---:|
| EMSR889 AOI01 | France | 61 % | 3.8 km |
| EMSR679 AOI01 | Greece | 54 % | 16.3 km |
| EMSR812 AOI01 | Spain | 44 % | 28.2 km |
| EMSR689 AOI02 | Greece | 36 % | 2.0 km |
| EMSR688 AOI01 | Greece | 36 % | 29.0 km |
| EMSR730 AOI01 | Greece | 34 % | 14.1 km |
| EMSR817 AOI01 | Spain | 33 % | 10.4 km |
| EMSR908 AOI01 | Spain and Portugal | 32 % | 8.6 km |

- **They are not enough.** By the rules all of them would be for the test and none for training, and simulation may still discard some.
- **Fresh water is what discards most dry shrub.** Another 8 Greek areas have at least 30 % and fail only that criterion: EMSR673, 678, 735, 743, 819, 823, 828 and 832 (AOI01 in all). A CL-415 can also scoop from the sea, which this inventory does not count.
  Counting it could give up to 16 areas. Their distance to usable sea and to each other has not been checked, and waves are not modelled.
- Counting the sea changes a criterion after seeing this table, though before any flight. The owner [decided to do it](#the-sea-counts-as-water-2026-12-25).

## The sea counts as water (2026-12-25)

The owner decided it after seeing the second pass and before any flight or simulation of these areas. **It is a change of criterion made with that table in view, and any result with these areas must say so.** The other criteria and the rules for using the areas stay the same.

- **Which point.** The closest point of class 523 (sea and ocean) to the centre of the window, on a grid of 100 m, with at least 650 m of open water around it: a run of 1,300 m, the length asked of a lake, fits in any direction. The outer limit of a sea polygon counts as shore. Lagoons (521) and estuaries (522) do not count.
- **Which water.** The closest of that point and the fresh water. Both distances are kept, so the areas that need the sea can be told apart.
- **What is not known:** waves, wind over the sea, ship traffic and depth. A real CL-415 cannot scoop with high waves, so these areas are a little optimistic for every controller alike.

**Third pass.** 68 candidates in 58 fires, 15 more than before, and none is lost. The fuel and the fresh water of every area are the same as in the second pass.

**14 areas are likely difficult, in 14 fires:** the 8 of the table above and 6 that need the sea.

| Area that needs the sea | Place | Dry shrub | Sea |
|---|---|---:|---:|
| EMSR673 AOI01 | Panakto | 61 % | 10.2 km |
| EMSR735 AOI01 | Kos | 53 % | 3.9 km |
| EMSR832 AOI01 | Zakynthos | 52 % | 3.3 km |
| EMSR678 AOI01 | Karistos | 50 % | 3.3 km |
| EMSR743 AOI01 | Petries | 50 % | 3.4 km |
| EMSR823 AOI01 | Strati | 47 % | 4.1 km |

- EMSR819 and EMSR828 also have enough dry shrub, but are within 10 km of a candidate accepted before them. EMSR909 has no room for two ignitions.
- **Greece weighs a lot:** 10 of the 14. Three are in Spain, one of them shared with Portugal, and one in France.
- The sea is also the closest water in three of the first eight (EMSR679, EMSR688 and EMSR812).
- If all 14 were difficult, about 10 would be for the test and 4 for training. Simulation without aircraft decides.
- **Checked:** the 51 sea points were compared with every CORINE class around them. All lie on class 523 with at least 645 m to any land polygon. The first run of this pass failed that check in 4 of 52 points, which fell on land; the cause was corrected and the pass repeated.

Records: `runs/new-fires-20261224/second-pass` and `third-pass`.

## Simulation without aircraft and draw (2026-12-25)

The 14 likely difficult areas, with 16 cases each: eight draws of wind and moisture by two of foci, with the recipe of the current family. Hectares that each fire grows in one hour:

| Area | Place | Country | Cases over 10 ha, of 16 | Median | Largest | Use |
|---|---|---|---:|---:|---:|---|
| EMSR889 AOI01 | Trevillach | France | 15 | 100 | 471 | **Test** |
| EMSR679 AOI01 | Agios Georgios Feron | Greece | 14 | 54 | 305 | **Test** |
| EMSR743 AOI01 | Petries | Greece | 14 | 111 | 354 | **Test** |
| EMSR812 AOI01 | Pauls | Spain | 14 | 54 | 262 | Training |
| EMSR832 AOI01 | Zakynthos Island | Greece | 12 | 34 | 330 | **Test** |
| EMSR688 AOI01 | Pissonas | Greece | 11 | 18 | 166 | **Test** |
| EMSR817 AOI01 | Navaluenga | Spain | 11 | 34 | 147 | **Test** |
| EMSR730 AOI01 | Latas | Greece | 10 | 20 | 282 | **Test** |
| EMSR908 AOI01 | Fermoselle | Spain and Portugal | 10 | 72 | 314 | **Test** |
| EMSR678 AOI01 | Karistos | Greece | 9 | 22 | 353 | Training |
| EMSR823 AOI01 | Strati | Greece | 9 | 20 | 370 | **Test** |
| EMSR673 AOI01 | Panakto | Greece | 8 | 12 | 172 | **Test** |
| EMSR689 AOI02 | Gratini | Greece | 7 | 9 | 78 | Not difficult |
| EMSR735 AOI01 | Kos | Greece | 6 | 7 | 326 | Not difficult |

- **12 areas are difficult** by rule 2 (at least 8 of 16 cases). The draw of rule 3 gives **10 to the test and 2 to training**. 114 of the 160 test cases grow more than 10 ha.
- **Do not fly anything over the test areas** until the recipe and the weights are fixed (rule 5).
- **Two areas add little to training.** More variety has to come from easier areas of the inventory or from [other sources](#if-the-catalogue-is-not-enough-2026-12-25).
- EMSR673 passes with exactly 8 cases and EMSR689 AOI02 stays out with 7: with 16 cases, areas near the limit could change side with other draws. The rule is applied as written.
- With the spread distance along the slope (D-129), which the next family will use, the same 12 areas are difficult.
- These 224 cases only chose the areas. The final test uses [others](#cases-of-the-corrected-family-2026-12-25). The [satellite images](#satellite-images-2026-12-25) are ready.
- **Heights:** IGN for EMSR812 and EMSR817; Copernicus GLO-30 for the rest, also EMSR908, on the border with Portugal. GLO-30 is a surface model and includes trees and buildings, so slopes in woodland are less certain.

**Checked:** the recipe gives the same foci, wind and maps as 24 recorded cases of the current family when it is given their old seeds. One case of each area was flown again on another computer, with the same area burned in the 14. Records: `runs/new-fires-20261224/cases-20261225`.

```sh
PYTHONPATH=. python experiments/new-fires/scenarios.py terrain --inventory runs/new-fires --out runs/new-fires-cases   # network and rasterio
PYTHONPATH=. python experiments/new-fires/scenarios.py fly --inventory runs/new-fires --out runs/new-fires-cases
PYTHONPATH=. python experiments/new-fires/scenarios.py report --out runs/new-fires-cases
```

## Satellite images (2026-12-25)

The 12 difficult areas have their Sentinel-2 image from before the fire, made with `pandion.imagery_acquire` and the settings of the current images: a scene from 89 to 14 days before the Copernicus activation, at 8 pixels per cell and reduced to 4.

- Eleven areas come from one scene with no cloud over the window. EMSR832 takes 0.5 % of its pixels from a second scene.
- The images are 8 to 22 days older than the date of the event in the catalogue. The shortest is EMSR817, whose activation came six days after the event.
- Each image fits the grid of the 16 cases of its area, at both resolutions. Looked at one by one, none shows large clouds or an obvious earlier burn; small or old scars could go unseen.

Records: `runs/new-fires-20261224/images-20261225` (`px8` and `px4`).

## Cases of the corrected family (2026-12-25)

The 12 areas of the first draw entered the catalogue (`pandion.cems_catalog`): ten in `final_test` and two, EMSR678 and EMSR812, in `development`. Their cases have the three corrections of D-129: spread distance along the slope, at least 100 cells where the fire can start (the areas have 288 to 510), and drops on cells that water already holds listed among the known ones.

- **32 cases per area,** eight draws of wind and moisture by four of foci, as in the development areas of the current family: 320 for the original test pack and 64 for training. That is twice the 16 of the estimate of [how many areas are needed](NEXT_TRAINING.md#what-a-next-training-has-to-show), which only makes each area more certain.
- **New draws.** The test cases do not repeat the seeds of the 224 that chose the areas, so an area is not judged with the draws that let it in. The training ones have the seeds that `pandion.geographic_family` gives them together with every development area.
- **Nothing loads the test.** `load_geographic_split`, which every training and evaluation command uses, refuses `final_test`. Only [`pandion.final_test`](../experiments/final-test/README.md) can open it, once, and it refuses until the recipe and the weights are committed (D-154). The recipe is frozen and rehearsed on the two training areas (D-172). The test has not been opened.

Growth without aircraft, in one hour:

| Area | Use | Cases over 10 ha, of 32 | Median | Largest |
|---|---|---:|---:|---:|
| EMSR889 AOI01 | **Test** | 31 | 96 | 420 |
| EMSR832 AOI01 | **Test** | 28 | 92 | 366 |
| EMSR743 AOI01 | **Test** | 25 | 83 | 441 |
| EMSR679 AOI01 | **Test** | 24 | 65 | 390 |
| EMSR673 AOI01 | **Test** | 22 | 43 | 277 |
| EMSR817 AOI01 | **Test** | 21 | 38 | 260 |
| EMSR823 AOI01 | **Test** | 20 | 26 | 503 |
| EMSR688 AOI01 | **Test** | 19 | 30 | 311 |
| EMSR908 AOI01 | **Test** | 16 | 10 | 171 |
| EMSR730 AOI01 | **Test** | 13 | 8 | 307 |
| EMSR812 AOI01 | Training | 24 | 85 | 338 |
| EMSR678 AOI01 | Training | 23 | 39 | 311 |

- **219 of the 320 original test cases grow more than 10 ha,** and by rule 4 they are the ones that decide. Every area has at least 13.
- EMSR730 is under half with these draws (13 of 32) and had 10 of 16 before. It stays in the test: areas were chosen once, and changing them now would be choosing again.

**Checked:** the maps, heights, aircraft and water point are those of the cases that chose the areas; the only difference is 0.02 ha of rounding in the surface of a reservoir that is not used. Every case fits its satellite image. One case per area was flown again on another computer, with the same growth in the 12. Records: `runs/new-fires-20261224/corrected-20261225`.

```sh
PYTHONPATH=. python experiments/new-fires/corrected.py build --raw data/raw/cems --terrain runs/new-fires-cases/terrain --out runs/new-fires-corrected
PYTHONPATH=. python experiments/new-fires/corrected.py fly --out runs/new-fires-corrected   # without aircraft
PYTHONPATH=. python experiments/new-fires/corrected.py report --out runs/new-fires-corrected
```

The CORINE extracts of these areas cover the tactical window and are the ones that `inventory.py` writes; copy them and the packages to `data/raw/cems` with the names of the catalogue. Now that the 12 areas count as used, a new inventory leaves them out: commit 31c665c repeats the recorded one.

## More training areas (2026-12-26)

The third pass screened 54 additional areas with the corrected simulator and no aircraft, using eight draws of wind and moisture by two draws of the starting foci. EMSR818 had 80 eligible starting cells and was refused. The owner chose the 21 areas where at least 8 of 16 cases grew by more than 10 ha. The 14 areas with 4–7 and the 18 with 0–3 stay out. The seeds, counts and source inventory are in `runs/more-training-20261226` (`areas/`, `report.txt`, `inventory.json` and `chosen.json`).

The 21 areas enter development only (D-155). The catalogue records the package and CORINE extract hashes from the inventory. It appends the areas in the order of `chosen.json` to preserve the existing development seed bands. Future inventories treat their windows as already used. Their training family uses the recorded terrain crops, eight draws by four foci per area, and the same minimum of 100 starting cells.

The minimum was 103 starting cells. Of the 672 training cases, 393 grew by more than 10 ha without aircraft. These draws describe the training pool. The original 16-case screen chose the areas. The case manifest and growth by case are in `runs/more-training-20261226/training`, built and flown with `experiments/new-fires/corrected.py` and `--training-areas` pointing to `chosen.json`.

All 21 areas passed the same Sentinel-2 screen as the earlier areas. Their images predate their events, have zero unfilled pixels and match every case at 8 and 4 pixels per cell. The images are in `runs/more-training-20261226/images`; scene dates, crop obscuration and pixel shares are in `runs/corrected-family-20261226/new-imagery-scenes.md`.

## Older fires, 2017 to 2022: candidates only (2026-12-26)

The first inventory used maps alone. The owner then asked to simulate the 15 from 2019 on ([below](#the-15-older-areas-without-aircraft-2026-12-26)). The criteria and thresholds above were applied as written, with the CORINE 2018 file, and 10 km between window centres for areas already used, reserved, candidate or likely difficult.

**Source.** The Rapid Mapping catalogue starts at EMSR656. Older activations are in the [former portal](https://mapping.emergency.copernicus.eu/activations/), whose list gives the activation time and not the date of the event, so the period and the counts below go by activation date. The table gives the event date that each map prints. It has 184 wildfires (EMSR) with a country and a position: 29 outside the search, 20 used or reviewed before and 135 searched, with 284 mapped areas.

- From 2019 the burnt area comes as GeoJSON or, in a few packages, only usable as a shapefile. In 2017 and 2018 there are only shapefiles. Each polygon of a delineation is burnt area, also those labelled "Not Affected"; a grading leaves those out.
- **Checked:** on the published map, 19 of the 20 likely difficult areas print the same burnt area as the package, within 0.5 %. The map of the other has no figure that can be read.
- **Missing:** four areas have no finished product; ten could not be built, nine because their package has no burnt area and EMSR316 because the portal serves a web page as its delineation (by its grading it would pass, with 7 % of dry shrub). The pages of EMSR263, 529 and 630 list no area.

**Before 2019 the map cannot be trusted.** CORINE 2018 was made from images of 2017 and 2018. In the windows of those fires, 25 % of the burnt cells are already class 334 (burnt areas), which does not burn here; 12 of the 18 areas rejected then as under half burnable have over half of the window in that class. From 2019 on it is 0.2 %.

| Result | Activated 2019 on | Activated 2017–2018 |
|---|---:|---:|
| Areas searched | 132 | 152 |
| Candidates | 58, in 48 fires | 42, in 21 fires |
| Likely difficult (at least 30 % of dry shrub) | **15, in 14 fires** | 5, unreliable fuel |

Leaving out 2017–2018 altogether, so that none of them takes a place by the 10 km rule, gives 60 candidates and the same 15.

| Area (from 2019) | Place | Country | Event | Dry shrub | Water | Needs the sea |
|---|---|---|---|---:|---:|---|
| EMSR370 AOI01 | Huecija | Spain | 2019-07-13 | 88 % | 16.1 km, sea | no |
| EMSR541 AOI01 | Gonfaron | France | 2021-08-16 | 80 % | 8.5 km | no |
| EMSR539 AOI01 | Castro Marim | Portugal | not printed | 51 % | 7.8 km | no |
| EMSR540 AOI01 | Bilia | Greece | 2021-08-16 | 50 % | 11.5 km, sea | yes |
| EMSR369 AOI01 | Makrichori | Greece | 2019-07-04 | 50 % | 14.6 km, sea | yes |
| EMSR455 AOI01 | Drosopigi | Greece | not printed | 45 % | 5.8 km, sea | yes |
| EMSR579 AOI07 | SanMartin | Spain | 2022-06-16 | 45 % | 12.6 km | no |
| EMSR588 AOI01 | Itea | Greece | 2022-07-04 | 44 % | 4.4 km, sea | no |
| EMSR530 AOI01 | Fokida | Greece | 2021-08-05 | 44 % | 5.4 km, sea | no |
| EMSR373 AOI01 | Lecinena | Spain | 2019-07-23 | 37 % | 29.0 km | no |
| EMSR377 AOI01 | Dualchi | Italy | 2019-08-06 | 37 % | 13.1 km | no |
| EMSR580 AOI01 | Sierra Culebra | Spain | 2022-06-15 | 36 % | 9.8 km | no |
| EMSR516 AOI01 | Agia Eirini | Greece | 2021-07-03 | 35 % | 5.6 km, sea | yes |
| EMSR617 AOI01 | Pedro Bernardo | Spain | 2022-08-05 | 32 % | 24.1 km | no |
| EMSR579 AOI01 | Sierra Leyre | Spain | 2022-06-16 | 31 % | 9.6 km | no |

"Needs the sea" means no fresh water within 30 km.

Likely difficult before 2019, kept apart: EMSR305 AOI01 (La Drova, Spain, 66 %), EMSR252 AOI01 (Haute Corse, France, 50 %), EMSR210 AOI03 (El Campillo, Spain, 46 %), EMSR254 AOI03 (Perena de la Ribera, Spain, 43 %) and EMSR213 AOI04 (Avola, Italy, 31 %). Their windows have no burnt cell of class 334, but the file cannot say whether another class already shows the fire.

- **Near training.** 13 of the 15 are in Greece, Spain or Portugal, countries with training areas. Six have a training window within 50 km and two within 30 km: Sierra Culebra (16 km) and Pedro Bernardo (14 km).
- **What it gives.** With the ten from the first draw, 15 more would have made 25 if all had turned out difficult; [about 31 are needed](#rules-for-choosing-and-using-them-2026-12-25) for 1 ha. The share of dry shrub is a guide, and simulation without aircraft would discard some.

Records: `runs/new-fires-2017-2022-20261226` (inventory, log and report with every candidate).

## The 15 older areas without aircraft (2026-12-26)

The owner asked to simulate the 15 likely difficult areas from 2019 on without aircraft. The five from before 2019 stayed out. This screen assigned no areas to testing or training.

Recipe of [the third pass](#more-training-areas-2026-12-26), unchanged: corrected physics (D-129), 16 cases per area (eight draws of wind and moisture by two of foci), one hour, at least 100 cells where the fire can start, and rule 2. The seeds are new and were written before flying: parent seeds 474000 to 488007.

| Area | Place | Country | Cases over 10 ha, of 16 | Median | Largest | Start cells | Heights | Difficult |
|---|---|---|---:|---:|---:|---:|---|---|
| EMSR370 AOI01 | Huecija | Spain | 14 | 54 | 156 | 518 | IGN | yes |
| EMSR539 AOI01 | Castro Marim | Portugal | 14 | 80 | 295 | 458 | GLO-30 | yes |
| EMSR540 AOI01 | Bilia | Greece | 13 | 50 | 145 | 544 | GLO-30 | yes, needs the sea |
| EMSR580 AOI01 | Sierra Culebra | Spain | 13 | 35 | 241 | 441 | IGN | yes |
| EMSR373 AOI01 | Lecinena | Spain | 11 | 30 | 163 | 403 | IGN | yes |
| EMSR377 AOI01 | Dualchi | Italy | 11 | 70 | 357 | 215 | GLO-30 | yes |
| EMSR530 AOI01 | Fokida | Greece | 11 | 39 | 257 | 363 | GLO-30 | yes |
| EMSR541 AOI01 | Gonfaron | France | 11 | 82 | 407 | 412 | GLO-30 | yes |
| EMSR369 AOI01 | Makrichori | Greece | 10 | 112 | 451 | 378 | GLO-30 | yes, needs the sea |
| EMSR455 AOI01 | Drosopigi | Greece | 10 | 34 | 74 | 541 | GLO-30 | yes, needs the sea |
| EMSR588 AOI01 | Itea | Greece | 10 | 84 | 327 | 303 | GLO-30 | yes |
| EMSR617 AOI01 | Pedro Bernardo | Spain | 8 | 9 | 196 | 552 | IGN | yes |
| EMSR516 AOI01 | Agia Eirini | Greece | 7 | 9 | 80 | 227 | GLO-30 | no |
| EMSR579 AOI07 | SanMartin | Spain | 4 | 3 | 232 | 263 | IGN | no |
| EMSR579 AOI01 | Sierra Leyre | Spain | 2 | 3 | 24 | 182 | IGN | no |

Median and largest are hectares of growth.

- **12 areas are difficult, in 12 fires; 3 of them need the sea.** The owner later [added all 12 to the test](#larger-final-test-2026-12-26).
- EMSR617 passes with exactly 8 cases and EMSR516 stays out with 7: with 16 cases, areas near the limit could change side with other draws. The rule is applied as written.
- **Satellite images:** all 12 difficult areas have a Sentinel-2 scene from before the fire, with the source, dates and cloud screening of `pandion.imagery_acquire`. In 11, one scene fills the window, 14 to 20 days before the activation; EMSR539 takes two. Only the search was made: no colour image was prepared or looked at.
- **Heights:** IGN for the areas wholly in Spain, Copernicus GLO-30 for the rest. No crop has holes, a flat patch of more than 3 cells or a single cell more than 27 m above or below its four neighbours. No window reaches the sea, so no height at sea level could be checked.
- **The builder** reads the two-layer copy of each older package (`experiments/new-fires/scenarios.py`), after checking that the download is the one of the inventory.

**Checked:** 64 recorded cases of four areas of the third pass give the same scenario, seed and growth with today's code. One case of each of the 15 areas, built again in a new process from the same heights, gives the same. The burnt cells and dry shrub of every window are those of the inventory. Records: `runs/new-fires-2017-2022-20261226/growth` (seeds, growth by case, heights and scripts).


## Larger final test (2026-12-26)

D-163 adds all 12 older difficult areas to the ten from the first draw, before the result of the D-162 training is known. EMSR369, EMSR455 and EMSR540 need the sea. EMSR516 and both areas of EMSR579 stay out. The 22 areas have 32 cases each, for 704 cases. Each new area uses eight fresh draws of wind and moisture by four of the starting foci, with the corrected physics of D-129. The original cases were copied byte for byte.

For the additions, the catalogue pins the original CEMS download, its two-layer GeoJSON copy, and the CORINE extract by SHA-256. The normal builder accepts the two-layer copy as its package input. The older entries use the inventory's area rasterized at 100 m as their reference area. Keep the original ZIP beside the inventory so the conversion can be checked.

Criterion 7 measures distance between window centres. All 22 pass in the check against used windows and each other, and no windows overlap. These pairs have less than 10 km between their edges. Distances in the table are in the pairs' shared UTM zone.

| Final area | Other area | Centres (km) | Edges (km) |
|---|---|---:|---:|
| EMSR580 AOI01 | EMSR837 AOI06 | 14.917 | 9.548 |
| EMSR817 AOI01 | EMSR900 AOI03 | 11.513 | 6.198 |
| EMSR817 AOI01 | EMSR538 | 12.320 | 6.738 |
| EMSR540 AOI01 | EMSR673 AOI01 (final test) | 12.220 | 8.209 |

The success rule still uses only cases that grow by more than 10 ha without aircraft. Success means a mean network-minus-rule difference over areas of at most −1 ha and a whole 95 % t interval below zero. For a real 1 ha advantage and a spread of 2 ha between areas, the approximate chance that the interval excludes zero rises from 30 % to 61 %. The −1 ha mean requirement also applies when declaring success.

In the 384 new cases, 276 grew by more than 10 ha without aircraft. All 12 areas still count. EMSR377 has the fewest deciding cases, 9 of 32.

All 12 new images use pre-fire Sentinel-2 scenes, the same search and cloud mask as the original ten, and 8 pixels per cell reduced to 4. EMSR539 uses two scenes from the same day. At both resolutions, all 384 new case grids match their images and the composites have no unfilled pixels. The image pack and the contact sheet of the 12 additions are in `runs/final-test-22-images-20261226`.

The test is still closed and opens once. Records for the additions are in `runs/new-fires-2017-2022-20261226/larger-test`. The updated case pack is `runs/final-test-22-20261226`.

## Command

```sh
experiments/new-fires/run.sh     # PYTHON and OUT can be set; needs only numpy
experiments/new-fires/run.sh --period 2017-01-01 2022-12-31 --also-used runs/new-fires-third/inventory.json --clc2018 /path/to/U2018_CLC2018_V2020_20u1.gpkg
```

`--period` reads the former portal, for activations before 2023; `--also-used` applies the 10 km centre-distance rule to areas from an earlier inventory, such as the third pass.

### CORINE from a local file

The service answers 403. A refused request (a 4xx status other than 408 and 429) is not repeated, and the error names `--clc2018`; other failures are tried six times. So both `inventory.py` and `cems_catalog fetch-landcover` can read the CORINE 2018 vector GeoPackage (`U2018_CLC2018_V2020_20u1.gpkg`, 8.9 GB, EPSG:3035) instead:

```sh
experiments/new-fires/run.sh --clc2018 /path/to/U2018_CLC2018_V2020_20u1.gpkg
python -m pandion.cems_catalog fetch-landcover --activation EMSR921 --clc2018 /path/to/U2018_CLC2018_V2020_20u1.gpkg
```

- The official download is the Copernicus Land Monitoring Service's ([CLC 2018](https://land.copernicus.eu/en/products/corine-land-cover/clc2018)), and needs a free EU Login account.
- The file used here is a copy on [Zenodo, record 11549846](https://zenodo.org/records/11549846) (CC BY 4.0, MD5 `bab40dd61531320f69921137fe68491f`). It names the service as creator, but it is not the official download.
- An extract made from a file records its name, MD5 and record, and so does the provenance of a scenario built from it. Extracts from the service are unchanged.
- The pinned extracts of the catalog cannot be reproduced byte for byte from a file: keep them. An existing extract is not replaced.
- A polygon belongs to a box when its WGS84 vertices, joined by straight segments in longitude and latitude, meet the box (`pandion/clc_gpkg.py`).

**Checked against the service (2026-12-25).** The 22 areas of the catalog whose fuel had been downloaded from the service were read again from the file and their scenarios built both ways:

| | Result |
|---|---|
| Polygons | the same 23,167 and 367 water bodies, with the same class and in the same order |
| Fuel and water grids | equal in all 1,423,576 cells of 100 m |
| Refill points | the same; in 6 areas one coordinate changes by 1 cm or one surface by 0.01 ha, by rounding |
| Outlines | within 0.2 mm in 17 areas; a few polygons drawn again in EMSR921 and in AOI06, AOI07, AOI16 and AOI17 of EMSR837 |
| Time | 2 to 11 s per area |

The largest redrawn outline moves 20 ha between two kinds of farmland in EMSR921; the others change the area of a polygon by about 0.1 ha or less. In four areas a ring that touches itself comes as two. So the copy is not the same edition to the last vertex, although it gives the same fuel and water here. Records: `runs/new-fires-20261224/corine-file`.

The inventory rejects an area if its AOI layer contains non-finite JSON numbers. It records the error for that area and continues.
