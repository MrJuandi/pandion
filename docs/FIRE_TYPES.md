# Easy and difficult fires, and who does better in each kind

What makes a fire easy or difficult here, which kinds of fire there are, and in which of them the networks beat direct attack and in
which they lose. Nothing was trained or flown for this: `experiments/fire-types/analyse.py` joins the characteristics recorded on
2026-11-24 ([history](EVALUATION_HISTORY.md#scenario-difficulty-and-clusters-2026-11-24)) with the flights recorded since.

- **Fires:** the 1,368 cases with two aircraft and one hour. 312 of them come from mapped areas that the networks never saw (EMSR837
  and EMSR590), 128 from the areas used to choose the weights, and 928 from the training areas. The reserved fires are not included.
- **Networks:** the three of the main configuration (D-107). Their area is the mean of the three.
- **Rules:** *direct attack* drops on burning cells only; the *finishing rule* also prefers a started cell to a new one (D-131).
- **Areas** are burned hectares, mean per case. Intervals are 95 %, resampling mapped areas, and are left out below five areas.

## What makes a fire difficult

The class comes from the share of the growth that the fair rule avoids. That rule is not one of the controllers compared here, but it is a
relative of the other two rules, and its luck in a case resembles theirs more than that of the networks. The class can therefore favour the
networks a little, and the main comparisons are repeated below with classes known before flying.

| | No growth | Easy | Medium | Difficult |
|---|---|---|---|---|
| Rule | up to 2 ha without aircraft | 75 % or more avoided | 25–75 % | under 25 % |
| Cases | 361 | 212 | 331 | 464 |
| Growth without aircraft (ha) | 0.4 | 19 | 43 | 128 |
| Intensity at the foci (kW/m) | 348 | 867 | 1,971 | 4,815 |
| Rate of spread (m/min) | 2.3 | 6.3 | 8.1 | 14.0 |
| Shrub around the foci | 26 % | 38 % | 42 % | 56 % |
| Moisture of the dead fuel | 10 % | 8 % | 7 % | 6 % |

How well one characteristic alone separates the difficult cases from the easy ones (AUC: 0.5 says nothing; 1, or 0 in the opposite direction,
separates them all): intensity at the foci 0.93, rate of spread 0.80, shrub 0.71, number of foci 0.67, dead fuel moisture 0.36, undergrowth in
woodland 0.34. The wind (0.48), its turn (0.44), the slope (0.59) and the distance to water (0.59) say little.

A difficult fire is above all **an intense one, in dry shrub**. That is partly a property of the model: a drop holds a cell only up to a certain
intensity ([D-74, D-76](DECISIONS.md)). The wind of these cases varies little between groups (means of 2.2 to 2.7 m/s), so this does not say that wind
does not matter in general.

## The kinds of fire

The five groups of 2026-11-24 were made from vegetation, weather, terrain and foci, without any result. The fifth, dry shrub, holds 85 % of the
growth, so it is split again here with 14 of the 16 characteristics and the same way of choosing how many parts: the number whose groups
change least when a fifth of the fires is left out. Five parts won, but they are less stable (agreement of 0.66 on average and 0.46 at worst,
where 1 is the same groups) than the first five groups (0.92 and 0.73). Read C5a–C5e as regions of a continuum, not as separate species.

| Group | What burns | Cases | Intensity (kW/m) | Growth (ha) | Difficult |
|---|---|---|---|---|---|
| C1 | Litter and bare ground, flat | 192 | 523 | 9 | 10 % |
| C2 | Moist shrub | 393 | 903 | 11 | 18 % |
| C3 | Undergrowth in woodland | 242 | 1,444 | 11 | 11 % |
| C4 | Grass | 76 | 311 | 42 | 7 % |
| C5a | Dry shrub with litter, little wind | 87 | 3,873 | 76 | 82 % |
| C5b | Dense shrub | 93 | 3,857 | 94 | 77 % |
| C5c | Dry shrub and grass, gentler slopes | 90 | 2,885 | 94 | 52 % |
| C5d | Dry shrub on steep slopes | 91 | 4,307 | 96 | 68 % |
| C5e | Extreme: 3 % moisture, 28 m/min | 104 | 9,814 | 323 | 85 % |

## Networks against direct attack

Negative numbers mean that the networks burn less.

| Group | Unseen areas: cases | Networks − direct attack | Growth avoided, direct attack → networks | Training areas: cases | Networks − direct attack |
|---|---|---|---|---|---|
| C1 | 96 | +0.04 | 59 % → 59 % | 96 | +0.08 |
| C2 | 72 | +0.02 [−0.16, +0.10] | 95 % → 94 % | 281 | −1.31 [−2.36, −0.52] |
| C3 | 71 | −0.15 | 87 % → 88 % | 171 | −0.68 [−1.32, −0.18] |
| C4 | 4 | 0.00 | 100 % → 100 % | 68 | −0.66 |
| C5a | 3 | +0.11 | 57 % → 57 % | 84 | −5.49 [−7.90, −2.00] |
| C5b | 12 | −1.64 | 16 % → 18 % | 69 | −7.45 [−13.41, −2.75] |
| C5c | 26 | −1.41 | 29 % → 31 % | 50 | −4.12 [−5.31, −1.25] |
| C5d | 12 | −2.03 | 14 % → 18 % | 35 | −3.43 [−7.13, +0.10] |
| C5e | 16 | −0.94 | 9 % → 10 % | 74 | −3.60 [−7.33, +0.46] |

| Difficulty | Unseen areas: cases | Networks − direct attack | Better / equal / worse | Training areas: cases | Networks − direct attack |
|---|---|---|---|---|---|
| No growth | 101 | +0.01 [0.00, +0.03] | 0 / 98 / 3 | 244 | +0.01 [−0.01, +0.02] |
| Easy | 38 | +0.10 [−0.04, +0.27] | 1 / 33 / 4 | 149 | +0.06 [−0.05, +0.18] |
| Medium | 97 | −0.16 [−0.99, +0.59] | 25 / 47 / 25 | 204 | −0.13 [−1.12, +0.99] |
| Difficult | 76 | −1.19 [−1.99, −0.71] | 46 / 11 / 19 | 331 | −6.27 [−8.25, −4.50] |

- **Where the networks gain:** the difficult cases, almost all in dry shrub. Between the five parts of dry shrub the cases are too few to
  choose one: on the unseen areas C5b and C5d are 12 cases each, from one mapped area.
- **No better than direct attack:** everything easy or that does not grow. In moist shrub, woodland and grass direct attack already avoids most of
  the growth of the unseen cases (87 to 100 %). In litter it avoids 59 % and the networks the same.
- **The advantage shrinks outside training, and that alone is no sign of memorising.** In the difficult cases it goes from −6.27 ha in the training
  areas to −1.19 ha in the unseen ones. The finishing rule has no weights to memorise with, and its advantage over direct attack shrinks as much,
  from −5.16 to −0.21. So most of the change may come from the fires themselves. The [generalisation experiment](GENERALISATION_PLAN.md) measures memorising directly.
- **The mean hides large errors in both directions.** The networks burn 45 ha less in `emsr583-03-mf02` (training) and 52 ha less in
  `emsr457-00-mf01` (selection), but 91 ha more in `emsr597-06-mf00` and 56 ha more in `emsr458-02-mf00` (both training). The worst unseen case is
  `emsr837_aoi07-06-mf01` (+39 ha: one network ends at direct attack's area, one burns 2 ha less and one 118 ha more). The largest losses are
  extreme fires (C5e) that direct attack does stop in part.
- **Only the intensity tells something beforehand:** among the cases that grow over 10 ha, the more intense the fire, the more the networks gain. It is the only characteristic with the
  same sign and at least 0.25 of rank correlation in the three sets (−0.25 to −0.33).

How much better the best orders found are in each kind of fire is in [experiments/ceiling](../experiments/ceiling/README.md#in-which-fires-is-there-room): nothing in the easy ones, 18 % in the medium ones and 11 % in the difficult ones.

## Networks against the finishing rule

Against the better rule there is no established difference, and its sign depends on how "difficult" is defined. The same number of cases, the
most difficult by three definitions, networks minus finishing rule in hectares:

| Difficult cases chosen by | Known before flying | Unseen areas (76) | Training areas (331) |
|---|---|---|---|
| Share of the growth that the fair rule avoids | no | −0.98 [−1.98, +0.26] | −1.11 [−2.02, −0.33] |
| Intensity at the foci | yes | −0.88 [−2.03, +0.65] | +0.33 [−0.43, +1.22] |
| Growth without aircraft | yes, by simulation | −1.05 [−2.30, +0.31] | −0.11 [−1.15, +0.92] |

By group the differences are small or rest on single cases. In steep shrub the networks burn 2.03 ha more in training [+0.66, +5.27], but 0.93
without one case (`emsr704-07-mf00`, +39 ha), and 0.70 less in selection; a t interval over the seven training areas includes zero. The −5.75 ha of C5e in the unseen areas come almost entirely from
`emsr837_aoi07-06-mf01` (−83 ha). Without that case, the mean over all the unseen cases goes from −0.29 to −0.03 ha.

## Limits

- The unseen cases come from two activations, and most groups there from one: they show where to look, they do not prove a difference by group.
  Only moist shrub and the difficulty classes cover enough mapped areas there for an interval.
- The cases of a mapped area, 32 in most, share one window of 4 × 4 km. There are 10 different terrains in the unseen set, 4 in selection and 29 in training.
- There are 9 groups and 4 classes in three sets: among so many comparisons, some interval leaves zero out by chance. Corrected for the 32 of this
  page with an interval (Holm), only two remain, both networks against direct attack in training: the difficult cases and moist shrub. Of those two, only the
  difficult cases also hold with t intervals over areas, which are safer with few areas. The −1.19 ha of the difficult unseen cases is a lead, not a result.
- An independent recomputation of this page from the recorded flights (2026-12-25) gave the same means and counts, and found the overstatements that
  this version corrects.
- The class uses a rule's result, so it can only be known after flying. The groups can be known before.

## Repeating it

```text
python experiments/fire-types/analyse.py --runs runs --table runs/fire-types/scenarios.csv
```

The file has one row per case: area, set, group, difficulty, 14 characteristics, burned area without aircraft, with each rule and with each network, and
the differences. It reads recorded flights that are not in Git ([which ones are kept](REPRODUCING.md)).
