# New fires: which ones could Pandion use?

Criteria written on 2026-12-24, before looking at any candidate. **Status: first pass done; the fuel is pending because the CORINE service is not answering.**

## Why

The two reserved fires have been opened ([RESERVED_TEST.md](RESERVED_TEST.md)) and cannot serve as a test again. Whatever the [generalisation check](GENERALISATION_PLAN.md) says, more difficult fires are needed: to confirm the advantage of D-107 on new ground, or to train on more variety. The search covers all of Europe, because few unused fires are left in mainland Spain.

This is only an inventory. No aircraft, network or rule flies over a candidate, and none is assigned to testing or training until the owner decides.

## Criteria

Source: wildfires in the public Copernicus Rapid Mapping catalogue (2023 on, EMSR656 and later) in Europe, between 10° W and 30° E, where CORINE 2018 gives the fuel. Each mapped area is judged with the scenario builder and the 4 km window that the current fires use. It is a candidate if:

1. It has a finished burnt-area product: the first delineation or, without one, the grading.
2. The burnt area is at least 300 ha.
3. The area is at least 4 km wide and tall, and its window holds at least 100 burnt cells (1 ha each).
4. At least half of the window is burnable.
5. Two separate ignitions fit in it, by the rule of the current family.
6. A CL-415 can scoop from fresh water mapped by CORINE within 30 km. The sea does not count yet.
7. Its window is at least 10 km from every fire already used, the reserved ones included, and from any candidate accepted before it. EMSR667, EMSR682, EMSR887 and EMSR905 were rejected in D-75 and stay out.

**Likely difficult:** at least 30 % of the window is dry shrub (fuel model SH5). Difficult means growth above 50 ha without aircraft, and that needs a simulation; the share of dry shrub is known from the map alone. In the 42 areas already used, 66 % of the cases are difficult above that share (15 areas) and 9 % below it (27 areas). The threshold was chosen on those same areas, so it is a guide, not a validated predictor.

## First pass (2026-12-24)

Of 131 wildfires in the catalogue, 15 are outside the search box and 16 were used or reviewed before. The other 100 have 134 mapped areas:

| Result | Areas |
|---|---|
| Pass every criterion that does not need the fuel | 84, in 73 fires |
| Burnt area under 300 ha | 42 |
| Under 100 burnt cells in the window | 4 |
| No finished burnt-area product | 3 |
| Within 10 km of a fire already used | 1 |

Of the 84, 43 are in Greece, 9 in Spain and 8 in Portugal; 15 have only a grading product. They are not candidates yet: burnable ground, room for two ignitions, water, distance between them and dry shrub need CORINE. Its public service (EEA) answers 403 to every request since at least 20:25, so the command tries again every half hour.

Not checked by this inventory: terrain, satellite images, weather and the real growth without aircraft.

## Command

```sh
experiments/new-fires/run.sh     # PYTHON and OUT can be set; needs only numpy
```
