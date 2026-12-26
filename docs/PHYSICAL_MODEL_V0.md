# Sources of the fire, water and aircraft figures

Where each number of the simulator comes from and what it does not support. Reviewed on 2026-12-26. The name of the file is older than most of it. What the simulator does with these figures is in [ARCHITECTURE.md](ARCHITECTURE.md#simulator).

**Published figures do not validate the simulator.** They make its assumptions traceable.

## Fire

- **Model:** Rothermel surface fire with the 40 fuels of [Scott and Burgan (2005)](https://research.fs.usda.gov/treesearch/9521), computed by [Pyretechnics](https://github.com/pyregence/pyretechnics) 2026.8.10. It is the conventional model of standard tools, accepted as it is (D-109). Equations: [Rothermel (1972)](https://research.fs.usda.gov/treesearch/32533) and [Andrews (2018)](https://research.fs.usda.gov/treesearch/55928).
- **From cell to cell:** the fire takes the shortest time over eight neighbours. This is Pandion's approximation and not the method of Pyretechnics.
- **Wind** is at flame height, as east and north components that point where the air goes.
- **Known error (D-128):** the library gives the speed along the ground, and the three solvers (`fire_standard`, `pilot_simulation`, `geographic_integrated`) divide the horizontal distance by it. Fire crosses a cell √(1 + s²) times too fast on a slope s in the direction of travel: 4 % at 0.3 and 16 % at 0.6. `fire.spread_distance: "along_slope"` corrects it (D-129). The default keeps every published result as it was.
- **How long a cell burns:** at least the residence time of [Anderson (1969)](REFERENCES.md#real-time-observation-and-base-imagery-consulted-2026-10-02) and the time its front takes to cross it (D-49, D-67).
- **Cell size:** results depend on it. On uniform ground, 25 m cells gave between 4 % less and 19 % more area than 5 m ones. Uneven terrain was not tested.

## Water

The source is a [Canadian guide to drop effectiveness](https://publications.gc.ca/collections/collection_2023/rncan-nrcan/Fo123-2-35-2023-eng.pdf) (McFayden et al., 2023), for open grass.

| Rule | Figure | Decision |
|---|---|---|
| One drop holds 100 m of front, one cell | Up to 1,000 kW/m | D-74 |
| Three drops hold it | Up to 3,200 kW/m | D-76 |
| A stronger front is only delayed | The time to heat and boil 6,137 L for each drop | D-78 |
| Held means held until the end of the hour | The guide's own criterion is one hour | D-74 |
| Drops on burning cells hold with the same limits | An extension of this project, without a source | D-105 |

- **It is a theoretical guide,** made from an energy balance. It assumes that every drop lands on target. [Field records](RELATED_WORK.md#is-our-water-rule-reasonable) say that more drops are needed.
- **It is not for Mediterranean shrub,** and no source for it was found.
- **Failed drops** can be added to test how much this matters (D-130).

## Aircraft

A CL-415 that scoops water.

| Quantity | Reference | In the simulator |
|---|---:|---|
| Tank | 6,137 L ([guide](https://publications.gc.ca/collections/collection_2023/rncan-nrcan/Fo123-2-35-2023-eng.pdf), [operator](https://www.avincis.com/wp-content/uploads/2024/11/A4-CL-415-Specifications-Flyer-Low-Res.pdf)) | The same; a drop always empties it |
| Cruise, full and empty | 150 and 165 knots indicated | 80 m/s in every flight (about 156 knots), as ground speed and without wind |
| Refill cycle | The guide adds 3 minutes to each cycle | 180 s, after flying to the water |
| Drop speed and height | 105–115 knots, 100–150 ft | Not used |
| Where it can scoop | Depends on the water body | At least 10 ha and 1.3 km long, or open sea (D-70, D-151) |

Indicated speed is not ground speed, so 80 m/s is a round approximation. Take-off, approach, turns, wind, fuel and airspace are left out.

## The first formula

The invented scenarios of September 2026 used a formula of their own and Anderson's short grass (FM1), implemented in `pandion.rothermel` and `pandion.fire`. It is kept for [those simulators](history/SYNTHETIC_SIMULATORS.md) and no result in the README uses it.

`pandion.rothermel` implements Andrews (2018), table 3, for one size class of dead fuel, with Albini's adjustments included in that table. Its only fuel is **Anderson FM1, short grass**: 0.74 short tons/acre of one-hour dead fuel, 1 ft bed depth, 3,500 ft⁻¹ surface-area-to-volume ratio, 12% dead-fuel moisture of extinction, and 8,000 Btu/lb heat content. The table's common particle-density and mineral values (32 lb/ft³, total 0.0555, effective 0.01) are used. [Anderson (1982)](https://doi.org/10.2737/INT-GTR-122); [Andrews (2018), section 3.1.1, table 3, and section 6](https://research.fs.usda.gov/treesearch/55928).

The input wind is **midflame wind**, not a station or forecast wind without transformation. The code calculates the no-wind/no-slope rate in source imperial units and converts the output to m/s. It combines wind and upslope factors by the vector treatment and uses the elliptical point-ignition directional rate from Andrews section 6. The grid's half-edge travel-time and shortest-path treatment is an additional numerical approximation. The figure-16 FM1 reference at 6% moisture and 4 mi/h midflame wind is about 66 ft/min; the implementation gives 66.76 ft/min. This checks one published example approximately, not independent physical validation. No wind-speed cap is applied; this is explicit because the source discusses the cap's effect and warns about underprediction.

For the fixed homogeneous 600 s sensitivity case, affected area was 3.0, 2.0, 1.8125, 1.63, and 1.655 ha at 100, 50, 25, 10, and 5 m respectively (run on 2026-09-27 with `python3 -m pandion.sensitivity`). The 100 m result differs sharply from finer grids; 10 to 5 m changes by +1.53%. This is evidence for one synthetic case only. The 8-neighbour lattice and full-cell area count still need comparison with a finer or alternative propagation scheme and varied wind, moisture, and terrain before fixing resolution.

The seven-case follow-up (`python3 -m pandion.sensitivity --varied`, 2026-09-27) changed the 25 m to 5 m affected-area estimate by between −3.94% and +19.05% of the 5 m estimate. The largest percentage difference was the calm case, where only a few cells burned by 600 s. Wind reversal produced mirrored areas; lower moisture increased spread. These cases expose grid dependence and do not establish a universal acceptable resolution. The source audit in [VALIDATION_EMSR578.md](history/VALIDATION_EMSR578.md) identifies observed perimeters but cannot validate this FM1 model with the currently available inputs.
