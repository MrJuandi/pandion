# How much less could burn?

On the same terrain, with the same weather, aircraft and water model, how much less area can burn in one hour if the
orders change? The search starts from the [finishing rule](../rules/README.md) (D-131 in the [decision record](../../docs/DECISIONS.md)).
It repeats the whole hour, changes one order at a time and keeps a change if the final area falls or stays the same.

This is a measurement, never a controller. Each change is kept because the whole hour was flown with it, wind included,
so nobody could fly the result. The owner has excluded controllers that simulate the future: the fire formula moves the
fire and never reaches the one who decides (D-91), and nothing is simulated at decision time (D-100). The plans are not a
training target either, because a network that copied them would be learning from decisions taken with the future known.
What they give is a distance: how much a better controller could still be shown to gain.

## Run the experiment

From the repository root, use the project environment with the geographic simulator dependencies installed. Set
`FAMILY` to the geographic family directory and `SCENARIOS` to a JSON list of scenario IDs from the allowed training fires.
The example uses two aircraft and 90 tries per scenario. Use the same family and fleet size in the first two steps.

```sh
mkdir -p runs/ceiling
python -m experiments.ceiling.search --family "$FAMILY" --activations EMSR578 --growing "$SCENARIOS" \
  --tries 90 --seed 0 --fleet 2 --workers 1 --output runs/ceiling/search.json
python -m experiments.ceiling.explain --family "$FAMILY" --input runs/ceiling/search.json \
  --fleet 2 --workers 1 --output runs/ceiling/explained.json
python -m experiments.ceiling.tell --input runs/ceiling/explained.json
```

1. **Search** writes one row per scenario. Areas are in hectares. `initial` is the area already reached at the start,
   `urgent` is the finishing rule, `direct` is the direct-attack rule and `best` is the smallest area found.
   Each entry in `curve` gives the try number (starting at 1) and the new area when it strictly improves. Between
   entries the best area stays the same; before the first one it is the area of the finishing rule.
2. **Explain** replays the reported areas and rejects reserved fires, unknown scenarios and area mismatches.
   It keeps only rows that beat the finishing rule and repeatedly tries deleting one override at a time, keeping a
   deletion when the flight still burns at most the recorded `best`. The output gives the reduced `plan`, its
   `pruned_area`, and the area with each kept override flown `alone`. At each decision in the reduced flight, `log`
   gives elapsed seconds, whether the order changed or waited, the number of candidates, and features of the
   chosen and rule targets. At changed decisions it also records features for the other burning candidates,
   excluding the rule target. The rule's choice is recomputed in that same observation.
3. **Tell** groups changed orders into the first 4 decisions, decisions 5 to 12, and later decisions. It shows waits,
   choices of burning cells among paired drop orders, paired means, and how often the chosen cell's value was
   higher or lower. Age, brightness and prior drops are compared only when both targets are burning. The rank is
   the fraction of burning alternatives below the chosen cell, counting ties as half. The chosen cell contributes
   its own tie when it is in that set. Ranks use decisions with at least two alternatives and are reported as
   mean plus or minus descriptive standard error. A dash means no comparisons were available.

A plan key is a zero-based decision index across the fleet. Only moments with water on board and at least one
candidate count. A cell is `[row, column]` with rows increasing north and columns east. `null` waits, and an
unavailable planned cell falls back to the rule. Removing an earlier override can change which later observation
an index refers to. Along-wind and cross-wind positions are measured in cells from the centre of the observed
burning cells. Nearby burning cells are counted in a five-by-five square around the target, excluding the target.

## Limits

The random local search finds an achievable simulated area. The minimum may be lower. With the same seed and
settings, more tries can lower the area further or leave it unchanged. The starting rule affects which plans the
search finds. Deleting single overrides does not check all subsets or isolate an order's causal effect from the
later decisions it changes. The rank summaries describe these searched flights and carry no inference about new
fires or field performance.

## Results

Being measured
