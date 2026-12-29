# Roadmap

What Pandion is for, where it stands and what comes next. No dates or results are promised. Reviewed on 2026-12-29.

## Where it stands

- **Question:** can a network decide where to drop water better than a good written rule, inside a conventional fire simulator?
- **Answer so far:** it is not shown. The three networks of the main configuration (D-107) do about as well as a two-line rule on every set of fires ([results](EVALUATION.md#where-the-evidence-stands)). Three more, trained twice as long with the corrected physics and more areas, [tie with it too](NEXT_TRAINING.md#step-3-in-detail).
- **There is room to do better.** Orders fixed in advance, found over several possible hours, burn 4.2 ha less than the rule [2.6, 6.2] in hours that the search did not see ([ceiling](../experiments/ceiling/README.md#can-fixed-orders-gain-without-the-exact-weather)). With the corrected physics [the room remains](../experiments/ceiling/README.md#is-the-room-still-there-with-the-corrected-physics).
- **Out of scope** (D-108, D-109): validation against real fires, rekindling, crown fire and spotting. Nothing here says how a real fire would behave.

| Stage | Status |
|---|---|
| 0. Reproducible data and simulator | Done for the current families. The physical evidence it once asked for is out of scope |
| 1. One aircraft on invented maps | Closed on 2026-09-29. [Record](history/ROADMAP_STAGES_0_1.md) |
| 2. Two aircraft on real maps | **In progress** |
| 3. More kinds of resources | Not started |

## Next

The order, the cost and the criterion of each step are in [NEXT_TRAINING.md](NEXT_TRAINING.md). The owner decides each training.

1. **How long to train: decided, 500 updates.** They burn 2.1 ha less than 250 on the selection fires, with the same sign in three seeds (D-159).
2. **Training on corrected fires: done, and it did not succeed.** With the physics corrected (D-129), 23 more areas (D-153, D-155) and new learned maps, three networks [average 0.07 ha more than the rule](NEXT_TRAINING.md#step-3-in-detail) on the selection fires; the criterion asked for 1 ha less. The networks of step 1 [keep a lead of 1.1 ha there](../experiments/corrected-family/README.md#why-is-the-lead-of-step-1-not-there), on fires that cannot confirm it. A full review on 2026-12-26 corrected what it found, and [the training from that baseline](NEXT_TRAINING.md#result-of-step-5-2026-12-27) met its criterion: 0.79 ha less than the rule on ten areas set apart, t [−3.19, +1.61]. That is a reason to go on, not a proof. Then two trainings that [try out every decision](NEXT_TRAINING.md#step-7-in-detail), the second [also with other weather and new fires](NEXT_TRAINING.md#step-8-in-detail), burned 0.9 ha less than that one and 1.7 less than the rule, t [−4.00, +0.60] for the second. That recipe is the one to go on from (D-171). The next trainings also start from scratch: the networks have to learn by themselves, not from a rule (D-168).
3. **The final test,** once, on 22 new difficult areas that nobody has flown, with a [criterion written before](NEW_FIRES.md#rules-for-choosing-and-using-them-2026-12-25) and a [program that opens it only once](../experiments/final-test/README.md). The networks are fixed and the program is rehearsed (D-172); the owner decides when to open it.

## Open questions of stage 2

- **Does a network beat `finish_limited_heuristic`?** It is the reference since D-146. Not established so far on fires outside training. The latest networks burn 1.7 ha less on average on ten areas set apart, but the interval includes zero.
- **One network or one for each aircraft?** [No difference shown](../experiments/teams/README.md#results) with two seeds on ten areas: +0.21 ha for separate networks, t [−2.24, +2.67]. One network stays (D-166).
- **Do networks memorise their fires?** The experiment ended [without a clear answer](GENERALISATION_PLAN.md#result-2026-12-25-not-clear), and it will not be repeated.
- **Do networks hold when drops fail, the wind is stronger or an aircraft is lost?** The rules [keep their order](EVALUATION.md#does-the-finishing-rule-survive-other-conditions-d-130-and-d-132-2026-12-25); for the networks of step 5, [no change is shown](EVALUATION.md#do-the-networks-hold-in-other-conditions-2026-12-27) in any of 15 conditions. The intervals are wide, and the worst sign is with wind × 1.5.
- **What does each aircraft do?** The [tool](EVALUATION.md#per-aircraft-activity) is ready; the flights on all the development scenarios are not done.

**Stage 2 ends** when the evidence says whether a network, and coordination between two aircraft, improves the result, or that it does not.

## Stage 3: more kinds of resources

- Reconnaissance drones, with real coverage and delay, to measure what information is worth.
- Ground crews, once access and work rates have sources.
- One decision maker against several, with the same budget.

Each new resource needs its own tested behaviour and a measured contribution.

## Left for later

A desktop application, many aircraft at once, ember transport, airspace rules, a simulator on the GPU and any operational use.
