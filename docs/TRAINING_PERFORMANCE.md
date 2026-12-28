# Training performance investigation

Date: 2026-10-05. Initial source inspected: `4c56a22`. Scope: geographic PPO, with the older synthetic PPO path inspected for comparison. The initial investigation is followed here by the implemented D-71 acceleration and its measurements. Neither phase establishes long-run policy quality.

## Integration with current main

This change is integrated with `7d969f8`, which already includes D-64–D-68: a CPU model-copy rollout pool, optional forced-step skipping, no image checkpointing by default, augmentation, slot raw features, best-checkpoint selection and corrected front observations. It was then rebased onto `ca9e05e`, which adds D-69 (causal `burning` state, stepped episodes scored at the horizon) and D-70 (screened CL-415 refill points); both change environment behaviour, not the collectors, and the batched collector uses the same `GeographicTrainingEnv`. D-71 adds central-device batched inference as an additional mode. `--rollout-envs 1 --rollout-workers N` retains the existing collector; `--rollout-envs N` for N > 1 uses the new collector with CPU episode owners. The serial defaults are now `--rollout-envs 1 --rollout-workers 1`; zero workers is also accepted for local simulation. Batched collection and deterministic periodic selection support the existing options without changing their configuration.

**The timing tables below predate this integration.** They describe the implementation developed from `4c56a22`, with checkpoint chunks of 8 and the earlier observation/action semantics. The 35.3% result is not a comparison against current main, and D-72's prototypes do not override the upstream checkpoint default. Preserve their source/configuration hashes when using that evidence. Re-running the disposable historical scripts on the updated tree creates a new experiment rather than reproducing the old timings. The downsample metadata issue reported below likewise describes the earlier local derivative; upstream D-64 now provides its own downsampling path.

Post-integration verification ran `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v`: **320 tests in 40.313 s, OK, four skipped** for absent external/local data. Coverage includes augmentation, slot features, forced-step skipping, all-forced episodes and reuse of the collector for periodic best-checkpoint selection. The two-update MPS CLI below was exercised again with eight environments/four workers, original 320×320 RGB/thermal inputs and checkpoint chunks of 8. Its update logs were 11.7 s and 9.6 s; final loss was 0.149616, all 44 saved tensors were finite and development evaluation rejected zero orders. These are integration checks, not a controlled speed or policy-quality comparison against `7d969f8`. After the rebase onto `ca9e05e` and the mixed-shape grouping, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests` ran 331 tests, OK, four skipped; the MPS CLI was not re-run. Artifacts are ignored under `runs/pr-integration-20261005/cli/`.

## OpenBLAS threads in parallel evaluation

On 2026-12-27, `pandion.headline_eval evaluate` with six workers ran **5.80× faster** (median of three paired runs, range 5.61–5.98×) with the one-thread default than on main `de699b2`, with neither thread variable set at launch. All six result row digests matched. The test used 30 corrected-baseline development scenarios and the seed-42 update-700 checkpoint on an M3 Pro on battery in Low Power Mode (NumPy 1.26.4, PyTorch 2.14.0).

In one paired run, `pandion.fleet_metrics` on six development cases with three workers ran 3.63× faster with identical rows. With one process, the same default took 4.39× as long for a dense 2,048 × 2,048 float32 multiply and 1.15× as long for the learned-speed network forward pass on 65,536 feature rows. A synthetic least-squares step on 16,384 × 512 float32 features ran 1.28× faster. These single-process ratios use medians of three trials with ten calls per trial.

The training scripts already select one OpenBLAS thread through `OMP_NUM_THREADS=1`, so this change gives them no training speedup.

## Findings and recommendation

The recent image/thermal, recurrent, parametric, two-aircraft runs already use Apple MPS. Their recorded update durations explain the reported hours of training. Merely enabling the GPU is not a new acceleration for those runs.

The initial implementation recommended **eight environments with four persistent CPU workers**, while keeping its existing 320×320 image/thermal input, recurrent model, two-aircraft actions and PPO budget. Five development updates took **54.29 s versus 83.92 s before those changes**, a 35.3% reduction (1.55× throughput) on this M3 Pro. This is a short historical measurement, not a forecast for a full campaign or a comparison against newer main.

The original investigation also measured approximately **1.8× throughput** from reducing image sampling from 8 to 4 pixels per simulation cell. The physical grid stays 40×40 at 100 m; the image changes from 320×320 to 160×160. That separate alternative requires fresh compatible weights and a policy-quality comparison. This change does not alter the chosen imagery; upstream D-64 exposes downsampling separately.

Success should mean **less wall-clock time to a predeclared validation quality**, not only fewer seconds per update or lower PPO loss.

## Implemented acceleration (D-71)

`--rollout-envs` batches policy decisions from independent episodes on the parent accelerator. `--rollout-workers` optionally assigns simulation and input construction to persistent spawned CPU processes, with one PyTorch CPU thread per worker. Typed arrays and scalar outcomes travel through pipes; full observations and replays stay with their episode owner. There is one GPU model, with frozen weights throughout collection, independent recurrent states, and complete episodes returned in scenario order. The episode budget is unchanged. Active episodes whose input or mask shapes differ (for example a tactical window clipped by a small incident grid) are evaluated in separate forward passes instead of failing. Whether a step is forced is decided by the episode owner, so the backend's `skip_forced` setting is the only one that applies.

Input construction now keeps RGB/thermal bytes instead of normalizing and quantizing them again, and reuses the same state masks for RGB and thermal composition. Values and targets cross the device boundary in bulk. PPO inputs, masks and fixed targets are packed once per update and reused across epochs. The existing loss weighting, optimizer steps and KL stopping statistic are preserved; notably, the pre-existing KL statistic averages episode means equally. Packing retains an additional rollout-sized tensor buffer during optimization, so peak memory still needs measurement on larger budgets.

Serial collection remains the default (`--rollout-envs 1 --rollout-workers 1`) and receives the preprocessing/transfer/packing improvements automatically. Logs now separate rollout time from reward-target/PPO update time, and reports record the requested collection configuration. In central-device batched mode, worker counts are capped by active environments and episodes per update.

### End-to-end comparison

Each variant trained a fresh model for five consecutive updates, seed 42, eight complete episodes/update, using the same manifest-verified development family and original 320×320 imagery as the initial investigation. Settings were recurrent parametric policy, fleet size 2, thermal enabled, four PPO epochs, four minibatches, GAE 0.95, reward scaling, target KL 0.02, and fixed entropy coefficient 0.05. The baseline loads saved source snapshots of `geographic_ppo.py` and `policy_inputs.py` from `4c56a22`, invoking image composition through its unchanged default interface. A copy of the original `imagery_composite.py` is also retained for reference; that file's only implementation change is optional mask reuse. Other model/simulator code is unchanged. All variants ran sequentially on MPS with the runtime described below.

Total time includes model construction and worker startup/teardown, and excludes checkpoint writing. Warm means average the timed rollout plus PPO phases of updates 2–5; accelerator synchronization brackets those phases.

| Variant | Environments/workers | Five-update total (s) | Warm mean/update (s) | Decisions | Time reduction vs original |
|---|---:|---:|---:|---:|---:|
| Original source | 1 / 0 | 83.92 | 16.40 | 1,994 | — |
| Optimized serial | 1 / 0 | 74.76 | 14.58 | 1,994 | 10.9% |
| Batched, local simulation | 8 / 0 | 73.64 | 13.30 | 1,965 | 12.2% |
| Batched, two CPU workers | 8 / 2 | 65.22 | 12.10 | 1,965 | 22.3% |
| Batched, four CPU workers | 8 / 4 | 54.29 | 10.20 | 1,965 | **35.3%** |

The original and optimized serial variants produced identical losses and **bit-identical final model tensors**. All three batched variants also produced identical losses and bit-identical final tensors to each other. This supports equivalence of preprocessing/packing and worker execution in this experiment. Serial versus batched sampling consumes random numbers in a different order and yields different actions/episode lengths (1,994 versus 1,965 decisions). The serial/batched time ratio therefore includes that small workload difference; local/two/four-worker comparisons use the same trajectory.

These are five-update, single-seed samples. Kernel warm-up, sequential run order, thermal state and CPU contention can affect the result; whole-machine telemetry and peak memory were not captured. The local batched variant's first update was particularly slow. No validation or reserved split was used in these probes. Preserving sensors and PPO semantics does not establish equal learned quality across seeds, and the measured ratio should not be extrapolated as a guaranteed reduction from hours.

### Using the implementation

Add `--rollout-envs 8 --rollout-workers 4` to the existing training command, keeping `--episodes-per-update 8` and the intended PPO settings. Four workers were best in this measurement; compare two workers when other CPU jobs are active. Zero workers batches inference with local simulation. Programmatic use with spawned workers must run under a `if __name__ == "__main__":` guard.

The following two-update development command was exercised with the existing local datasets (dataset paths can be changed to their actual locations). It saves a fresh checkpoint/report and evaluates one development scenario after training:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pandion.geographic_ppo \
  --train --updates 2 --episodes-per-update 8 \
  --rollout-envs 8 --rollout-workers 4 \
  --scenarios-dir runs/geographic-multi-ignition-family-20261003 \
  --input-mode image --imagery-dir runs/geographic-imagery-s2-20261002 \
  --thermal --action-mode parametric --fleet-size 2 --device mps --image-checkpoint-chunk 8 \
  --ppo-epochs 4 --minibatches 4 --gae-lambda .95 --reward-scaling \
  --target-kl .02 --entropy-coef .05 --entropy-coef-final .005 \
  --checkpoint runs/pr-integration-20261005/cli/model.pt \
  --output runs/pr-integration-20261005/cli/train.json
```

The ignored `runs/training-acceleration-20261005/` directory holds the disposable `compare.py`, original-source snapshots, per-variant JSON/checkpoints, summary and CLI artifacts. `compare.py --variant baseline|serial|batch|workers2|workers4 --updates 5 --output <fresh-path>` reproduces the A/B probe using those local development artifacts. These machine-local scripts/data are not shipped as project dependencies.

### Verification

Regression coverage checks deterministic serial/batched inputs, masks, actions, rewards, metrics and GAE targets; recurrent isolation across different episode lengths and fresh groups; stochastic reproducibility within batched mode; worker reuse, failure propagation and cleanup; CLI configuration; fixed episode budgets; one-time tensor packing; exact image-byte equivalence; and the existing PPO gradient-accumulation reference.

Before integration, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v` ran 302 tests in 53.37 s: **OK, four skipped** because external Annaburroo/CEMS source files and a local pilot artifact were absent. No failed tests were waived. The real two-update MPS CLI was also checked for a finite saved checkpoint/loss and recorded collection settings. The current integration's suite and CLI results are recorded above. `git diff --check` passed.

## Faster flights with the same numbers (2026-12-25)

In the current training most of an update is flights on CPU workers: collected episodes and, above all, the branches of `pandion/vine.py`. Four changes cut their CPU time by about 36 % without changing a bit of any result.

**Where the time went.** CPU samples of the two worker tasks (one collected episode; four branched decisions with four actions each), with the options of `experiments/headline-d107/train.sh`, the first D-107 network and six training scenarios that end between 4 and 329 ha. Shares include what each part calls, so they overlap. The branches were sampled in a process that already held the learned speed maps, so their cost there is not visible.

| Part | Collected episode | Branches |
|---|---:|---:|
| Learned arrival map (`burn_outputs`) | 35 % | 33 % |
| Policy network | 22 % | 19 % |
| Learned speed map (`learned_head_speed`) | 13 % | not sampled |
| Environment steps, including the simulator | 11 % | 24 % |
| — copies of the observation | 6 % | 10 % |
| — building the fire view | 3 % | 6 % |
| Candidate cells, worked out about eight times per decision | 3 % | 8 % |
| Target features | 3 % | 7 % |
| RGB and thermal views | 4 % | 4 % |

**What changed.** Each row is compared with the row above it.

| Change | CPU time, median ratio [range] | Instructions |
|---|---:|---:|
| Arrival map: patches of the dilated convolutions gathered in one copy before the same matrix product; terrain and fuel channels kept while the grids do not change | 0.83 [0.82–0.84] | −23 % |
| Branches hand back the learned speed maps they compute, so the next branch does not repeat them | 0.90 [0.88–0.92] | −10 % |
| Observations copied by rows and cells instead of through pickle and `deepcopy` | 0.90 [0.79–1.00] | −18 % |
| Mask, orders and candidate cells worked out once per decision and passed on | 0.92 [0.77–1.30] | −7 % |

Together, old against new code on the six scenarios (CPU seconds of three scenarios, seven alternations):

| Scenarios | Task | Old | New |
|---|---|---:|---:|
| EMSR913, EMSR545, EMSR597 | collected episodes | 4.58 [4.09–5.32] | 3.52 [3.22–4.02] |
| | branches | 11.96 [11.29–13.15] | 7.58 [6.53–8.08] |
| | both, ratio | 1 | **0.65** [0.61–0.69] |
| EMSR656, EMSR522, EMSR704 | collected episodes | 4.32 [3.65–4.65] | 3.36 [2.70–3.62] |
| | branches | 12.68 [11.45–13.86] | 7.37 [6.27–9.56] |
| | both, ratio | 1 | **0.63** [0.60–0.75] |

Times are process CPU time of the worker and its branches on an M3 Pro, one thread, old and new code alternating, with the caches of learned maps and reference curves emptied before each task. Another training was using the machine, hence the wide ranges; the last two steps are not established by CPU time alone (a repeat of the last one gave 0.97 [0.80–1.00]). Instructions executed hardly depend on the load (two runs differ by about 1 %) and were counted on three scenarios. The duration of a whole training update was measured later ([below](#a-whole-update-measured-and-shortened-2026-12-25)).

**Equality.** Reference outputs of the previous code were recorded for 28 scenarios of 21 areas (one and two aircraft, water on burning cells or not, capped and free drops, a lost aircraft, all map orientations, 22 with real-time and 6 with delayed observations): replays of five rules, observations, rewards and masks at every step, every input tensor, actions, log-probabilities, values and branch returns. The 14,779 digests are identical after each of the four changes. The delayed cases use the legacy inputs, as image inputs need real-time observations. No scenario of EMSR837, EMSR590, EMSR592 or EMSR600 was used. `tests/test_performance_equivalence.py` keeps small versions of these checks.

The whole set of changes of that night was checked again apart: one of every 40 scenarios of the main family (35, reserved fires left out), each flown without aircraft, with two rules and with one D-107 network, with the
published code (`2df5075`) and with the new one. The 140 flights have the same orders, tracks, drops, arrival and burnout times (`runs/checks-20261225/same_flights.py`).

The product that replaces the dilated convolutions gives torch's own bits on this build (torch 2.14, Apple Accelerate). `learned_burn` checks that once per process and grid size, and uses the ordinary convolution when it does not hold.

**Left out**, for saving under 3 % of CPU time or not being exact: redrawing only the changed pixels of the views (−2 % of instructions), an in-place activation in the speed map (−2 %), reusing the arrival map between equal consecutive inputs (one or two decisions per hundred), and computing the image encoder by strips (different last digits, no faster). Skipping unreached cells when the fire view is built saves 5 % of instructions but only about 2 % of CPU time in the part timings; it was exact and can be reconsidered. What remains is mostly the matrix products of the networks.

## A whole update, measured and shortened (2026-12-25)

**Method.** The recipe of D-107 (32 episodes, 4 decisions with 4 actions each, 9 workers, MPS) from the finished weights of seed 42, with the learning rate at zero. Nothing is learned, so every version does the same work in every update.
M3 Pro with nothing else heavy running; old and new code alternating; seeds 42, 43 and 44, three updates each. The first update of each run warms the workers up and is left out: six updates per version. Seconds, median [range]:

| Code | Update | Collect | Branches | Learn |
|---|---:|---:|---:|---:|
| D-126 trainings (`1996108`) | 36.7 [33.2, 37.2] | 6.4 | 22.6 | 7.4 |
| `main` with D-135 (`e55f339`) | 26.0 [24.3, 28.2] | 5.3 | 13.6 | 7.3 |
| With D-147 | **21.2 [20.6, 23.1]** | 5.9 | 8.1 | 7.4 |

D-135 took 29 % off an update and D-147 another 18 %; together, 42 %. With D-147 some branches run while the last episodes are collected, so the two columns overlap a little.

**Same numbers.** Actions, log-probabilities and branch returns have the same digest in the three versions with each seed. Two real updates from random weights, on the GPU, also leave the same weights bit by bit in `e55f339` and in the new code.

**What changed (D-147).** The worker that branches an episode was repeating work that another one had just done. It now receives it: the answer of the network at each decision, so the replay only moves the simulator; the learned speed maps; and the flight of the reference rule. Branches are also sent longest first, as soon as a worker has no episode left to collect.
The share of worker time idle at the end of the branches fell from 9–14 % to 2–5 %.

**Tried and left out:**

| Idea | Result |
|---|---|
| Number of workers: 5, 7, 9, 11 (second update of two runs, before D-147) | 27.9 and 28.0; 26.0 and 25.9; 25.7 and 25.6; 25.5 and 25.6 s. Nine stays |
| Reading the loss and the KL from the GPU once per minibatch instead of once per episode | 1 to 2 % of the learning time, same loss. Not worth the code |
| Sending the weights once per update instead of with every task | Not tried: collecting keeps the workers busy 86–89 % of the time, and most of the rest is the wait for the last episodes |
| Compiling the arrival map and the network | Not tried: it can change the last digits |

**What was left.** After D-147, learning on the GPU was a third of an update, and the branches less than half. The [second round](#second-round-the-same-day-d-148) starts there. The longest single branching task lasts 5 to 6 s, so many more cores would not take the branches below that without splitting tasks.

**What this does not say.** Learning takes 7 s here with a finished network, and 4 to 6 s in the logs of the real trainings. With random weights it takes 5 s, like the start of those logs; the rest of the gap was not traced. Complete trainings are timed in the second round.

Scripts, every run and the task times: `runs/training-speed-20261225` (`final.sh`, `table.py`).

### Second round, the same day (D-148)

Same method: Mac free, codes alternating, seeds 42, 43 and 44, the first update of each run left out, six updates per version. Seconds, median [range]:

| Code | Update | Collect | Branches | Learn |
|---|---:|---:|---:|---:|
| With D-147, measured again | 21.6 [20.4, 23.2] | 5.9 | 8.2 | 7.4 |
| With D-148 | **16.1 [15.3, 18.3]** | 3.2 | 7.2 | 5.7 |

A quarter less, and 56 % less than the 36.7 s of the D-126 code, which was measured in the first round. If the 155 minutes of the first D-126 network shrink like the update, a training would last about 70 minutes for 250 updates and 2 hours 20 minutes for 500. Two complete trainings then took 1 h 07 min and 2 h 09 min, selection flights included, with a median of 14.6 and 14.2 s per update.

| What was slow | What is done now | Effect |
|---|---|---|
| On the Apple GPU, PyTorch 2.14 adds up the gradient of a convolution's bias over three axes at once: 4.7 ms for the image layers, more than the rest of their gradients together | It is added one axis at a time: 0.6 ms (`image_model.Conv2d`) | With the next row, learning alone goes from 7.3 to 5.25 s |
| The memory of the network (LSTM) went decision by decision: 10 ms for an episode of 35 | One call for the whole episode: 2 ms | |
| Every decision travelled from the worker, and to the GPU, as nine separate tensors: 1.2 s per update to reach the GPU | One array per field: 0.04 s | Collecting starts its branches earlier |
| The flight of the reference rule and the learned speed maps were worked out while collecting | The workers do it for the next update while the GPU learns. They do not depend on the weights; the next fires are read ahead from the random numbers, which are then put back | Eight episodes in one process, with the next row: 5.3 to 2.5 s |
| The candidate cells were worked out about three times per decision, and the map was copied twice | Once, and no copy when the loop only reads (`share_observations`) | About 14 % of a worker's time, collecting and branching |
| Image filters on the CPU: 0.5 ms alone but 3.5 ms with nine workers at once, waiting for memory | By strips that fit in the cache (`cpu_convolution`): 2.3 ms with nine | Small in the whole update: branches stay near 7 s |

**What is the same and what is not.** On the CPU everything is identical bit by bit: actions, log-probabilities and branch returns have the same digest as before with each seed, and each strip convolution is checked against PyTorch's when a process starts and left aside if one bit differs. Flights and evaluations therefore do not change.
On the GPU, learning is equal up to rounding, not bit by bit. From the finished weights, a whole learning phase ends within one part in a million. From random weights the optimiser magnifies any rounding: after two learning phases the largest relative difference is 6e-4, and the previous code differs from itself by 8e-4 if its starting weights are moved by one part in ten million. So a seed trained now will not give the same network as with older code, only an equally valid one, and two trainings that are compared must share the code.

**Tried and left out:**

| Idea | Result |
|---|---|
| Learning from 2 or 4 episodes at once | 5 % and 1 % less, with up to three times the memory |
| Reading the GPU less often, without PyTorch's checks | Less than 1 % |
| Activations that overwrite their input | Nothing |
| 8, 9, 10 or 11 workers | 15.9, 15.6, 15.6 and 15.9 s (mean of two updates). Nine stays |
| Half precision in the image filters on the GPU | The gradients alone take the same time and lose three digits |

**What is left.** With nine workers every part of a branch takes about 1.6 to 1.8 times what it takes alone, because the Mac has 5 fast cores and 6 slow ones. There is no single knot left: going much further means fewer branches, a smaller image network or a simulator in another language, and the first two change what is learned.

Scripts and runs: `runs/training-speed-20261225` (`final2.sh`, `table2.py` and the folder `more/`).

### How others do it

Published figures, on other problems and machines. None was measured here.

| Idea | What was published | Here |
|---|---|---|
| Common random numbers, one flight per branch | TRPO's "vine", section 5.2, whose stated drawback is many more calls to the simulator ([Schulman et al., 2015](https://arxiv.org/abs/1502.05477)) | Already done (D-85) |
| Pay for branches to need fewer updates | VinePPO: up to 5 times slower per iteration and up to 3 times less total time, with language models ([Kazemnejad et al., 2024](https://arxiv.org/html/2410.01679v2)) | The same bargain. The number to watch is hours to a given quality |
| Stop sampling a state once its best action is clear | Fewer samples than sharing them equally, on small control problems ([Dimitrakakis and Lagoudakis, 2008](https://arxiv.org/abs/0805.2015)) | Fits "fewer or better chosen branches". It changes what is learned, so it needs trainings to judge |
| Rewrite the simulator in C++ | EnvPool: 2.8 times faster than Python processes on a laptop, but it does not speed up environments written in Python ([Weng et al., 2022](https://arxiv.org/abs/2206.10558)) | Weeks of work, and every flight would have to be checked again |
| Fire simulator on the GPU, many fires at once | JaxWildfire: 6 to 35 times faster than PyTorchFire on an A100, with a probabilistic cellular automaton, not Rothermel ([2025](https://arxiv.org/abs/2512.06102)) | Another fire model: all results would start again |
| Do not leave the workers waiting for the learner | Sample Factory: over 100,000 frames per second by collecting while learning ([Petrenko et al., 2020](https://arxiv.org/abs/2006.11751)) | It would learn from flights of older weights, which changes the training |

**Renting a machine.** 64 virtual CPUs without a GPU cost 2.55 to 3.45 dollars an hour on demand (AWS c8g.16xlarge and c8a.16xlarge, [Vantage](https://instances.vantage.sh/aws/ec2/c8a.16xlarge), read on 2026-12-25, region not stated). Three hours would be 8 to 10 dollars, but the learning phase would lose the Mac's GPU
and the longest task still sets a floor, so the gain is uncertain. It is not recommended while a training fits in one night here.

## Observations built faster (2026-12-26)

Five changes to the environment and the policy inputs that keep every array and observation bit for bit. Each was counted old against new, alternating in one process, over the 60 decisions of three development flights (two aircraft, water on burning cells, a trained network); one such set of flights takes 11.6 G instructions with the network's answers.

| Change | Saved | Share of a flight |
| --- | --- | --- |
| A front that can no longer advance is not looked at again: arrivals and water are never taken back | 303 M | 2.6 % |
| The fire masks write only the burning and burned cells to their arrays | 225 M | 1.9 % |
| The distance from the radiant heat to the fire comes from one table of offsets | 186 M | 1.6 % |
| The curves of the learned arrival chances are put together once per observation, not once per target | 188 M | 1.6 % |
| Looking for cells to wet, reached and already taken neighbours are ruled out first | 123 M | 1.1 % |

Dropped, because they saved less than 1 % of a flight or nothing: visiting only the reached cells to build the fire view (0.7 %), copying the weather with `pickle` instead of `deepcopy` (0.05 %), writing the burn channels of all cells at once and putting each action's features together as a list before writing it (both slightly worse than the plain writes). Convolutions were left alone. With `/usr/bin/time -l`, one replay of the three flights (environment and inputs, no network) goes from 12.4–12.6 G instructions to 11.1 G. `tests/test_performance_equivalence.py` compares each shortcut with the plain computation. Duration of a whole update: not measured yet.

## Several seeds at once and three smaller changes (2026-12-26)

**Method.** The recipe of `experiments/corrected-family/train.sh` from new weights on the development cases of the corrected family, on the GPU, four updates per run with the first left out. Same M3 Pro. Each comparison is two or three short runs per version, so treat differences of a few percent as noise. Seconds, median [range]; a round is one update of every seed.

| Trained | Workers each | Round, s | Against one after another | Swap used grew |
|---|---|---:|---:|---:|
| One seed | 9 | 20.5 [18.2–22.2] | 1 | 0 |
| Two seeds together | 4 and 5 | 36.4 [25.9–39.5] | 0.89 | 0 |
| Two seeds together | 5 and 5 | 34.6 [32.5–36.3] | 0.84 | 0 |
| Three seeds together | 3, 3, 3 | 53.4 [51.2–55.0] | 0.87 | 0.8 to 1.8 GB |
| Three seeds together | 4, 4, 3 | 56.8 [34.4–62.5] | 0.92 | 0 to 0.3 GB |

Each learner holds about 2.6 GB of GPU memory.

| Change, one seed with 9 workers | Before | After |
|---|---:|---:|
| Branches that cannot spread any further stop early: branch phase, s | 12.1 [11.2–12.9] | 9.9 [8.1–10.9] |
| — the whole update, s | 19.4 [18.2–20.3] | 17.2 [15.7–17.6] |
| Periodic selection flown while the GPU learns: time one selection adds, s | about 14 | about 11 |
| Reference rule of the selection flown once and shared by the seeds | about 5 s for every seed (one pair of runs) | about 5 s once |

The early stop was measured with new, untrained weights; how often a trained policy reaches that point was not measured. With the overlapped selection the learner of the same update runs about 2 s slower, which is why the gain is small.

**Same numbers.** For each of seeds 42, 43 and 44, every run gave the same digest of actions, log-probabilities and branch returns, alone or together and with 3, 4, 5 or 9 workers. Seeds 42 and 43 also gave it before and after the changes, and their two-update checks on the CPU and on the GPU match the collected areas, the selection scores and the final weights bit by bit. Seeds together were timed with the code from before the changes; both gains were not measured at once.

**For three seeds.** Train them together with three workers each:

```sh
OUT=runs/my-campaign UPDATES=700 python experiments/train-seeds.py \
  experiments/corrected-family/train.sh 42:3 43:3 44:3
```

Each seed has its own log, weights, report and full state, and the same command goes on after a stop. `SELECTION_REFERENCE_CACHE` names an SQLite file shared by the seeds, so the reference rule is flown once. `ASYNC_SELECTION=1` turns on the overlapped selection; it was only measured with one seed, and is worth about a minute per seed.

Expected time for three seeds of 700 updates, scaling the 15 s per update of the last complete trainings by the ratios above (not measured over a complete training):

| How | Selections, start and end included |
|---|---:|
| Before: one after another | about 9 h 30 min |
| Now: one after another | about 8 h 25 min (up to 9 h 30 if the early stop saves nothing) |
| Now: three together | about 7 h (6 h 40 to 8 h 20) |

Close other programs that use much memory, and if swap keeps growing train two together (`42:5 43:5`) and then the third alone.

With `--augment` each training process kept every turned copy of a fire until the end: about 0.11 MB each, so about 1 GB a process after 700 updates of 32 episodes, computed from the draws and the size of 120 copies. Now it keeps those of the current draw. Turning one again takes about 3 ms, so less than 0.1 s an update. The results are the same.

A branched decision whose four sampled actions are the same teaches nothing: its returns are equal and its advantages 0. The workers no longer fly it. In 16 training cases that was 22 to 31 % of the branched decisions of a trained network and 11 to 14 % of the branch steps; with new weights, almost none. On eight cases the branches used 11 and 15 % less CPU (two networks, one run each, machine busy). The advantages have the same bits. The duration of a whole update has not been measured.

**Ideas that would change what is learned**, none done and none measured on this recipe: two PPO epochs instead of four (47 % less learning time in the [older probe](#additional-learner-experiments-2026-10-05)), fewer branches per decision, a smaller network, fewer selection flights (each stop takes about 14 s, so half as many would save about 3 minutes per seed of 700 updates) and leaving out the cases that never grow.

Profiling one branch worker against nine and the inner loop of the simulator were not looked at in this round. Scripts and runs: `runs/full-review-20261226/speed`.

## Answers the branches already have (2026-12-26)

The simulator is deterministic, so two flights of one episode that have taken the same decisions since its start are in the same state, with the same observation, inputs, network answer and next memory. A forked branch now keeps those answers in a table keyed by the sequence of decisions. The table starts with the answers of the collected episode, and each branch hands the ones it added back to the replaying process, as it already did with the learned speed maps. On a hit the branch builds no inputs and does not ask the network. The table lives for one episode and one set of weights, and an entry is one probability per action and the memory.

The collected episode now also keeps the `softmax` probabilities of each decision, because the branches sample from them and `exp(log_softmax)` does not have the same bits. Branches without `fork` ask for everything, and the tests compare both kinds, with and without the collected answers.

The saving depends on how often a branch meets a sequence already seen, which a network that still acts almost at random hardly ever does. In a tiny CPU training (two updates, four episodes each, 128 branch returns) the branches asked the network 282 times instead of 343 from a trained network, 18 % fewer, and 806 instead of 808 from new weights, with the same actions, returns and final weights. Those counts are from before branches with four equal actions stopped being flown. On top of that change the calls go from 217 to 202 and from 473 to 434 with two trained networks, 7 and 8 % fewer. Duration of a whole update: not measured yet.

## Branches stop once the fire is settled (2026-12-27)

A branch used to stop early only when the fire had no arrival queued before the horizon. A front held by water keeps its arrivals queued until their time comes, when they are thrown away, so those branches were flown to the end with the burned area already final. A branch now runs the fire to the horizon with the water it has, checks whether any new cell was reached, and puts the state back (about 1 ms). Water only closes edges or delays arrivals, and a first new cell can only be reached from a cell reached already, so a "no" holds whatever the aircraft do later. A decision where that already holds is not flown at all. Ordinary flights do not ask. `tests/test_settled_branches.py` compares the results with branches that are flown to the end.

On 12 development cases of EMSR913, EMSR597 and EMSR656 with two aircraft, 66 % of the branch time of a trained network was spent after that point, and 16 % with new weights.

Whole updates on a MacBook Pro M3 Pro (MPS), the recipe, three seeds at once, 25 updates from trained weights, one run of each. Mean seconds per update:

| | Update | Collect | Branches | Learn |
|---|---:|---:|---:|---:|
| Before | 27.2 | 8.5 | 11.4 | 7.3 |
| After | 21.5 | 8.7 | 5.3 | 7.4 |

The "before" row is the first 25 updates of a 40-update run, so its exploration schedule differs. The final weights of the three seeds are byte-identical to those of an earlier commit (`342a61f`) run with the same 25-update command.

Branch stage alone on a 4-core Intel i5 with PyTorch 2.2.2 on the CPU, 16 cases, one process, median [range] of 5 alternating runs, on a machine shared with other jobs:

| Network | Before (s) | After (s) | Forks |
|---|---:|---:|---:|
| Trained | 39.9 [31.6–49.5] | 16.0 [14.5–44.9] | 160 → 51 |
| New weights | 128 [64–160] | 88 [58–134] | 230 → 144 |

The gain is small with new weights, whose drops seldom stop a fire early. Actions, log-probabilities, branch returns and the weights after a CPU update have the same bits.

## Samples of the speed map (2026-12-27)

`experiments/generalisation/fit_maps.py fit` first turns the recorded flights into one sample for each unreached cell with a reached neighbour, and keeps them in a file beside the collection. Python looked at every cell of every flight and at its eight neighbours, although most of them give no sample. NumPy now finds the neighbours of all cells at once and Python visits only the cells that give a sample. The samples are the same, tensor for tensor, so the fitted maps do not change: `tests/test_performance_equivalence.py` compares them with the cell-by-cell computation.

Measured on a MacBook Pro with a 4-core Intel i5 and 8 GB, PyTorch 2.2.2 on the CPU, `OMP_NUM_THREADS=1`, on development cases of EMSR913, EMSR597 and EMSR656 with two aircraft. Seconds, median [range] of 5 alternating runs of each version.

| Stage | Before | After |
|---|---:|---:|
| Samples of the speed map, 16 cases (5,498 samples) | 6.60 [6.45, 7.75] | 0.20 [0.20, 0.22] |
| Samples of the speed map, 48 cases (12,732 samples) | 19.81 [19.62, 24.69] | 0.54 [0.47, 0.59] |

**This is a small part of the wait.** In the whole `fit` of the 16 cases the old samples took 7.66 s [6.46, 8.92] of 56.9 s [45.8, 86.8], about 13 % (10 to 14 % run by run), and about 5 % of `collect` and `fit` together. The rest is training: about 15 s for the speed map and 33 s for the arrival map. The three fitted maps have the same tensors. The samples are made once per collection, before the timers of `maps.json`. Not measured: the share on a machine that trains the arrival map on a GPU, or for a complete collection.

The samples of the water and arrival maps are made during the flights of `collect`, not by a loop of this kind over cells without a sample, so they are unchanged.

## Shared flights for map collection

The speed, hold and arrival readers now share a flight within one scenario
when the policy and its random choices are the same. The hold and arrival
readers still choose their own samples. Each recording is released after its
readers have extracted their rows. A training case with six speed, three hold
and four arrival requests needs eight flights. A speed-only case still needs six.
Collection writes each reader's original row order and keeps the existing
input and output hashes.

## Recorded flights copy less (2026-12-27)

A recorded flight used to deep copy the whole observation at every decision. The simulator builds each observation anew, except the two lists of water drops, which keep growing. So the replay now keeps the observation itself and copies only those two lists. `tests/test_performance_equivalence.py` compares every record, after the flight, with the observation as it was at its decision, and fails if anything writes on one later.

- `geographic_benchmark` and the network flights of `fleet_metrics` read no observation and no longer record them.
- `workspace.decorate` sets only top-level keys and no longer copies the replay.
- `replay_view.normalize_replay` leaves the grids it drops out of its copy.

**Measured** on an Intel i5 (4 cores, 8 GB), Python 3.12, one thread, the machine shared with other work. Development case `emsr597-00-mf00` (40 x 40 cells, 1 h), 2 aircraft with water on burning cells, `main` and the change alternating, 5 repeats. Median [range]:

| One scenario | Before, s | After, s | Before, peak MB | After, peak MB |
|---|---:|---:|---:|---:|
| `python -m pandion.geographic_benchmark` | 4.84 [4.39–5.44] | 1.04 [0.97–1.22] | 216 | 45 |
| Workspace steps: 4 rule flights, `decorate`, JSON, viewer page | 7.95 [7.33–9.03] | 1.38 [1.37–1.87] | 539 | 418 |
| `fleet_metrics` network flights, 3 cases | 11.11 [10.11–12.34] | 5.82 [5.82–6.50] | 334 | 225 |
| `python -m pandion.geographic_integrated` | 1.18 [1.13–1.26] | 0.89 [0.87–1.24] | 135 | 134 |

The JSON files, the viewer page without its generation time and the `fleet_metrics` rows had the same bytes before and after. The command line gains little because it still writes every observation. `build_workspace` was timed by its steps, not as one command.

The workspace steps stayed 4.0 to 5.9 times faster with 4 times the cells, 6 or 12 aircraft or 6 hours (3 repeats), and used 1.3 to 1.5 times less memory: 2.5 to 1.7 GB at the largest, with 12 aircraft. The command line stayed at about 1.4 times with the same memory.

## Commands that start without PyTorch (2026-12-27)

The loader of a scenario family and its fleet and water copies are in `pandion/geographic_split.py`, which does not
import PyTorch. `geographic_ppo` still exports the same names. The scenario builders, `workspace` without
`--checkpoint`, the rule experiments, `fleet_metrics` with rules alone and the corrected-family scripts import from the
new module. `tests/test_torch_free_imports.py` fails if one of them imports PyTorch again.

Measured on the homelab (Intel i5, 4 cores, 8 GB, PyTorch 2.2.2, one thread, warm disk cache, other work running),
before and after alternating, median and range of 5 runs. Outputs were identical apart from timestamps and folder names.

| Command | Before (s) | After (s) | Peak memory before, after (MB) |
|---|---:|---:|---:|
| `--help` of `environment_family`, `terrain_acquire`, `multi_ignition_family`, `workspace`, preflight | 1.51 to 1.60 | 0.25 to 0.29 | 179 to 183, 38 to 40 |
| `ignition_family --synthetic`, 8 development cases | 1.85 [1.82-2.00] | 0.57 [0.56-0.60] | 181, 42 |
| corrected-family preflight, 1,632 cases | 5.67 [5.45-7.37] | 4.14 [4.12-5.55] | 448, 317 |
| `workspace --synthetic`, rules only | 10.75 [10.69-12.63] | 9.49 [9.38-11.20] | 530, 399 |

It saves about 1.3 s per start on an idle machine and more on a busy one (2 to 4 s for `--help` with a load of 3 to 5).
With PyTorch's files out of the disk cache, the old start took about 0.9 s longer still. Longer work gains less.

## Cases of an area share what they repeat (2026-12-27)

The cases of an area have the same fuel, water and height grids, water points and observation schedule. `load_geographic_split` now keeps one object for each of these values, and one string for each key name. `with_fleet` and `with_water_model` no longer deep-copy a case: the new case has its own `aircraft`, `water_model` and `provenance` entries and shares the rest. `geographic_ppo` replaces each loaded case by its configured one, so two versions of a split are not held at once.

Scenario contents, order and hashes are the same. Each case is still hashed once when loaded and once by each of the two functions, because the second hash is recorded inside the next copy.

Everything below the top level of a loaded case refuses writes (`pandion/read_only.py`): its dicts and lists raise `TypeError`. `deepcopy`, `copy` and unpickling give ordinary writable data, so change a `deepcopy` of the case. JSON, hashes, `isinstance` checks and numpy conversion behave as before. A list function written in C that bypasses the list methods, such as `heapq`, or an unbound `list.__setitem__`, is not stopped. `tests/test_performance_equivalence.py` tries each write, flies, augments and, with PyTorch, trains on shared cases and then checks every hash.

Measured on the homelab (Intel i5, 8 GB) with the 1,312 training cases: load, two aircraft and water settings, five alternating runs, median and range.

| | main (`55074b3`) | before this change (`e52758e`) | now |
|---|---|---|---|
| Seconds | 16.5 (13.5 to 19.9) | 17.1 (13.8 to 18.4) | 7.9 (6.8 to 8.9) |
| Peak memory footprint, MiB | 564 (564 to 569) | 463 (463 to 465) | 79 (79 to 85) |

Loading alone takes about the same time in all three (medians 3.6, 3.8 and 3.8 s): the gain in time is in the copies. The peak of `main` includes importing PyTorch. With every raster at four times the cells (128 cases, three runs) the change goes from 3.9 to 1.9 s and from 166 to 39 MiB. A whole training was not timed.

The table was measured before the parts refused writes. The cost of refusing was measured afterwards in a later, less loaded session, so its seconds are not comparable with the table's: 1,312 cases, five alternating runs, medians.

| | shared, writable | shared, refusing writes |
|---|---|---|
| Load and configure, seconds | 6.06 | 6.75 |
| Pickle one case, ms (32 sampled) | 0.18 | 0.38 |
| Pickled bytes of the 32 | 1,107,206 | 1,109,624 |
| `deepcopy` one case, ms | 2.08 | 0.24 |
| 12 flights of the training environment, CPU seconds | 1.99 | 1.92 |

Peak memory, the 12 rule flights (0.71 to 0.72 CPU seconds), the flown areas and the hashes are the same in both.

## Base scenarios built in processes (2026-12-27)

`geographic_family` builds the base scenario of each fire in several processes, one per 4 GiB of memory and at most 4 (`--workers`). One process works as before. Order, files and the first error reported are the same, and nothing is written if a fire fails. It is a command run a few times for each version of the data.

Measured on the homelab (Intel i5, 4 cores, 8 GB, so 2 processes), `main` and this change alternating, five runs, median and range, with other work running (load 4 to 23). The command built 13 development fires and three tiny invented ones in place of EMSR590, EMSR592 and EMSR600.

| Whole command | before | 2 processes |
|---|---:|---:|
| Seconds | 102 (70 to 139) | 51 (40 to 70) |

The files are identical. `--workers 1` took 76 s in one run. Memory of all processes together peaked at about 1.2 GiB against 0.9 GiB for one (one run, sampled every second). Four processes and a finer grid were not measured. The gain ends at the time of the slowest fire.

## Work only for reached cells (2026-12-27)

A flight used to do work on the whole grid at every decision, although fire reaches few cells.
Four changes, with the same replays, observations and rewards:

- A flight without aircraft orders that is not recorded (`no_intervention`, as in reference and new-fire scripts)
  builds no observation, because nothing reads it. A stopped flight still builds it, for `pending_observation`.
- The simulator keeps the list of reached cells. The real-time view fills in only those cells and the burned area is
  counted from the list.
- When no observation can leave the simulator or be written on (flights that are not recorded or stopped, and the
  training environment when it does not record), all unreached cells of a view share one record, and the search for
  drop candidates skips them. The search reads what the cells hold, so it keeps no list that could go out of date.
  `geographic_episode`, replays and the environment's copies have a record for every cell, as before. With
  `share_observations=True`, which already forbids changing the observation, writing on an unreached cell raises
  `TypeError`; `record.copy()` gives your own.
- The fire behaviour of a cell is worked out when it is first asked for, not for the whole grid in every weather
  interval.

Measured on an Intel i5 with 4 cores, Python 3.12, one thread. Development cases EMSR913, EMSR597 and EMSR656,
two aircraft, water on burning cells, no drop cap. Time of the three flights together, median of 5 runs, old and new
alternating, without recording.

| Flights | Before | After | Factor |
| --- | ---: | ---: | ---: |
| No aircraft orders | 343 ms | 35 ms | 9.8 |
| `finish_limited_heuristic` | 218 ms | 83 ms | 2.6 |
| `blind_hold_aware_heuristic` | 157 ms | 76 ms | 2.1 |
| Environment episodes, shared observations | 248 ms | 107 ms | 2.3 |
| Environment episodes, copied observations | 414 ms | 382 ms | 1.1 |
| `python -m pandion.water_sensitivity`, 3 cases, 1 worker | 3.74 s | 1.81 s | 2.1 |

| Factor with | No aircraft orders | `finish_limited` | `blind_hold_aware` |
| --- | ---: | ---: | ---: |
| 4 times the cells | 12 | 2.9 | 2.5 |
| 6 aircraft | 22 | 3.0 | 2.2 |
| 12 aircraft | 36 | 2.9 | 2.3 |
| 6 hours | 24 | 2.1 | 1.5 |

The gain of rule flights shrinks over long horizons, where the fire itself is large. Environments that copy every
observation do not gain: the copy still visits every cell. Training updates were not measured.

Peak memory of one process flying the three cases fell from 52 to 34 MB with 4 times the cells and from 35 to 28 MB
with 12 aircraft.

## Faster plan search (2026-12-27)

The [plan search](../experiments/ceiling/README.md) flies one hour thousands of times. Two changes, neither in the simulator:

- Its flights, and those of the [rule variants](../experiments/rules/README.md), let no observation out, so the unreached
  cells of each observation share one read-only record (see the section on reached cells above). The record is made anew
  for each observation, so no two scenarios hold the same one, and writing on it fails. A flight of `explain.py` that
  records its decisions keeps a record for every cell.
- A try that gives at the changed decision the order already flown there would repeat the whole flight. It is accepted
  without flying it, as it would have been. The random draws and the output are the same.

Homelab (Intel i5), one worker, `python -m experiments.ceiling.search`, development cases of EMSR913, EMSR597 and
EMSR656, `main` and the change alternating; median (range) of 5 runs. The measurement read only the chosen cases instead
of the whole family.

| Command | Before | After | Factor |
|---|---|---|---|
| Search, 3 cases, 80 tries | 17.3 s (15.8-17.3) | 11.7 s (11.3-11.8) | 1.48 |
| Search, 4 cases, 80 tries | 12.8 s (12.2-12.9) | 7.0 s (6.8-7.1) | 1.82 |
| Search, 3 cases, 450 tries (1 run) | 91 s | 62 s | 1.46 |
| Search, 4 cases, 650 tries (1 run) | 83 s | 45 s | 1.83 |
| `rules.fly`, 20 variants, 7 cases 8 times each | 46.5 s (46.2-47.3) | 36.5 s (36.3-36.8) | 1.27 |

Skipping the repeated tries accounts for 1.14 and 1.19 of the 80-try rows (3 runs). With 6 and 12 aircraft the second
row's command gains 2.45 and 2.64 times (1 run). On synthetic fires the search function alone gains 1.10 times on a 15 by 15 grid,
about 2 on 60 by 60 and 120 by 120, and 1.62 over six hours on 60 by 60 (1 run each). Outputs were identical in every comparison.

## Additional learner experiments (2026-10-05)

These were process-local prototypes, **not new production settings**. The experiment did not change `image_model.py` or its then-current defaults. Eight development episodes were collected once with the original 320×320 RGB/thermal inputs, recurrent parametric policy, fleet size 2 and seed 42. Their lengths are 64, 57, 56, 59, 62, 38, 38 and 39 decisions (413 total). Every learner variant reuses these exact observations, masks, sampled actions, old log probabilities, reward-scaled returns and GAE targets.

Each repetition reloads the same initial weights, creates fresh Adam, resets PyTorch shuffle seed 101 and runs four PPO epochs/four minibatches with target KL 0.02 and entropy 0.05. There are 16 optimizer steps; only the explicitly labeled two-epoch ablation has eight. Each variant runs in a separate process, with one warm-up repetition followed by three timed repetitions. Times bracket the complete PPO call with MPS synchronization and exclude collection, model creation and checkpoint writing. Variants run sequentially, with an unchanged baseline repeated at the end. All use one CPU thread and an allocator limit of 65% of MPS recommended memory (about 9.30 GB on this machine).

| Learner variant | Median warm PPO time (s) | Time change vs initial control | Sampled maximum driver allocation (GB) |
|---|---:|---:|---:|
| Current implementation, checkpoint chunks of 8 | 7.919 | — | 2.40 |
| Full-sequence `nn.LSTM`, mapped current cell weights | 7.880 | −0.5% | 2.40 |
| Checkpoint chunks of 4 | 8.114 | +2.5% | 1.33 |
| Checkpoint chunks of 16 | 8.255 | +4.3% | 3.47 |
| Selective recomputation: second image convolution only, chunks of 8 | 7.375 | **−6.9%** | 3.47 |
| No image activation checkpointing | 7.589 | −4.2% | 6.69 |
| Two episodes per backward, padded recurrent batch using `LSTMCell` | 8.028 | +1.4% | 2.40 |
| Two episodes per backward, padded recurrent batch using `nn.LSTM` | 7.851 | −0.9% | 2.40 |
| Two PPO epochs (changed optimization budget) | 4.174 | **−47.3%** | 2.40 |
| Unchanged control repeated at end | 8.364 | +5.6% | 2.40 |

The repeated baseline's 5.6% drift is a material limit: sub-percent changes are not established speedups, and the no-checkpoint result does not justify its much larger memory footprint. Three repeats on one fixed batch are not statistical independent-policy comparisons. Chunk 4 is a memory-saving option, not a measured speed improvement. The selective variant is the most promising equivalent-work candidate and receives the fresh on-policy follow-up below. Two epochs demonstrably halve optimizer steps and nearly halve learner time, but this does not establish faster learning or acceptable policy quality.

Driver allocation and active tensor allocation were sampled every 50 ms, together with process RSS, system available memory and system swap-out deltas. The table reports maxima across all four repetitions including warm-up; it is **sampled driver allocation, not an exact activation peak or process RSS**. Sampling can miss short peaks; allocator caches contribute to driver allocation. System swap-out counters are global and cannot be attributed solely to the probe. Available system memory and sample traces are retained locally. Monitoring overhead is included consistently in every timed repetition.

### Equivalence checks and profile

Before timing, each candidate evaluates and backpropagates through the same first two real episodes. Sequence batching preserves separate zero initial recurrent states and excludes padded positions from all losses/targets. The grouped updater preserves the original four optimizer groups, real-decision loss weighting, clipping and equal-episode KL statistic. The `nn.LSTM` prototype uses current `LSTMCell` weights with matching gates/biases, one layer, no dropout and no projection.

All equivalent-work candidates passed output comparisons (`rtol=2e-4`, `atol=2e-5`) and relative gradient-L2 error below `2e-4`; the largest observed relative gradient error was `1.48e-7`. Selective checkpointing produced exactly equal checked outputs/gradients and bit-identical final tensors after the fixed-batch PPO update. Other equivalent-work variants can differ in rounding and final Adam tensors (maximum observed absolute parameter difference about `3.2e-4`); near-equal gradients do not prove an identical long-run trajectory. The two-epoch run's forward/backward oracle checks the same model computation only, not equivalence of its shorter optimization schedule. Every timed model had finite weights.

A separate intrusive, synchronized phase probe took 9.113 s, versus the uninstrumented control median of 7.919 s. Its sums were: encoding 1.296 s (image forward 0.947 s), recurrent forward 0.296 s, heads/distribution 0.141 s, backward 6.757 s (including image recomputation 0.885 s), and optimizer steps 0.214 s. Nested values overlap and must not be added; residual time includes packing, losses, clipping and scalar reads. This identifies backward as the larger remaining phase and explains why removing the recurrent Python loop alone has little end-to-end leverage. These intrusive timings are not throughput forecasts.

### Fresh on-policy follow-up

The control and selective prototypes each trained fresh models for five updates on seeds 42 and 43, with eight episodes/update, eight active environments and four CPU workers. The current D-71 settings and original sensors/model remained fixed; entropy was constant at 0.05. Every variant used the same scenario-selection and policy-sampling seeds. Runs were sequential, ordered control→selective for seed 42 and selective→control for seed 43. Timers include model construction and worker startup/teardown, and exclude checkpoint writing and the subsequent deterministic evaluation on the same first eight development cases. Allocator limits and 50 ms memory sampling match the fixed-rollout tests.

| Seed | Control total (s) | Selective total (s) | Total time reduction | Control/selective warm mean (s/update) | Control/selective sampled max driver (GB) |
|---|---:|---:|---:|---:|---:|
| 42 | 54.13 | 51.34 | 5.2% | 10.20 / 9.56 | 3.40 / 3.40 |
| 43 | 54.76 | 53.98 | 1.4% | 9.12 / 9.38 | 2.34 / 4.48 |

Warm means use updates 2–5. In seed 43 the selective variant is **2.8% slower after warm-up**, despite a slightly lower total time; its warm PPO phase alone is 6.584 versus 6.468 s. Pooling the two short runs gives a 3.3% total time reduction, not a reliable long-run speed estimate. Machine drift, first-update compilation/initialization and dynamic sequence lengths remain important. The phase profile, fixed-batch repeats and fresh-trajectory tests must not be substituted for one another.

For both seeds, all final parameter tensors, reported losses, per-update collected episode metrics, and the eight deterministic development evaluations were exactly equal between control and selective variants. The compared runs processed the same 1,965 decisions for seed 42 and 1,818 for seed 43. All weights were finite and development evaluations had zero rejected orders. No held-out policy-quality claim follows from these short execution checks.

The selective prototype retains the first full-resolution convolution's activations across the episode, so its memory requirement grows with episode length. The larger sampled allocation on seed 43 was a reason not to promote a small, variable throughput result automatically. This change adopts none of these prototypes and preserves upstream D-64's current checkpoint configuration. Sustained warm comparisons and a memory budget for longer episodes would be required before adopting selective recomputation; two epochs remain a separate learning-quality experiment.

### Local reproduction

The ignored `runs/training-learner-probes-20261005/` directory contains the fixed rollout, process-local prototypes, per-variant measurements/checkpoints, phase profile, source/runtime/dataset hashes and follow-up artifacts. A private probe-only copy of `psutil 7.2.2` lives under its `dependencies/`; project/runtime requirements were not changed. The scripts use the existing local manifest-verified development datasets and do not acquire data or open validation/reserved scenarios.

The exercised commands are:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python runs/training-learner-probes-20261005/probe.py --prepare
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python runs/training-learner-probes-20261005/probe.py --variant baseline
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python runs/training-learner-probes-20261005/sweep.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python runs/training-learner-probes-20261005/followup.py
```

These are local diagnostic commands, not shipped CLI features or portable fixtures. Preserve existing outputs or use a fresh directory before rerunning. No additional regression run is claimed for these prototypes: production source was unchanged during this experimental follow-up; D-71's earlier full-suite result remains recorded above.

## Memory of the map collection (2026-12-27)

`experiments/generalisation/fit_maps.py collect` kept the rows of every case in the parent process until the last flight, and then copied them into the output arrays. It now keeps each case as compact arrays and writes the arrival grids to disk as they arrive. The data files are the same byte for byte: `tests/test_performance_equivalence.py` compares them with the files written from all rows at once.

Measured on a MacBook Pro with a 4-core Intel i5 and 8 GB, `OMP_NUM_THREADS=1`, `collect --corrected` with 2 workers on development cases of EMSR913, EMSR597 and EMSR656. Peak resident memory of the whole parent process, and time of `collect` after the imports; runs of the two versions alternated (3 of each up to 96 cases, 2 of each at 288).

| Cases | Before, MB | After, MB | Ratio | Before, s | After, s |
|---:|---:|---:|---:|---:|---:|
| 24 | 257 | 185 | 1.4x | 9.8 | 9.7 |
| 48 | 354 | 192 | 1.8x | 15.8 | 15.6 |
| 96 | 548 | 215 | 2.6x | 31.3 | 30.7 |
| 288 (the 96, three times) | 1,290 | 295 | 4.4x | 87.8 | 87.7 |

Memory and time are medians. Each added case took about 3.9 MB before and 0.4 MB after. A complete collection has more cases than any measured here and was not run. The workers take about 0.3 GB each, as before, and collection takes the same time.

While a collection runs, `DATA.partial` now grows with the arrival grids. An interrupted collection leaves that folder, without `collected.json`, and the next run deletes it; `DATA` appears only when the collection is complete.

As after any change to `fit_maps.py`, `check` and `fit --corrected` do not accept a corrected collection written by an older version of the script: collect again. Maps already fitted are not affected.

## Packed worker episodes

Spawned branch rollouts send one contiguous tensor per input field. The learner
now reuses those inputs and the stored masks, actions and log probabilities
after the device transfer. Reward scaling can replace returns and advantages,
so the learner still stacks those fields and the branch samples from the
finished records. Plain episodes from the other collectors still use the same
stacking path.

## Evidence from existing runs

Existing local artifacts were read; no existing model, report, or dataset was changed. The inspected reports identify MPS, image inputs, thermal enabled, recurrent memory, parametric actions, fleet size 2, 8 episodes/update, 4 PPO epochs, 4 minibatches, GAE 0.95, reward scaling, target KL 0.02, and entropy 0.05 → 0.005.

| Local run | Seed | Completed updates in log | Mean seconds/update | Sum of logged update durations |
|---|---:|---:|---:|---:|
| `geographic-multi-parametric-2ac-strict-20261004` | 42 | 200 | 37.12 | 2 h 03 m 45 s |
| same | 43 | 200 | 37.68 | 2 h 05 m 37 s |
| `geographic-multi-parametric-2ac-20261004` | 42 | 200 | 35.54 | 1 h 58 m 28 s |
| same | 43 | 200 | 35.25 | 1 h 57 m 31 s |
| same | 44 | 200 | 45.79 | 2 h 32 m 39 s |
| same | 45 | 200 | 47.59 | 2 h 38 m 39 s |

These sums exclude startup, validation, and checkpoint writing outside the timed update. Summing jobs does not establish their elapsed campaign time if they ran concurrently. Incomplete strict-run logs contain 75/76 updates for seeds 44/45; the investigation did not establish why they ended.

The older thermal, single-aircraft tactical run has about 23.1–23.3 seconds/update over 300 updates, also about two hours per seed. Different policy trajectories, fleets, scenario draws, source revisions, resource contention, and sustained machine conditions can all change timing. The old logs cannot establish which explains the difference from the short probe below.

## Initial development-only measurements

Runtime: Apple M3 Pro, 11 logical CPU cores, 18 GiB unified memory; Python 3.12.8, PyTorch 2.14.0, NumPy 1.26.4, Pyretechnics 2026.8.10. MPS available; CUDA unavailable. One PyTorch CPU thread and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. No other Pandion training process was found during the initial process check; whole-machine utilization and thermals were not recorded.

The probe loads only the manifest-verified development split of `geographic-multi-ignition-family-20261003`, applies the existing two-aircraft override, and samples eight scenarios with seed 42. Each repetition starts fresh weights and a fresh Adam optimizer. It performs rollout collection, reward scaling/GAE, and one PPO update with the recent run's initial settings. Device synchronization brackets the timed phases. All timing experiments ran sequentially.

Two repetitions per configuration are recorded; the second repetition reduces startup effects. This is a **small first-update throughput probe**, not a sustained 200-update training run, statistical speed guarantee, or learning comparison. Different input architectures yield different trajectories even with the same seed. None of the new experiments evaluates validation or reserved scenarios.

| Configuration | First total (s) | Second rollout (s) | Second PPO update (s) | Second total including preparation (s) | Decisions | Baseline/second total |
|---|---:|---:|---:|---:|---:|---:|
| Existing 8 px image/thermal, 4 epochs | 16.83 | 5.28 | 7.86 | 13.23 | 418 | 1.00× |
| 4 px image/thermal, 4 epochs | 7.78 | 3.81 | 3.38 | 7.29 | 418 | 1.82× |
| Existing 8 px image/thermal, 2 epochs | 9.99 | 5.51 | 4.03 | 9.64 | 418 | 1.37× |
| Explicit cell inputs, no RGB/thermal encoder | 5.35 | 2.96 | 1.88 | 4.94 | 412 | 2.68× |
| Existing inputs, `masked_fill` instead of scalar-tensor `where` | 13.29 | 5.33 | 7.69 | 13.12 | 418 | 1.01× |
| Existing inputs, image checkpoint chunk 32 instead of 8 | 14.02 | 5.53 | 7.88 | 13.50 | 418 | 0.98× |

Preparation accounts for approximately 0.10 s per sample. Baseline second-repetition time is approximately 40% rollout collection and 59% PPO update. Four-pixel images reduce pixel count by 4×, but not total runtime by 4×: the simulator, cell-resolution trunk, recurrent computation and other overhead remain.

The cell-input ablation changes what the policy perceives and removes the RGB/thermal perception problem. D-58 explicitly preserves image-mediated fire perception; this ablation is a diagnostic alternative, not a transparent replacement for that requirement. Its decision count also differs. Two PPO epochs reduce optimization work and may require more updates to achieve the same quality. Neither result proves faster learning.

The mask replacement returned the same rollout metrics and reported loss as baseline in these samples; no meaningful speedup was established. The larger checkpoint chunk returned matching rollout metrics and a slightly different floating-point loss. MPS driver allocation after the update rose from about 2.47 GB to 5.69 GB, without a speed benefit. Those are end-of-update driver allocations, **not peak memory measurements**. Do not remove checkpointing or enlarge chunks by default on this evidence.

Four-pixel images came from the existing local `geographic-imagery-s2-20261002-px4` derivative and passed the current loader's hash/grid checks. Its manifest declares 2×2 mean pooling and 25 m pixels, but retains a 12.5 m affine transform from the parent. Fix/regenerate this derivative's metadata before using it as an authoritative training dataset; passing the current loader is not a complete metadata audit. No derivative metadata was edited in this investigation.

### Profile interpretation

A separate `cProfile` run took 15.26 s, including profiling overhead. Selected cumulative host times were: input tensorization 2.42 s, environment discrete steps 1.81 s, image composition 0.93 s, thermal rendering 0.44 s, defensive environment copies 0.47 s, and candidate-cell computation 0.54 s. These functions overlap/nest; their times must not be summed.

Tensor `.item()` calls accumulated 5.92 s, and scalar `torch.tensor` construction accumulated 2.02 s. On an asynchronous accelerator these include waiting for previously submitted work. They do **not** prove that Python scalar extraction or masking itself consumes that much arithmetic. The negative `masked_fill` experiment illustrates why a profile hotspot needs an end-to-end comparison. PyTorch also advises reducing avoidable host/device synchronization in its [performance guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html).

### Local evidence and reproduction

The ignored `runs/performance-investigation-20261005/` directory contains `probe.py`, the JSON samples (`baseline`, `px4`, `epochs2`, `cells`, `fast-mask`, `chunk32`), and `profile.prof`/`profile.profile.txt`. These local diagnostic artifacts are deliberately not versioned. The script accepts `--root` for an existing run directory; it does not acquire data or persist trained weights. The measured source files were unchanged.

The exercised invocation shape is:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python runs/performance-investigation-20261005/probe.py \
  --root /path/to/existing/runs --repeats 2 \
  --output runs/performance-investigation-20261005/baseline.json
```

Use the Python environment with the versions listed above. `/path/to/existing/runs` is a placeholder for the local artifacts, not a downloadable fixture. Add `--imagery geographic-imagery-s2-20261002-px4`, `--epochs 2`, `--mode cells`, `--fast-mask`, or `--chunk 32` for the respective probes. `--profile --repeats 1` produces the host profile. Repeating these experiments overwrites the chosen diagnostic output, so use a fresh output filename to preserve prior measurements.

## Alternatives, ordered by applicability

This catalogue describes the initial source (`4c56a22`); references to current behavior in its rows mean that inspected version. D-71 now implements batching, parallel CPU episode owners, byte-preserving RGB/thermal preparation, mask reuse within that preparation, bulk value/target transfers and one-time PPO packing as described above. Upstream D-64–D-68 also now implement CPU model-copy collection, downsampling, forced-step skipping, augmentation, slot features, periodic best-checkpoint selection and clean incident holdout. Read those entries as historical opportunities; other entries remain alternatives, not implemented claims.

### Existing configuration and experiment design

| Alternative | Applicability and expected tradeoff | Priority |
|---|---|---|
| Explicit `--device mps`/`auto` | CPU remains the CLI default. Essential for runs accidentally on CPU, but already enabled in the investigated runs. | Check first; no new gain here |
| One CPU thread per worker; compare 1/2/4 threads | Avoid oversubscription when adding processes. The probe uses one thread; more threads is not automatically better for small networks. | Low-cost measurement |
| Keep machine awake, powered and uncongested | `caffeinate -i` prevents idle system sleep; it is not proof against thermal throttling. Compare one training job versus concurrent jobs using total completed work/hour. | Operational |
| 4 pixels/cell instead of 8 | Measured ~1.8× for the short probe. Same physical grid and action semantics, changed image information and RGB reduction-kernel shape. Existing 8 px weights do not load unchanged. | Best measured candidate, quality gate |
| Two PPO epochs instead of four | Measured ~1.37× per update, with fewer gradient steps. Keep KL diagnostics and compare time-to-quality. | Controlled learning experiment |
| Fewer episodes/update or fewer updates | Less work produces shorter runs, but changes variance or total training budget. It is not an equivalent-quality acceleration. | Pilot budgets only |
| Stage experiments and prune weak configurations | Short development pilots first; promote promising settings to longer runs and multiple seeds. Do not prune on PPO loss alone or drop difficult scenarios to improve apparent speed. | High campaign leverage |
| Periodic validation and best-so-far checkpoints | At `4c56a22`, `--select` evaluated each candidate only after its entire training budget. Upstream D-66 now provides periodic selection and best-checkpoint restoration; the new collector supports that path. | Implemented upstream; plateau stopping remains a separate experiment |
| Limit expensive evaluation during pilots | `--eval-scenarios` exists for selection; a representative fixed subset can screen settings. It is not a substitute for full final validation, and choosing the subset after seeing results biases selection. | Conditional |
| Cell-input ablation or feedforward model | `--input-mode cells` and `--feedforward` exist. Cells measured faster; feedforward was not benchmarked. Both change the research/model contract; keep LSTM where memory is required. | Diagnostic, not default |

Successive halving/Hyperband can allocate trial budgets automatically; their pruning policy still needs a meaningful intermediate metric and enough time for slow-starting RL policies. See [Optuna's pruning guide](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html).

### Implementation changes with an equivalence target

| Alternative | Specific Pandion opportunity and constraints | Priority |
|---|---|---|
| Batched inference over 4–8 active environments | `train_geographic_ppo` currently completes episodes sequentially; `get_action` sees batch size 1. Batch RGB/cells/vectors/masks on one accelerator, keep one recurrent state per environment, reset on episode boundaries. Initially preserve eight episodes/update. | High |
| Parallel CPU simulation/tensorization | Use persistent spawned workers, initially 2–4, with central batched MPS inference. Transport arrays via shared memory rather than full nested dictionaries. Avoid separate GPU model copies in every worker. | High after batching |
| Keep collection on-policy | Freeze policy weights until that update's complete rollout batch has been collected. Parallel environment execution does not require collecting with stale weights while the learner changes them. | Required design property |
| Store observations in typed arrays | Current observations contain thousands of dictionaries; reset/step performs defensive serialization copies, and simulator observations rebuild fuel/elevation data. Share immutable static arrays and copy dynamic state at ownership boundaries. Preserve public observation isolation. | Medium |
| Compute per-decision masks/features once | Burning masks and focus clusters are repeatedly computed for composition, thermal input, slot channels, valid actions and target resolution. Cache only within the same observation/ego state; fleet reservations affect validity. | Medium |
| Eliminate uint8 → float → uint8 image round trips | `compose_view` already returns uint8; `extract` normalizes it and `to_torch` converts back before the network normalizes again. Add a byte-preserving internal tensor path and retain the public extraction contract. | Medium, small bounded change |
| Faster thermal distance computation | The current halo computes distances from every grid cell to every burning cell. An exact Euclidean distance transform is an alternative, with explicit handling of no burning cells and byte-output comparisons. Thermal rendering is only ~0.44 s in this profile, so it cannot deliver a large total speedup alone. | Medium/low here |
| Pack episode training tensors once per update | `_stack_inputs`, masks, actions, old log probabilities, returns and advantages are rebuilt on each epoch. Cache inputs/targets, keeping network outputs fresh after optimizer steps. Account for the extra retained memory. | Medium |
| Batch training across episodes by length | Current minibatches are groups of episodes with per-episode backward accumulation, not one batched network call. Bucket/pad compatible sequences, mask padding in loss, and preserve normalization by real decisions and optimizer-step boundaries. | Medium/high |
| Fused recurrent sequence evaluation | `evaluate_actions` loops over `LSTMCell` in Python. Test `nn.LSTM` with mapped weights and full sequence semantics; compare outputs, gradients, checkpoint conversion and backend performance. | Medium |
| Defer unnecessary scalar reads/transfers | Retain values on-device until episode/batch end, transfer returns/advantages in bulk and aggregate metrics before reading. The CPU simulator still needs each action; batched actions reduce the unavoidable boundary count. | Medium |
| Lighter evaluation and training replay bookkeeping | Deterministic evaluation calls the same rollout that stores training records, log probabilities, values and GAE. Add a metrics-only path; training already disables observation snapshots but still materializes/copies a final replay. Preserve full replay as the audit/debug mode. | Medium |
| Cache static physical quantities across episodes | Current behavior/rate caches are per episode. Repeated terrain/fuel/weather combinations could reuse immutable gradients/behavior tables keyed by complete inputs. Never reuse arrivals, water effects or policy-dependent trajectories. Never expose future forcing through controller features. | Profile-dependent |
| Numba/Cython/C++ for verified CPU hotspots | Move numeric arrays and pure kernels first. Nested dictionaries, generators and Python extension calls prevent a one-decorator conversion of the current environment. | Later |

[Gymnasium AsyncVectorEnv](https://gymnasium.farama.org/api/vector/async_vector_env/) provides subprocess execution and shared observation buffers, but `GeographicTrainingEnv` is not currently a Gymnasium environment with declared spaces and the standard termination/truncation API. Either add an adapter or build a small dedicated collector. Simulated aircraft should remain inside one environment with the existing shared reward and decision ordering; parallelize independent scenarios.

For thermal input, SciPy documents an [exact Euclidean distance transform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html). Numba's [compilation contract](https://numba.readthedocs.io/en/stable/reference/jit-compilation.html) explains why native numeric kernels are a more realistic target than the entire Python generator.

### Accelerator, memory and model changes

| Alternative | Assessment for this project |
|---|---|
| AMP FP16/BF16 | Test supported operators on the exact backend/runtime; likely most attractive on CUDA. Keep sensitive probability ratios, returns and value losses in FP32 as needed. The current `-1e9` action-mask sentinel needs dtype-aware handling for FP16. Verify finite losses/gradients and learning, not just successful execution. |
| `channels_last`, CUDA cuDNN tuning, TF32 | Benchmark the convolution-heavy image trunk. Layout conversion can erase gains; cuDNN/TF32 settings are CUDA-specific. TF32 changes numerical precision. |
| `torch.compile` | Try a stable-shape encoder/loss region first. Whole-episode variable lengths, Python recurrence and mutable `_slot_masks` complicate capture and recompilation. MPS has a Metal code generator in this installed runtime; do not repeat old claims that compilation is categorically unavailable. Actual model coverage and amortized speed are unmeasured. |
| CUDA graphs/static buffers | Potentially useful after batching and shape stabilization, especially for many small launches. Requires a CUDA run and memory-address/shape discipline; not a direct MPS switch. |
| MPS fast math / preferred Metal kernels | Experimental backend options, not established Pandion wins. Fast math changes numerical behavior; prefer-Metal mainly targets relevant matrix operations. Measure before adopting. |
| Tune activation checkpointing | A genuine compute/memory tradeoff. Chunk 32 did not help in this probe and retained more driver memory. Test selective checkpointing and memory budgets; do not disable it blindly. |
| Smaller CNN / earlier downsampling / fewer residual blocks | Can reduce image convolution cost substantially; changes capacity and image detail. Expose/version model configuration, retrain, compare quality. A strided stem at image resolution can help while preserving the cell-resolution output. |
| Truncated BPTT | Bounds recurrent activation memory and may enable larger batches, but changes the gradient horizon. Correct hidden-state carry, burn-in and return bootstrapping are needed; simply detaching every few steps is not equivalent. |
| Frozen/static encoder caching | The current image contains dynamic fire/treatment/thermal overlays, and encoder weights are trained. Caching its features across decisions or optimizer steps is invalid. A separate frozen static-image branch is possible, but is an architecture/learning change. |
| MLX or JAX migration | Possible redesign paths, not automatic accelerations. MLX targets Apple unified memory; JAX favors functional array computation. Neither removes the existing Python environment overhead without further work. Porting model, optimizer, masking, recurrence, serialization and reproducibility has significant cost. |
| Quantization/pruning/LoRA | Quantization mainly targets inference; structured pruning needs kernels and retraining to realize speed. LoRA is not an obvious fit for a small CNN trained from scratch. Defer unless later profiling changes the model regime. |

Official references: [AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html), [compiler overview](https://docs.pytorch.org/docs/stable/torch.compiler.html), [MPS environment variables](https://docs.pytorch.org/docs/2.14/mps_environment_variables.html), [activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint), and [MLX unified memory](https://github.com/ml-explore/mlx/blob/main/docs/src/usage/unified_memory.rst). Backend support is version-dependent; the installed runtime was not upgraded during this investigation.

### Hardware, frameworks and different learning strategies

| Alternative | Assessment for this project |
|---|---|
| One Linux CUDA GPU | Run the same benchmark on a rented or existing GPU before purchasing hardware or launching a campaign. A 24 GB device is a reasonable benchmark candidate given the small model and image activations; verify actual peak demand. CPU core allocation also matters for future environment workers. No CUDA speedup was measured here. |
| Multiple GPUs/machines for independent seeds | Usually simpler than distributed training for one small model. One seed per device preserves separate experiments and shortens campaign elapsed time; it does not reduce work per seed. |
| DDP/multiple learners for a single run | Useful only when the learner has enough work and environments supply data fast enough. Communication, small batches and changed effective optimization can erase the gain. FSDP/ZeRO address model-state capacity, which is not the identified issue. |
| Ray RLlib | Offers separate environment-runner and learner scaling; substantial adapter/model/protocol migration. Consider if remote workers, fault tolerance and distributed sweeps become requirements. |
| Sample Factory / PufferLib / EnvPool | Potential collectors/backends for larger-scale throughput. Published environment FPS is not a speed estimate for Pandion. Preserve custom recurrent masking and event-driven semantics; EnvPool's native environment path entails C++ integration. |
| Stable-Baselines3 migration | Can improve maintainability, but not a drop-in speed fix. SB3-Contrib's documented `MaskablePPO` does not support recurrent policies; replacing the current masked LSTM policy requires custom integration. |
| Behavior cloning / DAgger then PPO | Existing observation-only heuristics can provide development demonstrations, potentially avoiding early random exploration. Check whether their chosen targets are representable by the current parametric mapper. A teacher may be suboptimal; compare eventual quality, not only initial convergence. |
| Curriculum / transfer / auxiliary perception losses | Train easier development cases first or reuse compatible weights; fire-perception auxiliary targets must remain consistent with the declared sensor input contract. Changed curricula/rewards require new learning comparisons. |
| Off-policy algorithms or learned world models | Replay reuse can improve sample efficiency, but masked recurrent discrete actions, critic stability and surrogate-model error create a major research change. SAC is not a drop-in discrete-action replacement. A2C, DQN variants, model-based learning and search each need a separate design comparison. |
| Heuristic controller without training | Useful as a fast baseline or interim controller. It changes the objective of learning a policy; use only if that meets the actual project need. |
| Coarser simulator grid, shorter horizon, fewer aircraft or less frequent decisions | Reduces work by changing the decision problem/physics. Keep as explicitly labeled curriculum/sensitivity studies, not claimed equivalent training acceleration. |

Sources: [RLlib scaling](https://docs.ray.io/en/latest/rllib/scaling-guide.html), [Sample Factory policy lag](https://www.samplefactory.dev/07-advanced-topics/policy-lag/), [PufferLib](https://puffer.ai/docs.html), [EnvPool](https://envpool.readthedocs.io/en/stable/), [MaskablePPO limitations](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html), and [DAgger](https://imitation.readthedocs.io/en/latest/algorithms/dagger.html). Asynchronous learning can introduce stale-policy data, with extra sensitivity for recurrence; this is distinct from parallel environments under frozen weights.

For hardware sizing, NVIDIA documents [24 GB on L4](https://www.nvidia.com/es-es/data-center/l4/). Commercial rental is an option, for example [Runpod GPU pricing](https://www.runpod.io/pricing), but availability, CPU allocation, storage charges and end-to-end measured runtime determine value. No purchase, upload or cloud training was performed.

## What is already optimized, and what would be misleading

- D-54 already replaced prefix resimulation with a persistent episode generator, switched defensive observation copying to pickle, added MPS/CUDA selection and accumulated gradients one episode at a time. Do not count these as proposed new speedups.
- Rollouts already run under `torch.no_grad()`, base imagery is cached by activation, static tensor channels and ROS have caches, and stored image inputs are uint8. A generic suggestion to add these would miss the current code.
- `--minibatches 4` does not create four parallel workers; `--episodes-per-update 8` also does not imply eight simultaneous environments.
- Generic `DataLoader(num_workers=...)` advice does not parallelize this online environment loop. Faster SSDs/network will not accelerate the steady-state convolution/rollout workload identified here.
- A profiler's accelerator wait time is not independently removable Python overhead. The tested mask substitution saved no meaningful total time.
- A 4× pixel reduction, 4 workers or 4 GPUs does not imply a 4× total speedup. Using the measured 40/60 rollout/learner split, making only the rollout phase 4× faster would yield about 1.43× overall; making only the learner 4× faster gives about 1.82×. These are illustrative Amdahl calculations, not forecasts.
- Changing the imagery pixel count alters the RGB encoder's reduction-kernel shape. Loading an 8 px checkpoint into a 4 px model is not an exact continuation.

## Recovery and experiment waste

The checkpoint remains weights-only after integration: `--resume` reconstructs Adam and reward-scaling state, restarts the entropy schedule and does not restore random-generator states or update position. At the initial source (`4c56a22`), the `--select` branch also did not pass `args.resume` into `train_geographic_ppo`. These are source-level findings, not new implemented behavior.

For reliable long or interruptible jobs, add a versioned resumable checkpoint containing model/optimizer, reward scaler, RNG states, update number, schedule position, model/input configuration and dataset identity. Save atomically, distinguish candidate files and keep weights export for existing consumers. Also correct the local-variable reuse where `resume_checkpoint` replaces `checkpoint_path` inside `train_geographic_ppo`; otherwise periodic partial saves can follow the resume source instead of the intended destination. This improves recovery and avoids repeating work, rather than accelerating one uninterrupted update.

## Proposed next experiments and acceptance criteria

These were the initial investigation's proposals. D-71 completes the collection and preprocessing parts of items 3–4; the broader validation, memory and sustained timing gates remain open.

1. **Establish a sustained baseline.** Record at least 20 consecutive warm updates under the actual long-run command: rollout/preprocessing/inference/backward/optimizer seconds, decisions/s, effective epochs before KL stopping, episode lengths, memory pressure, device and source/config hashes. Measure timing separately from heavy profiling. Record scenario draws and compare more than one seed.
2. **Validate 4 px images.** Correct the derivative provenance, train fresh matched 4 px and 8 px models on development data with equal wall-time and equal-sample comparisons. Preserve physical grid, fleet, actions, recurrence and sensor assumptions. Predeclare the acceptable quality difference and evaluate on a fixed validation protocol. The short speed ratio is not a substitute for this gate.
3. **Improve collection without changing the learning task.** Batch policy inference first, then compare 1/2/4 persistent workers with fixed episodes/update. Confirm each sample's policy version, recurrent reset, action mask and episode boundary. Compare simulator traces and rewards under fixed action sequences before throughput measurements.
4. **Reduce repeated preprocessing and tensor assembly.** Benchmark byte-preserving image construction, per-observation derived-feature reuse, packed rollout buffers and a metrics-only evaluation path. Check input bytes/masks, rewards and gradients where equivalence is intended.
5. **Only then broaden spending or algorithm changes.** Benchmark one CUDA machine; promote candidates using wall-clock quality and total campaign cost. Try AMP/compilation and smaller models as separate experiments. Keep held-out reserved scenarios unopened for tuning and performance probing.

For the initial investigation, no full regression suite was run because production training code and data contracts were unchanged. That phase used the exercised timing probes, matching selected rollout metrics/losses for equivalent candidates, manifest-bound development loading, source inspection and documentation link checks. D-71's separate implementation verification is described above. Neither phase establishes unchanged learned quality, peak memory, long-run speed ratios, or physical validity.
