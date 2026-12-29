# Documents

Start with the [project README](../README.md): the question, the results and their limits.

## New here

1. [GETTING_STARTED.md](GETTING_STARTED.md): from a clone to a replay, a comparison and a rule of your own.
2. [GLOSSARY.md](GLOSSARY.md): the words the other documents use.
3. [ROADMAP.md](ROADMAP.md): where the project stands and what is next.

## Results

1. [EVALUATION.md](EVALUATION.md): where the evidence stands, the results of the main configuration and how controllers are compared.
2. [RESERVED_TEST.md](RESERVED_TEST.md): the first test flown once, with its criterion and result.
3. [GENERALISATION_PLAN.md](GENERALISATION_PLAN.md): the experiment on fires left out of training.
4. [FIRE_TYPES.md](FIRE_TYPES.md): which fires are easy or difficult and who does better in each.
5. [REPRODUCING.md](REPRODUCING.md): environment, input files and commands behind the README results.

Each experiment has its own page:

| Experiment | Question |
|---|---|
| [rules](../experiments/rules/README.md) | How good can a written rule be? |
| [ceiling](../experiments/ceiling/README.md) | How much less could burn, and can a network learn it? |
| [corrected-family](../experiments/corrected-family/README.md) | Do the rules keep their order with the corrected physics? |
| [teams](../experiments/teams/README.md) | One network for both aircraft or one for each? |
| [practice](../experiments/practice/README.md) | How should a network practise to learn more from the same fires? |
| [rule-start](../experiments/rule-start/README.md) | Experimental, not followed: does it help to start by copying the rule? |
| [final-test](../experiments/final-test/README.md) | The program that opens the final test once |

## What comes next

1. [NEXT_TRAINING.md](NEXT_TRAINING.md): the next trainings, what each has to show and what is ready.
2. [NEW_FIRES.md](NEW_FIRES.md): the new fires for training and for the final test, and how they were chosen.

## Using and changing the code

1. [USAGE.md](USAGE.md): all the commands, by task.
2. [ARCHITECTURE.md](ARCHITECTURE.md): the parts of the system and the rules between them.
3. [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md): every field of the scenario and replay files, and what a controller sees.
4. [DATA_AND_VALIDATION.md](DATA_AND_VALIDATION.md): data sources, what is real and what is invented, and what was never validated.
5. [ENVIRONMENT_INTEGRATION.md](ENVIRONMENT_INTEGRATION.md): how heights, weather and imagery enter a scenario.
6. [PHYSICAL_MODEL_V0.md](PHYSICAL_MODEL_V0.md): sources of the fire, water and aircraft figures.
7. [RESEARCH_WORKFLOWS.md](RESEARCH_WORKFLOWS.md): seeds, file identity, stored policies and comparable reports.
8. [TRAINING_PERFORMANCE.md](TRAINING_PERFORMANCE.md): what made training faster, with its measurements.
9. [DECISIONS.md](DECISIONS.md): every numbered decision (D-…) with its reason, and the open questions (O-…).
10. [MAINTENANCE.md](MAINTENANCE.md): which document to update with each change.
11. [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md): checks before publishing files.

## Reading

- [RELATED_WORK.md](RELATED_WORK.md): what others have done, and what Pandion could take from it.
- [REFERENCES.md](REFERENCES.md): papers and data sources.

## History

These record one moment of the project. They are kept as evidence and do not describe the current configuration.

- [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md): every earlier result, including the negative ones.
- [ROADMAP_STAGES_0_1.md](history/ROADMAP_STAGES_0_1.md): what was done in the first two stages.
- [SYNTHETIC_SIMULATORS.md](history/SYNTHETIC_SIMULATORS.md): the simulators on invented maps, with their commands.
- [FIRST_REAL_FAMILIES.md](history/FIRST_REAL_FAMILIES.md): how the first families on real maps were built and checked.
- [STANDARD_FUEL_PATH.md](history/STANDARD_FUEL_PATH.md): the first example with standard vegetation types.
- [TRAINING_READINESS.md](history/TRAINING_READINESS.md): what had to be proved before any claim about real fires.
- [GEOGRAPHIC_PPO_VERIFICATION.md](history/GEOGRAPHIC_PPO_VERIFICATION.md): first technical check of training on real maps.
- [PILOT_ENVIRONMENT.md](history/PILOT_ENVIRONMENT.md): the first real fire studied, EMSR578.
- [VALIDATION_EMSR578.md](history/VALIDATION_EMSR578.md): satellite maps of that fire and why they do not validate the model.
- [VALIDATION_ANNABURROO.md](history/VALIDATION_ANNABURROO.md): the first spread formula against experimental grass fires.
- [ANNABURROO_B111_ASSESSMENT.md](history/ANNABURROO_B111_ASSESSMENT.md): one of those experiments as a possible test case.

`tests/test_documentation.py` checks this folder: links, module names, command options, decision numbers and the fields of the format reference.
