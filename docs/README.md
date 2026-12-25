# Documents

Start with the [project README](../README.md): the question, the results and their limits.

## New here

1. [GETTING_STARTED.md](GETTING_STARTED.md): from a clone to a replay, a comparison and a rule of your own.
2. [GLOSSARY.md](GLOSSARY.md): the words the other documents use.
3. [ROADMAP.md](ROADMAP.md): what is done, what is next and what is left out.
4. [RESERVED_TEST.md](RESERVED_TEST.md): the one test kept for the end, with its criterion and result.

## Repeating the results

1. [REPRODUCING.md](REPRODUCING.md): environment, input files and commands behind the README results.
2. [EVALUATION.md](EVALUATION.md): where the evidence stands, the results of the main configuration and how policies are compared.
3. [USAGE.md](USAGE.md): all the commands, from building scenarios to training and the viewer.
4. [DATA_AND_VALIDATION.md](DATA_AND_VALIDATION.md): data sources, their limits and what validation would need.
5. [ENVIRONMENT_INTEGRATION.md](ENVIRONMENT_INTEGRATION.md): where terrain, weather and imagery come from.
6. [GENERALISATION_PLAN.md](GENERALISATION_PLAN.md): the experiment on fires left out of training, planned before its result.
7. [NEW_FIRES.md](NEW_FIRES.md): the search for fires that this project has not used yet.
8. [NEXT_TRAINING.md](NEXT_TRAINING.md): what the next training could change and what it would have to show. A proposal.
9. [FIRE_TYPES.md](FIRE_TYPES.md): which fires are easy or difficult, what kinds there are and who does better in each.

## Changing the code

1. [ARCHITECTURE.md](ARCHITECTURE.md): the parts of the system and the rules between them.
2. [SCENARIO_FORMAT.md](SCENARIO_FORMAT.md): every field of the scenario and replay files, and what a controller sees.
3. [DECISIONS.md](DECISIONS.md): every numbered decision (D-…) with its reason, and the open questions (O-…).
4. [MAINTENANCE.md](MAINTENANCE.md): which document to update with each change.
5. [RESEARCH_WORKFLOWS.md](RESEARCH_WORKFLOWS.md): seeds, file identity, stored policies and comparable reports.
6. [PHYSICAL_MODEL_V0.md](PHYSICAL_MODEL_V0.md): sources of the fire and aircraft figures.
7. [REFERENCES.md](REFERENCES.md): papers and data sources.
8. [RELATED_WORK.md](RELATED_WORK.md): what others have done, how Pandion differs and what it could take from them.
9. [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md): checks before publishing files.

## History

These record one moment of the project. They are kept as evidence and do not describe the current configuration.

- [EVALUATION_HISTORY.md](EVALUATION_HISTORY.md): every earlier result, including the negative ones, mostly in the order things happened.
- [STANDARD_FUEL_PATH.md](STANDARD_FUEL_PATH.md): the first example with standard vegetation types.
- [TRAINING_READINESS.md](TRAINING_READINESS.md): what had to be proved before any claim about real fires.
- [GEOGRAPHIC_PPO_VERIFICATION.md](GEOGRAPHIC_PPO_VERIFICATION.md): first technical check of training on real maps.
- [TRAINING_PERFORMANCE.md](TRAINING_PERFORMANCE.md): measurements that made training faster.
- [PILOT_ENVIRONMENT.md](PILOT_ENVIRONMENT.md): the first real fire studied, EMSR578.
- [VALIDATION_EMSR578.md](VALIDATION_EMSR578.md): satellite maps of that fire and why they do not validate the model.
- [VALIDATION_ANNABURROO.md](VALIDATION_ANNABURROO.md): the first spread formula against experimental grass fires.
- [ANNABURROO_B111_ASSESSMENT.md](ANNABURROO_B111_ASSESSMENT.md): one of those experiments as a possible test case.

`tests/test_documentation.py` checks this folder: links, module names, command options, decision numbers and the fields of the format reference.
