# Checklist before publishing files

The code and the documents are already public on GitHub (checked on 2026-12-24). The trained weights, the scenarios and the images are not. This is what is left before publishing them; the owner decides when.

## Ownership and rights

- [x] Confirm project name: Pandion.
- [ ] Confirm owner identity.
- [x] Choose a software license; include the actual `LICENSE` file. (MIT, D-122, 2026-12-24)
- [ ] Confirm rights for any code or assets reused from the old prototype.
- [ ] Review each dataset's license and decide whether to publish data, a small permitted sample, or download scripts only.
- [x] Add citation metadata with the real human authors. ([CITATION.cff](../CITATION.cff), 2026-12-24; it gives no affiliation)

## Technical quality

- [x] The commands of the README work (run on 2026-12-26). A new command needs its own check.
- [x] CI runs the standard-library unit suite on pull requests and on pushes to `main`. External-data tests skip when their raw source is absent.
- [x] Configuration, seeds, source versions, and expected outputs are documented for the headline result ([REPRODUCING.md](REPRODUCING.md), D-107 since 2026-12-24). Publishing its checkpoints and data is still open.
- [ ] No large generated checkpoints, private data, credentials, caches, or local paths are committed.
- [ ] Claims in README match reproducible experiment artifacts.
- [ ] Public issue and contribution templates are added only if maintainers intend to use them.

## Presentation

- [ ] Documentation distinguishes observed, inferred, and synthetic data.
- [ ] Screenshots show actual application behavior and identify the version/scenario.
- [ ] Authorship and project metadata reflect the actual human contributors.
- [ ] Local working instructions and tool configuration are absent from the staged files.
- [ ] Review the files and their metadata before publishing. Three recorded files hold paths of the computer where they were made; the [package](REPRODUCING.md#main-configuration-d-107) carries clean copies.
