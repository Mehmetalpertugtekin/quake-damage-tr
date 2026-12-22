# External review of this project

This folder has an external review of the project at commit 01e56f8.

The folder only adds new files. It does not change any file of the project.

## Files

- `REVIEW_SHORT.md`: a short summary. Read this first.
- `REVIEW_FULL.md`: the full review. It has the evidence for each finding and the appendices.
- `tr/REVIEW_SHORT_TR.md` and `tr/REVIEW_FULL_TR.md`: Turkish versions of the two reviews. If the texts differ, the English text is right.
- `reproduction/`: the scripts and the small result tables from the second run. It also has a multi-seed runner, a summary script, tests and a plan for a GPU session (`GPU_SESSION.md`).

## What the second run did

- It rebuilt the tile package from public data.
- It scored the released models again.
- It trained D1 five times and D4 four times.
- It ran the fine-tuning draws and the leave-one-scene-out tests.
- It ran a resolution test and a test with two images of the same tile.

## Notes

Read `reproduction/README.md` first. The scripts find each other by their own folder, so you can run them from any place.

The retrained models are copies of the recipe in the notebooks. They are not the original checkpoints.
