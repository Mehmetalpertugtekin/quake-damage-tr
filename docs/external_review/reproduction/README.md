# Reproduction kit: rebuild and first check

This kit rebuilds the tile package from public data. Then it checks that the released ONNX models give the published per-building verdicts.

Do this check first. The later experiments are only useful if it passes.

The scripts import `quakedmg` from a clone of the project. They do not change the project.

## What we already checked

- `common.building_rows` reproduces all 67,856 published buildings in 1,105 tiles. There are 0 mismatches against the real BRIGHT label rasters.
- All scripts ran from start to end on the synthetic tile of the project. A wrong verdict is reported as CHECK, with exit status 1.
- We ran the full kit on a rented GPU machine. The agreement with the published tables was 99.25, 99.42 and 99.46 percent for D1, D3 and D4.

## What you need

- Linux or macOS, Python 3.11 and an internet connection.
- About 20 GB of free disk. The package uses symbolic links, not copies.
- A GPU is optional. A CPU needs about 1 second for each tile and model.

The slow step is step 4. It reads a window of each tile from remote Maxar files. You can run it again after a break. It skips the tiles that it already has.

## Setup

You need two things: the project at commit 01e56f8, and this kit. Keep them in two separate folders. The kit is in the folder `docs/external_review/reproduction` of this pull request. After a merge, it is in the same place in `main`.

```bash
git clone https://github.com/Mehmetalpertugtekin/quake-damage-tr ~/quake-damage-tr
git -C ~/quake-damage-tr checkout 01e56f8
export KIT=$HOME/reproduction   # full path of a copy of the kit folder
python3.11 -m venv ~/qd-venv && source ~/qd-venv/bin/activate
pip install -r ~/quake-damage-tr/requirements.txt && pip install -e ~/quake-damage-tr
```

For a GPU, replace `onnxruntime` with the GPU build that matches your CUDA version.

## Run

```bash
export REPO=~/quake-damage-tr
export WORK=~/quake_work
bash $KIT/run_all.sh
```

Use the full path of `run_all.sh`. The script finds the other kit scripts by its own folder.

You can also run the steps of `run_all.sh` one by one. There are eight commands.

With two GPUs, run `rescore_onnx.py` twice. Use `--shard 0/2` and `--shard 1/2`. Set `CUDA_VISIBLE_DEVICES` to 0 and 1. Then run `compare_published.py` once.

## How to read the result

`compare_published.py` prints three things for each model.

- The share of buildings with the same class and area. It must be 100 percent. This shows that your label rasters are the same as the published ones.
- The verdict agreement. Expect about 99 percent or more.
- The false alarm rate, recall and precision on the test half. It shows the published value and your value, for the whole test half and for each scene.

Exit status 0 means that all three models pass. A missing model, or a missing building, is a failure. A run must compare every published building of every model.

Published test half values: D1 gives 37.7 percent false alarms, recall 0.703 and precision 0.024. D3 draw 0 gives 10.2 percent, 0.593 and 0.069. D4 gives 16.2 percent false alarms and recall 0.537.

If the class and area agreement is below 100 percent, check steps 1 and 2.

If the verdicts differ in all tiles of one scene, look for "scene mismatch" in `alignment_log.csv`. Step 5 does not shift a crop from another scene. Delete those `*_post_raw.tif` files. Then run steps 4 to 6 again.

## Later experiments

- `phase2_wider_search.py` runs a wider registration search for the tiles at the 32 pixel limit.
- `phase3_paired_scenes.py` scores the same tile with different post-event images. It needs the list of all candidate scenes. Make it first from the work folder: `cd $WORK && python $REPO/scripts/find_maxar_post.py --top 30 --out data/interim/tile_to_maxar_post_top30.csv`. Then pass this file with `--cands`.
- The folder `train/` has the code for the retraining study.
- `train/run_seeds.py` trains D1 and D4 for many seeds on several GPUs and scores each run. It resumes after a stop. `--dry-run` prints the commands.
- `train/xbd_prep.py --limit-per-split 1` downloads only the first shard of each split, about 640 pairs. Use it for a quick test of the pipeline.
- `train/summarize_seeds.py` prints the false alarm rate and recall of every seed, the mean and the range. It also gives an exact pooled test and an exact paired test. It reads only small CSV files.
- `GPU_SESSION.md` is a plan for a session of 8 to 10 hours on two GPUs.
- `tests/` has tests of the kit. Run `python -m pytest $KIT/tests`. Tests that need PyTorch skip themselves if it is missing.

The retraining study needs PyTorch and the packages in `requirements-train.txt` of the project. It also needs `pyarrow` and `opencv-python-headless`. Run the commands below from the folder `reproduction/`. The tile package is the folder that `run_all.sh` creates (`$WORK/pkg`).

```bash
python train/xbd_prep.py --out ./xbd                                   # about 24 GB of xBD data
python train/train_d1.py --xbd ./xbd --out ./runs/d1_s42 --seed 42      # about 1 hour on one GPU
python train/train_d1.py --xbd ./xbd --out ./runs/d4_s42 --seed 42 --minor-to intact
python train/run_experiments.py zeroshot --ckpt runs/d1_s42/best.pt --pkg $WORK/pkg --out exp --tag d1_s42
python train/run_experiments.py draws --ckpt runs/d1_s42/best.pt --pkg $WORK/pkg --out exp --design random --draws 12
python train/run_experiments.py loso  --ckpt runs/d1_s42/best.pt --pkg $WORK/pkg --out exp --draws 3
python train/resolution_control.py --pkg $WORK/pkg --models ~/quake-damage-tr/models --repo ~/quake-damage-tr --out exp/res --model-spec d1_s42=runs/d1_s42/best.pt
```

Use `python train/run_experiments.py --help` for the other options.

The scripts find each other by the folder where they are. They read the project results from the folder in the variable `QD_REPO_RESULTS`. Set it to `$REPO/results` before you start them, and start them from `$KIT`.

## Result tables

The folder `results/` has the small result tables behind the numbers in the reviews. Run `python results/results_run3/final_seeds.py` to print the table of the five D1 seeds and the four D4 seeds.

## Notes

The retrained models are copies of the recipe in the notebooks. They are not the original checkpoints.

The training scripts load checkpoints with the restricted loader of PyTorch (`weights_only=True`). They refuse a file that needs full unpickling. If you trust such a file, set `QD_TRUST_CHECKPOINTS=1`.

The tables in `results/` and the files `disagreements_*.csv` hold building-level verdicts of research models. Do not use them for decisions about single buildings.

The 600 m buffer in `run_experiments.py loso` uses distances in UTM zone 37N. If PROJ is missing, it falls back to a flat approximation. The old flat distance kept a different set of tiles for three scenes. So new leave-one-scene-out draws differ from the committed `loso_full_summary.csv`.
