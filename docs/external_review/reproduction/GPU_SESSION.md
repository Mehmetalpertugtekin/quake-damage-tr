# Plan for a GPU session of 8 to 10 hours

This plan helps you use a machine with two GPUs well. It covers the two open points of the review.

1. Train D1 and D4 with several seeds and report the range.
2. Test a wider registration search on the tiles at the search limit.

All commands are in this folder. The times below are estimates from our own runs. They depend on the machine.

## Before the session

- Decide which seeds to use. Our retrains used seeds 42 to 46 for D1 and 42 to 45 for D4. If you use the same seeds on your setup, you can compare your table with ours.
- Check that you have your tile package and your xBD data. If you have your own tile package, use it with `--pkg`. Then you skip the rebuild.
- If you do not have a package, build it with `run_all.sh`. This is the slowest part. Most of the time goes to the network.
- Copy results to your own computer before the session ends. The machine is shared and has a time limit.

## Hours 0 to 1: setup

1. Clone the project and this kit. Follow the Setup section of `README.md`. Then set three variables: `export KIT=<folder of this kit>`, `export REPO=~/quake-damage-tr` and `export QD_REPO_RESULTS=$REPO/results`.
2. Install the training packages from `requirements-train.txt` of the project. Also install `pyarrow` and `opencv-python-headless`.
3. Run the tests of the kit: `python -m pytest $KIT/tests`. All tests must pass before you start a long job.
4. Download the xBD data: `python $KIT/train/xbd_prep.py --out ~/xbd`. This is about 24 GB.
5. Check the plan without training: `python train/run_seeds.py ... --dry-run`.

## Hours 1 to 7: seeds

Start both GPUs with one command. Use `tmux` or `nohup`, so that a lost connection does not stop it.

```bash
cd $KIT/train
python run_seeds.py --xbd ~/xbd --pkg ~/quake_work/pkg --out ~/seed_study \
    --seeds 42 43 44 45 46 --gpus 0 1
```

- Every job trains one model for 20 epochs and then scores it on all tiles.
- In our earlier runs, one D1 run took about one hour on one RTX 4090. This is an estimate, and we kept no timing log. Five seeds of both arms are ten jobs. Plan at least five hours on two GPUs, and more for scoring.
- The command skips finished jobs. If it stops, run the same command again. Stop it with Ctrl-C or `kill`. It then ends the running jobs and starts no new one.
- The command checks the folders first. It names every missing folder before it starts.
- Logs are in `~/seed_study/runs/<arm>_s<seed>/`. Read `train.log` first if a job fails.
- The runner orders the jobs by seed. A stopped study still has pairs of D1 and D4.

At the end the runner prints the table of the seeds. You can print it again at any time:

```bash
python summarize_seeds.py --dir ~/seed_study/exp --arms d1 d4
```

It reports the mean and range of the false alarm rate and recall. For two arms it also gives two exact tests. The text of the output states their assumptions.

## Hours 7 to 9: wider registration search

Run `phase2_wider_search.py` with the command in its first lines. It needs the unshifted post-event crops from `run_all.sh` step 4. It also needs the released ONNX models.

The script scores the released models, so it uses a GPU if one is free. Start it after the seed jobs end. You can also start it earlier on a GPU that is idle. Set `CUDA_VISIBLE_DEVICES` for that.

## Last hour: collect the results

- Copy `~/seed_study/exp/`, `~/seed_study/seed_summary.csv` and the phase 2 folder to your computer. The files are small.
- Do not copy `runs/*/last.pt`. They are large. Keep `best.pt` of each run if you want to score the models again.
- Write down the exact commit of the project, the commit of this kit, and the package versions with `pip freeze`.

## What to report

- The range and the mean for D1 and D4, with the number of seeds.
- Your seed 42 result next to your released model. One seed does not decide the claim.
- That the same seed can give different results on another setup. We saw this: our seed 42 gave 20.3 percent false alarms, and your run gave 37.7 percent.

## Notes on safety

- Load only checkpoints that you trust. The kit refuses files that need full unpickling. Set `QD_TRUST_CHECKPOINTS=1` only for your own files.
- Do not leave keys or passwords on a shared machine.
