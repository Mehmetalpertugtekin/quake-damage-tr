# Short review of quake-damage-tr (main, commit 01e56f8)

This is a short summary for the author. The full review has the evidence.

Each item tells you three things. It tells you what we found. It tells you if the README already says it. It gives you the cost of the fix.

## Terms

- **False alarms.** The share of intact buildings that the model calls destroyed.
- **Recall.** The share of destroyed buildings that the model calls destroyed.
- **AUC.** A score for ranking quality. A value of 0.5 is chance. A value of 1.0 is perfect. We compute it inside one scene, for destroyed against intact buildings.
- **Zero-shot.** A model without any Türkiye training label.
- **D1, D3 and D4.** D1 is trained on xBD only. D3 is D1 fine-tuned on 200 Türkiye tiles. D4 counts xBD minor damage as intact.
- **Scene and tile.** A scene is one satellite image strip. A tile is one crop of it. The data has 10 scenes and 1,113 tiles.
- **Seed.** The number that starts the random choices of one training run.
- **R.** A number from 0 to 1 for the Grad-CAM offsets. A value near 0 means that the offsets have no common direction.

## What is strong

You saved the split. We could rebuild it exactly.

You published the per-building tables, the models and the hashes. This let us check most things from your files.

We compared about 210 numbers in your documents with your committed files. About 190 of them matched. The list of these numbers is not in this pull request.

We rebuilt the tile package from public sources. Your released models gave nearly the same verdicts on it. The agreement was 99.3 to 99.5 percent.

You also reported results that go against your own method. Three examples are the raw alignment run, the weak control points and the re-score difference.

The coverage check and the rule baseline are fair.

## What needs work, most important first

### 1. One scene gives the recall result

Scene 10300500D9F8CC00 is in the test half only. Its image angle is 43.6 degrees. It has 340 of the 501 destroyed test buildings.

Without this scene, zero-shot recall falls from 0.70 to 0.53. Fine-tuned recall falls from 0.53 to 0.26.

The drop in false alarms does not depend on this scene.

README line 76 names the scene, but only as a note on angle.

Fix: add a table for each scene and a mean over the scenes. This takes a few hours.

### 2. The zero-shot numbers come from one training run

We trained D1 five times with your recipe. The xBD test score was 0.80 to 0.83. Your score is 0.82.

On the Türkiye test half, false alarms were 20 to 33 percent. Recall was 0.49 to 0.72.

The ranking quality changed much less. Within-scene AUC was 0.67 to 0.73.

Your run gave 37.7 percent false alarms and 0.70 recall. This is 4.8 points above our highest value. All five of our runs had lower false alarms than yours. You published one D1 run. More seeds would show the spread. Our models are copies of your recipe. We do not have your checkpoints. Your run used seed 42, and our seed 42 copy gave 20.3 percent. So the same seed does not give the same result on another setup.

The README does not say this yet.

Fix: give ranges over at least three seeds. One run takes about one hour on an RTX 4090 GPU.

### 3. Fine-tuning helps, but least in the 43.6 degree scene

We held out each scene in turn. We fine-tuned on 200 tiles from the other scenes. We kept a 600 m buffer around the held-out scene.

For all ten held-out scenes together, false alarms fell from 23 to 7 percent. The mean over the scenes fell from 18 to 5 percent. Recall stayed about equal. A second base model gave the same result.

The snow scene (44.2 degrees) went from 83 to 3 percent.

The 43.6 degree scene went from 29 to 26 percent. Single draws gave 15 to 42 percent there. With your released models (draw 0), this scene went from 67 to 30 percent. The mean of your three draws is 20 percent.

Ranking got better in the oblique WV02 scenes. In the 43.6 degree scene, the AUC rose from 0.65 to 0.79. It did not rise in the near vertical scenes.

A frozen encoder gave 2 percent false alarms and recall 0.37. The AUC values differ by 0.012. The README shows this mode in a figure, but not in the text.

### 4. The intervals count tiles, not scenes

The test half has 7 scenes in 9 blocks.

The registration gain is 9.2 points. By tile, the interval is 8.4 to 9.9. By scene, it is 2.0 to 12.7. This range is rough, because there are only seven scenes.

README line 77 says this for the angle result only.

Fix: label the intervals as tile level. Add an interval by block or by scene.

### 5. The split is not at the level of the acquisition

Three of the seven test scenes also have pool tiles. This is 137 of 580 test tiles. 40 test tiles touch a pool tile.

README line 21 says no test building had its neighbourhood seen. This is a little stronger than the data show.

Fix: change the sentence. Report the four test-only scenes in a separate table.

### 6. The registration search stops at about 32.5 pixels

This happens on 214 tiles. 155 of them are in the 43.6 degree scene.

We ran a wider search of 60 pixels. On the affected tiles of that scene, it lowered false alarms by 0.5 to 2.7 points. The main pattern stays the same, but you should flag the limit.

The README does not say this yet.

### 7. The higher-angle image gives more false alarms, but other factors differ too

We used the same tiles and the same labels. We changed the post-event image. The date, the resolution and the viewing direction also differ.

A 29 degree WV02 scene gave 20 percent false alarms. A 40 degree WV02 scene gave 65 percent. A retrained model gave 7.5 percent and 27.8 percent. The rise is about half as large.

WV03 and GE01 scenes at 6 to 28 degrees stayed at 2 to 6 percent on the test tiles.

Sensor, native resolution and town change together. We cannot separate them with ten scenes. WV02 images have 0.6 to 0.9 m native resolution. The tiles use a grid of 0.31 to 0.36 m.

When we resampled the tiles to an xBD pixel size, most of the WV02 excess went away. Recall also fell, from 0.70 to 0.46 or less.

README lines 18 and 75 to 77 call the angle result an association. This is correct. They do not name the sensor and the native resolution.

### 8. The label convention result did not reproduce in our re-run

We trained D4 four times. The false alarms were 29 to 44 percent. The mean was 36 percent.

Five D1 runs gave 20 to 33 percent. The mean was 26 percent. The difference has p about 0.07 when we mix all nine runs. When we pair the four shared seeds, p is 0.25. So the evidence is weak.

Your released D4 gave 15.8 percent in our re-score, so that number is confirmed. Our four copies gave 29 to 44 percent. Your seed 42 gave 16.2 percent, and our seed 42 copy gave 37.3 percent. Four runs cannot show that your number is wrong.

The README shows one run for each arm.

Fix: use several seeds for each arm, or say that it is one run.

### 9. The Grad-CAM direction claim mixes two effects

The code uses the first 15 buildings that the model calls destroyed in each tile, in raster order. It cuts the windows at the crop edge.

We found 50 windows that are not cut. On these windows, R is 0.07, against 0.37 for all windows.

README line 90 says "not proof". It does not give this reason.

Fix: remove the claim, or repeat it with random samples.

### 10. Quick fixes

- Correct a few old numbers and paths.
- Make the number tests stronger.
- Add a validation set for the fine-tuning choices. Each draw leaves about 333 pool tiles unused, and they can serve. Only 121 tiles are in none of your three draws.

## If you fix five things

The full review has a longer list.

1. Add a table for each scene, and a mean, to the README and the model card. This takes hours.
2. Give zero-shot and fine-tuned numbers as ranges over at least three seeds. This takes hours on a GPU.
3. Change three claims: README line 21, the Grad-CAM text and the D4 text. This takes hours.
4. Label the intervals as tile level. Add an interval by block or by scene. This takes hours.
5. Flag the shifts that hit the search limit. Widen the search for the oblique scenes. This takes hours to one day.

## What stays safe after these fixes

Zero-shot transfer from xBD to this event gives many false alarms at the built-in decision rule.

Fine-tuning on 200 local tiles lowers the mean false alarms in all ten held-out scenes. This is true on two base models. Recall stays about equal overall. In the 43.6 degree scene the relative drop is only 11 to 19 percent. This is 3 to 7 points. Single draws there can be worse than zero-shot.

False alarms rise strongly with image angle from about 30 to 41 degrees inside WV02. The date and the native resolution also differ between these scenes.

Per-tile registration is better than none. Its gain over one shift for each scene is small.

## How we did this, and the limits

We split the repository into six parts and checked each part. We also ran parts of it on a rented GPU machine. We rebuilt the tile package from public data. We scored the released models again. We trained D1 five times and D4 four times. We ran 24 fine-tuning draws on each of two bases. We ran the leave-one-scene-out tests, a resolution test and a test with two images of the same tile.

The retrained models are copies of your recipe. They are not your checkpoints.

We did not run your notebooks. They ran on Colab and have no saved outputs.

We did not run Docker.

We fine-tuned on two of the five bases. The AUC values, the xBD scores, the resampling results and the Grad-CAM check need files that are not in this pull request.
