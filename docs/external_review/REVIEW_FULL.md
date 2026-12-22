# Review of quake-damage-tr (main, commit 01e56f8)

*We reviewed the full `main` tree at commit 01e56f8. The commit id only names the version that we reviewed. It is not a diff. You asked for this review, and we wrote it to be useful. Each finding says if the README already says it. Each finding also says how much the fix costs.*

## Terms used in this review

- **False alarm rate.** The share of intact buildings that the model calls destroyed. In the text we write "false alarms" for this share.
- **Recall.** The share of destroyed buildings that the model calls destroyed.
- **Precision.** The share of destroyed calls that are correct.
- **AUC.** A score for ranking quality. It is the chance that a destroyed building gets a higher score than an intact building. A value of 0.5 is chance. A value of 1.0 is perfect. We compute it inside one scene, so that differences between scenes do not change it. It compares destroyed buildings with intact buildings and leaves out damaged buildings.
- **Decision rule.** The built-in rule that turns the model output into one class for each building. It is a majority vote over the pixels of the building.
- **Operating point.** The false alarm rate and the recall that the decision rule gives.
- **Scene.** One satellite image strip, taken at one time. The data has ten scenes.
- **Tile.** One crop of 1024 by 1024 pixels. The data has 1,113 tiles.
- **Pool and test.** The two halves of the geographic split. The pool half supplies the fine-tuning tiles. The test half is for scoring.
- **D1, D3 and D4.** D1 is the model trained on xBD only. D3 is D1 fine-tuned on 200 Türkiye tiles. D4 is trained on xBD with minor damage counted as intact.
- **Zero-shot.** A model without any Türkiye training label.
- **Seed.** The number that starts the random choices of one training run. Different seeds give different models.
- **Draw.** One random choice of the tiles for fine-tuning.
- **Leave-one-scene-out.** We hold one scene out. We fine-tune on tiles of the other scenes. We score only the held-out scene.
- **Registration.** The step that shifts the post-event image so that it matches the pre-event image.
- **Native resolution.** The pixel size of the sensor. The tiles use a grid of 0.31 to 0.36 m. Some sensors have a coarser native pixel.
- **WV02, WV03 and GE01.** The names of three satellite sensors in the data.
- **R.** A number from 0 to 1 for the Grad-CAM offsets. A value near 0 means that the offsets have no common direction. A value near 1 means that they point the same way.
- **Grad-CAM.** A method that shows where the model looks.
- **BatchNorm adaptation.** A step without labels that recomputes the image statistics inside the model.

## 1. Summary

**What is strong.** This project is more open than most projects.

- You saved the split. We could rebuild it exactly.
- You published the per-building tables, the models and the SHA-256 hashes. This made most of our review possible.
- The alignment uses no labels and no model output.
- The bootstraps are paired, and they reproduce exactly.
- You gave the rule baseline a fair chance.

You also published results that go against your own method.

- In the raw alignment run, one shift for each scene is better than the per-tile method (README L54 to 58).
- The poor control-point result is in the README (L61 to 63).
- The zero-shot re-score difference is in the README (L44 to 45).
- You published a coverage sensitivity analysis.
- You committed the failed first round of control points as `*_v1_unchecked`.

We compared about 210 numbers in your documents with your committed files. About 190 of them matched. The headline table has no arithmetic error.

**What needs work.** Our questions are about what the numbers mean.

- The effective sample for the headline claims is seven test scenes.
- One scene holds 340 of the 501 destroyed buildings.
- Angle is mixed with sensor, native resolution and town. Ten scenes cannot separate these factors.
- The registration search reaches its limit in the scene that matters most.
- Several claims that explain the results are stronger than the evidence. These are the claims about angle, Grad-CAM, label convention and registration gain. But the README body is already careful about some of them.

**The single message for the author.** The direction of your work is sound. Show results for each scene. Give effect sizes as ranges. Treat the angle, Grad-CAM and registration claims as hypotheses.

**What we ran and what we did not run.** We rebuilt the tile package from public data. The released models reproduce the published verdicts.

We ran the checks below on a rented GPU machine (2×RTX 4090). Appendix D and E have the details.

- The registration checks and the paired-scene checks.
- A resolution control.
- A retraining study. It has these parts:
  - We retrained D1 five times and D4 four times.
  - We fine-tuned two of the D1 bases. Each base had 12 random draws and 12 stratified draws.
  - We ran 12 frozen-encoder draws and 30 label-efficiency draws on one base.
  - We ran 60 leave-one-scene-out runs.
  - We ran label-free adaptation.

We did not run your notebooks themselves. Docker was not available, so we judged the behaviour of the container from the files. Appendix B lists the items that we could not reproduce. We mark these items as estimates or suspicions throughout the review.

**The most important new results of the retraining study (F8 to F10).** The headline zero-shot numbers come from one training run. They are 37.7 percent false alarms and recall 0.70.

We retrained the zero-shot model five times with your recipe. The xBD test score stays within ±0.02 of your score. The five zero-shot models give 20 to 33 percent false alarms. The mean is 26 percent. Recall is 0.49 to 0.72. Ranking quality varies much less. The within-scene AUC is 0.67 to 0.73.

Your 37.7 percent is 4.8 points above the highest of our five runs. It is about 2 standard deviations (SD) above their mean. This is high, but it is still plausible for five runs.

The swing between runs that differ only in the seed is 13 points of false alarms and 0.23 of recall. This swing is larger than the recall change from fine-tuning in your README, which is 0.17. It is also larger than the registration gain in your README. It is more than half of the gap between D1 and D4 in your README, which is 21.5 points.

We fine-tuned two of the retrained bases. These two have the lowest zero-shot false alarms. On these two bases, fine-tuning cuts false alarms by about 2.3 to 2.4 times without lowering recall. This is also true on scenes that the fine-tuning never saw. The leave-one-scene-out runs show this, and the result repeats on both bases. There is one important exception, the 43.6 degree scene.

Our runs do not reproduce the label-convention explanation (D4). Four retrained D4 models give 29 to 44 percent false alarms. The mean is 36 percent. This is higher than the mean of the five D1 models, which is 26 percent. It is not lower.

## 2. Main findings

Each finding says what we found and where the README already says something about it. It also gives the cost of the fix and the fix. We set the severity for a graduation project by one student on one event.

### F1. The recall and ranking headlines depend on one scene, but the false-alarm result does not. (High priority)
- Scene `10300500D9F8CC00` has an image angle of 43.6 degrees. It is in the test half only. It holds 340 of 501 destroyed test buildings.
- Without this scene, zero-shot false alarms go from 37.7 percent to 24.5 percent. Zero-shot recall goes from 0.70 to 0.53. Fine-tuned recall goes from 0.53 to 0.26. For draw 0, fine-tuned recall goes from 0.59 to 0.29.
- Fine-tuned false alarms fall in all 7 test scenes for all 3 draws. This includes the unseen 43.6 degree scene, where they fall from 66.9 percent to 19.9 percent on average over the three draws. The released model is draw 0. It falls from 66.9 to 29.9 percent. So the false-alarm direction is robust.
- Fine-tuned recall by angle bin is 0.32, 0.20 and 0.64. Zero-shot recall in the same bins is 0.46, 0.50 and 0.79. The angle table in the model card shows false alarms only.
- The demo itself flags some tiles as reliable. These tiles hold 139 destroyed buildings. On these tiles, recall is 0.25 fine-tuned against 0.49 zero-shot. 72 percent of destroyed buildings are in tiles that the demo flags as unreliable.
- Consider the statement that "the first 500 hold 141 destroyed buildings with the fine-tuned model (draw 0), against 18 zero-shot". 433 of the 500 buildings and 123 of the 141 destroyed buildings are in the 43.6 degree scene. 449 of the zero-shot first 500 come from the snowy 44.2 degree scene. This scene has 14 destroyed buildings. Without this snow scene, the zero-shot first 500 hold 51 destroyed buildings. Without both scenes, the zero-shot first 500 hold 31 destroyed buildings, against 52 for the fine-tuned model.
- We measure within-scene ranking with the AUC of destroyed buildings against intact buildings. We leave out damaged buildings. We use the six test scenes with at least 10 destroyed buildings. Each line below gives the zero-shot value first and the fine-tuned value second. Weighted by destroyed count, the within-scene AUC is 0.67 zero-shot and 0.84 fine-tuned.
  - In the 6.0 degree scene, AUC goes from 0.908 to 0.891.
  - In the 23.1 degree scene, AUC goes from 0.925 to 0.845.
  - In the 27.8 degree scene, AUC goes from 0.934 to 0.937.
  - In the 29.2 degree scene, AUC goes from 0.727 to 0.870.
  - In the 43.6 degree scene, AUC goes from 0.596 to 0.823.
  - In the 44.2 degree scene, AUC goes from 0.708 to 0.919.
- The AUC with all scenes together (the pooled AUC) is 0.72 zero-shot and 0.86 fine-tuned. Scene prevalence mixes into this value. Prevalence is the share of destroyed buildings in a scene. With prevalence alone as the score, the AUC is 0.724.
- In the scenes below about 28 degrees, the data show no ranking gain from full fine-tuning. At matched 5 percent false alarms there, recall is 0.69 zero-shot against 0.58 fine-tuned.
- With a retrained base model (F8), fine-tuned false alarms in the 43.6 degree scene are 25.6 percent, plus or minus 9.3 points. Zero-shot false alarms there are 29.1 percent. So the one scene that holds most destroyed buildings is also the scene where fine-tuning helps least.
- *What the README already says:* README L76 names the scene with 340 of 501 destroyed buildings. It gives the scene as a note on angle. It does not give it as a note on the RQ2 headline. `per_scene.csv`, figure 9 and the angle columns of `summary.csv` already exist.
- *Cost:* low, because the tables exist.
- *Fix:* put the per-scene table, a scene macro-average and recall by angle in the README and the model card. A scene macro-average is the mean over the scenes, with equal weight for each scene. Report recall and capacity on reliable tiles.

### F2. The intervals resample tiles, and the test half is 7 scenes in 9 blocks. (Medium priority)
- The registration gain is 9.2 points. Its interval is 8.4 to 9.9 by tile and 2.0 to 12.7 by scene. The scene interval comes from an exact enumeration of all 7⁷ resamples. This means that we computed every possible resample.
- The change in false alarms from fine-tuning has a tile-level interval of −33.3 to −28.8. At block level, the change is about −31 points. Its block-level interval is roughly −48 to −14.
- Fine-tuned recall is 0.53. Its block-level interval is about 0.14 to 0.64.
- The D4 change in false alarms has a tile-level interval of −23.2 to −19.9. Its block-level interval is about −33 to −9.
- The D4 recall change has an interval of −21 to +0.3 points. This interval includes 0.
- The seven-scene enumeration is a sensitivity range. It is not a calibrated 95 percent interval.
- *What the README already says:* README L77 says "the confidence intervals resample tiles, not scenes". This note is on the angle bullet only. The registration, D3 and D4 intervals carry no such label.
- *Cost:* low.
- *Fix:* label every interval as tile-level. Add a block-level or scene-level range.

### F3. The split is at block level, not acquisition level, and README L21 says more than the data show. (Medium priority)
- The split has 21 blocks. 9 are test blocks and 12 are pool blocks. The split uses one seed.
- Three of the seven test scenes also have pool tiles. These scenes are `E222`, `E29F` and `8327`. They hold 137 of 580 test tiles. So the improvement in the snow scene is partly adaptation inside the scene, not transfer. For draw 0, false alarms there go from 82 percent to 5 percent.
- The other four test scenes hold 466 of the 501 destroyed buildings. They are test-only. So the fine-tuned results there are genuine transfer.
- Depending on the draw, 24 to 31 test tile centres lie within 600 m of fine-tuning tiles. 40 test tiles touch a pool tile of the same scene.
- README L21 says "no test building's neighbourhood was seen". Your comment in notebook 03 already has the correct wording: "except at block borders". Use it in README L21.
- 40 test tiles and 25 pool tiles also borrow registration shifts across the split. This is alignment leakage, not label leakage.
- The two halves differ. Destroyed prevalence is 2.3 percent in the pool and 1.3 percent in the test half. The pool has no scene below 27.8 degrees. It has only 6 tiles at 27.8 degrees.
- *Cost:* low for the wording and a table of seen and unseen scenes. The cost is high for leave-one-scene-out.
- *Fix:* report the four test-only scenes separately. Add a spatial buffer. Use leave-one-scene-out as the main protocol if you have time.

### F4. The registration search reaches its limit on the scene that the result depends on, and the validation does not check that scene. (Medium priority, and the measured effect is modest)
- `ncc_shift_search` allows shifts up to about ±32.5 px.
- 214 of 1,113 tiles have a final shift component within 0.5 px of the limit. We say that these tiles are at the limit. 179 of them are in the test half.
- In the 43.6 degree scene, 155 of the 171 tiles are at the limit. 121 of them are at exactly dx = −32.5. 110 of those 121 have the mark "own".
- In the 44.2 degree scene, 48 of 168 tiles are at the limit. These include 22 of its 66 test tiles.
- 165 "own" estimates in five scenes are at the limit.
- The 179 test tiles at the limit hold 290 of the 501 destroyed buildings. So the ">35 degrees" group is the two scenes where the search reaches its limit.
- `configs/default.yaml` says "observed shifts ~0-20 px".
- **Measured effect (full re-run on a rented GPU box).**
  - We rebuilt the tile package from public data. The three released ONNX models reproduce the published verdicts on it. ONNX is a file format for trained models.
  - The rebuilt package gives the same buildings, class and area for all 67,856 buildings. Verdict agreement is 99.3 to 99.5 percent. False alarms in the test half are within 0.4 points of the published tables.
  - Then we registered all 214 tiles at the limit again, with a ±60 px search.
  - Gradient NCC on a common central box improved on 212 of 214 tiles. NCC is normalized cross-correlation, a score for the match between two images.
  - The median shift change is 9.5 px in the 43.6 degree scene and 12.8 px in the 44.2 degree scene.
  - 7 tiles are still within 0.5 px of the new limit. One estimate lies just beyond it, at 62.5 px.
  - We compared the buildings that both versions cover fully, in the test half.
  - With the wider search, D1 zero-shot false alarms go from 67.0 percent to 64.5 percent. The tile-level interval for the change is −3.4 to −1.6 points. Recall goes from 0.772 to 0.759.
  - For D3 draw 0, false alarms go from 29.2 percent to 27.2 percent. The interval is −2.8 to −1.3 points. Recall goes from 0.781 to 0.790.
  - For D4, false alarms go from 32.2 percent to 31.8 percent. The interval is −1.5 to +0.6 points and includes 0. Recall goes from 0.621 to 0.629.
  - The compared test tiles are 155 in the 43.6 degree scene, 22 in the 44.2 degree scene and 2 in a third scene. So the result is mostly about the 43.6 degree scene.
  - So the search limit explains only about 2 points of the 67 percent and 29 percent false alarms in that scene. The headline pattern does not depend on it. Angle, sensor and resolution remain the open explanations (F5).
  - We used each tile's own wider estimate, whether or not it passes the reliability check. Higher NCC does not prove better ground alignment at 43.6 degrees, because of relief displacement. Relief displacement is the shift of raised objects, such as roofs, in an oblique image. The intervals are tile-level.
- The reliability flag measures the width of the peak. It does not measure if the peak is unique. On a synthetic building lattice (a regular grid of buildings), 39 of 40 estimates were wrong by a full period (one grid step). But the flag marked all of them as reliable. This result is our own estimate. We did not reproduce it with your code.
- The control points cannot check this problem.
  - There are 7 points in 4 tiles. None is in a scene above 31.8 degrees.
  - Two points in one tile are 70 px apart. Their vertical shifts differ by about 15 px. A pure shift cannot explain this.
  - `targets.csv` excludes two points because the target "is on a building roof". You gave the reason for each exclusion. Please also report the result with these two points included.
  - With these two points included, your method (named "ours") has a median error of 6.2 px and a mean of 10.6. The scene-median shift has a median of 7.3 and a mean of 9.6.
  - `consensus_check.py` uses the same NCC estimator as its truth.
- *What the README already says:* README L62 to 63 states the control-point weakness. It says "Seven points support the direction of the result, not precise values". MODEL_CARD L83 to 84 also states it. The README does not say this yet: the shifts at the search limit, the ±32.5 limit and the first-round errors of 65 to 72 px. These errors are in the committed files, but the README does not mention them.
- *Cost:* medium.
- *Fix:* flag and reject peaks at the search limit. Widen the search for the oblique scenes. Add a second-peak check. Report every metric separately for each `align_source` value and each scene. Compute the affected results again. A set of 50+ independent control points with two operators is the expensive part.

### F5. "False alarms follow the image angle": a paired test supports this within one sensor, but other factors still mix in across sensors and towns. (Medium priority)
- The table shows zero-shot false alarms by scene (intact-weighted, pool and test). In the table, off-nadir is the image angle and native GSD is the native resolution.

| catalog id | sensor | off-nadir | native GSD | false alarms |
|---|---|---|---|---|
| 1040010082698700 | WV03 | 6.0° | 0.31 m | 2.1% |
| 1040010083278E00 | WV03 | 27.8° | 0.38 m | 3.0% |
| 1050050044DE7E00 | GE01 | 23.1° | 0.48 m | 3.5% |
| 10300100E2226200 | WV02 | 34.0° | 0.66 m | 16.2% |
| 10300100E26DC400 | WV02 | 29.2° | 0.60 m | 20.1% |
| 10300100E18CB600 | WV02 | 34.1° | 0.67 m | 27.9% |
| 10300100E291D100 | WV02 | 31.7° | 0.63 m | 28.4% |
| 10300100E19A4400 | WV02 | 30.8° | 0.62 m | 38.1% |
| 10300500D9F8CC00 | WV02 | 43.6° | 0.89 m | 66.9% |
| 10300100E29F9100 | WV02 | 44.2° | 0.90 m | 86.9% |

- The three scenes with the lowest false alarms are exactly the three non-WV02 scenes. All three cover one town (İslahiye).
- Within İslahiye the angle changes nothing. The test-only values are 2.1, 3.5 and 2.6 percent.
- The README gives 18.4 percent at 25 to 35 degrees. This bin combines three values. They are 2.6 percent (WV03), 14.0 percent (WV02 at 34 degrees) and 20.1 percent (WV02 at 29 degrees).
- The Spearman rank correlation of false alarms with angle is 0.84. With native GSD it is 0.85. Angle and native GSD correlate at 0.99 (10 scenes).
- The Maxar catalogue used by `find_maxar_post.py` lists more scenes than the ten that you used. It has four further WV02 scenes from 8 February (39.8 to 41.7 degrees) over four cities (649 tiles).
- Also, for 774 of 1,113 tiles, two or more scenes within 10 days fully contain the tile. All 125 İslahiye tiles have three such scenes.
- We ran a paired test on the same tiles with a different post-event image. Details are below.
- The scene choice also used the cloud percentage of a 5 km cell. This gave 70 İslahiye tiles (64 in the test half) the scene at 23.1 degrees or the scene at 27.8 degrees. But the scene at 6.0 degrees fully contains them.
- The model card says "about 0.3 m resolution". That value is the grid spacing. Native GSD is 0.60 to 0.90 m for 988 of 1,113 tiles.
- **Paired result.** We used the same tiles, the same labels and the released models. Only the post-event scene changes. We registered both versions with the same own-shift search of ±60 px (each tile uses its own shift estimate). Both versions fully cover the buildings that we compare.
  - Within WV02, we replaced a scene at 29 to 34 degrees with a scene at 40 to 41.5 degrees. This change raises zero-shot false alarms strongly.
  - Test half, 179 Osmaniye tiles (12,205 intact buildings), from 29.0 to 40.0 degrees: zero-shot false alarms rise from 19.7 to 64.7 percent. The tile-level interval for the change is +42 to +48 points.
  - Test half, 45 tiles, from 34.0 to 41.5 degrees: zero-shot false alarms rise from 9.8 to 84.8 percent.
  - Pool tiles (zero-shot, never seen in training) show three cases. From 34.1 to 40.2 degrees, false alarms rise from 29.2 to 57.7 percent. From 30.8 to 40.5 degrees, they rise from 39.6 to 66.7 percent. From 34.0 to 41.5 degrees, they rise from 14.6 to 72.1 percent.
  - The fine-tuned draw-0 model shows the same direction (179 test tiles: from 0.6 to 19.3 percent). D4 shows it too.
  - Two scenes at nearly the same angle can still differ by about 10 points on the same tiles. One case is the change from 30.8 to 31.8 degrees. There, false alarms go from 42.7 to 32.4 percent. So date, snow and other scene properties also matter.
  - The İslahiye scenes are WV03 and GE01 at 6.1, 23.1 and 28.5 degrees. Within these scenes, false alarms stay between 1.8 and 6.4 percent on the same test tiles. The intervals for the change mostly include 0.
  - So the paired result shows the angle effect directly within WV02 between about 30 and 41 degrees. The effect is absent within the non-WV02 scenes up to 28.5 degrees.
  - The comparison of WV02 against WV03 and GE01 at the same angle is still mixed with other factors. The reason is that no tile has scenes of both sensor families. Each town has scenes of one family only. Also, the scenes with low false alarms are all in one town.
  - The alternative scenes at 40 to 41 degrees are from 8 February. The other scenes are from 11 to 13 February. So the date differs as well.
  - Recall rises with the angle for the same reason: the model makes more destroyed calls. One case is D1 on the Osmaniye test tiles. There, recall goes from 0.46 to 0.83 (41 destroyed buildings).
- **Replicated with the retrained models (both seeds).**
  - Osmaniye test tiles, from 29.0 to 40.0 degrees: false alarms rise from 7.5 to 27.8 percent (seed 42). With seed 43 they rise from 6.1 to 31.3 percent.
  - The next case is 34.0 to 41.5 degrees on 45 test tiles. For the two seeds, false alarms rise from 17.1 to 59.2 percent and from 4.7 to 44.4 percent.
  - Pool tiles, from 34.1 to 40.2 degrees: for the two seeds, false alarms rise from 8.7 to 33.8 percent and from 12.4 to 22.8 percent.
  - With the retrained models, the low-angle WV03 and GE01 scenes stay at 1.2 to 4.9 percent on the test tiles.
  - So the direction of the angle effect within WV02 does not depend on one training run. But its size is about half that of the released model (+20 and +25 points against +45).
- Scene angles in the paired-scene numbers and in Appendix E are the scene values from the catalogue. Examples are 43.7, 29.0, 6.1, 28.5 and 31.8 degrees. The table above uses the median tile angle. The matching table values are 43.6, 29.2, 6.0, 27.8 and 31.7 degrees.
- *What the README already says:* README L18 says "an association across scenes, not a proven cause". README L75 to 77 and MODEL_CARD L87 to 88 say the same in other words. These lines do not name the sensor and the native GSD as factors that mix with the angle. The section heading makes a stronger claim than its body.
- *Cost:* low for text and three columns in `scenes.csv`.
- *Fix:* add platform, native GSD and azimuth to `scenes.csv`. State the paired result in the README. It strengthens your angle claim within WV02. Also say that these data cannot separate the sensor effect at equal angle.

### F6. The Grad-CAM offset statistic mixes in other effects and cannot yet support the oblique-view explanation. (Medium priority, secondary claim)
- In each tile, the script takes the first 15 buildings that the model calls destroyed. It takes them in raster order (row by row from the top). They sit near the top of the tile.
- The script measures a 40 px window clipped at the crop edge. The crop edge clips 87 of 150 windows at the top.
- A uniform heatmap on the same windows gives R = 0.57 (published 0.37). Top-clipped windows alone give R = 0.93 at 272 degrees (observed 265 degrees).
- On the 50 unclipped windows the real Grad-CAM gives R = 0.067, p = 0.80.
- A uniform heatmap is a geometry baseline, not a null model for attention. This baseline shows that the statistic mixes in other effects. It does not show that attention has no direction.
- The oblique sample is the ten tiles of one scene with the most zero-shot destroyed calls. It has 149 false alarms and 1 true collapse. The sample at 6 degrees has 17 true collapses, 20 false alarms and 1 damaged building.
- We compared false alarms only, so that the samples match. The oblique scene has more attention inside the footprint (median 0.22) than the sample at 6 degrees (0.14).
- The method averages the gradient over the whole map for a local target. So heat appears on neighbouring ruins and roads (figure 16).
- The method uses no satellite azimuth (the compass direction of the satellite view). The Rayleigh p-values treat buildings in 10 tiles as independent.
- Readers cannot check this result themselves. The reason is that it needs two PyTorch checkpoints that you did not publish. This is a normal choice. You released the models in the ONNX file format.
- Release the `.pt` files, or say which checks readers can repeat without them.
- *What the README already says:* README L90, "Supporting evidence from one scene per angle, not proof". That covers sample size, but not the sampling or the clipping.
- *Cost:* low to withdraw or relabel as exploratory. Medium to redo. A redo needs a random sample stratified by reference class, symmetric windows, a geometric null model and the azimuth.

### F7. The fine-tuning protocol has no validation set. The released model is draw 0, which has the highest false alarms of the three draws. (Medium priority)
- You report test results for two modes (frozen and full) and three values of k. Here k is the number of fine-tuning tiles. The steps (400) and the learning rate of each mode are fixed in notebook 04. We found no validation set.
- The frozen mode at k = 200 has lower false alarms (6.5, 3.8 and 4.4 percent) and higher precision than the full mode. It appears in figure 8, `summary.csv` and the demo. It does not appear in the README text.
- Class weights use pixel counts from all 533 pool tiles. So even the 10-tile run uses labels from the whole pool.
- The 200 tiles hold 10,916, 10,221 and 10,615 buildings by draw. They hold 355, 265 and 196 destroyed buildings by draw. So the 200 tiles hold about 10,600 labelled buildings. Write "200 tiles" in RQ2.
- Draw 0 did not use 333 pool tiles. None of the three draws used 121 of these tiles. Notebook 06 already scored the 333 tiles.
- For draw 0 on the 333 tiles, false alarms are 5.4 percent, recall is 0.71 and precision is 0.17. The 200 training tiles give 6.9 percent, 0.77 and 0.24. The geographic test half gives 10.2 percent, 0.59 and 0.069.
- These 333 tiles can serve as a validation set.
- The three draws overlap (72, 65 and 71 tiles pairwise, and 20 in all three). The draw seed is also the training seed.
- False alarms are 10.2, 4.9 and 5.1 percent by draw. The draws hold 355, 265 and 196 destroyed buildings. At k = 10 they hold 8, 35 and 1 (recall 0.18, 0.37 and 0.01).
- The number of destroyed buildings in a draw does not explain the draw-to-draw variation. With 12 draws at k = 200 on the retrained base, the rank correlation between destroyed pixels in the draw and test recall is only +0.10 (random draws) and +0.17 (stratified draws). Draw-to-draw variation is still large (F8).
- Draw 0 has the highest false alarm rate of the three draws. You use it for calibration, capacity, review, Grad-CAM, the demo and the released ONNX file. But the release notes quote the three-draw mean (6.7 percent).
- For the text "fewer than 1 in 10 *destroyed* calls is correct", the precision is 0.069, 0.109 and 0.114 by draw.
- A related point is in the calibration analysis. The false alarm target for the pool-fitted threshold comes from the fine-tuned model. It is the false alarm rate of that model on the test half (10.2 percent). The README says that the best-case row uses a threshold chosen on the test half. The pool row has no such note.
- Pool-chosen results at that target are 3.3 percent false alarms with recall 0.106. At the pool max-F1 cutoff they are 10.4 percent false alarms and recall 0.283. The fine-tuned model gives 10.2 percent and 0.593.
- *What the README already says:* n = 3 (README L41) and "draw 0" (L66, L81, MODEL_CARD L12).
- *Cost:* low for the pool rows and the wording. Medium (GPU) for more draws.
- *Fix:* use the unused pool tiles as a validation set. Use at least 10 draws stratified by positives, with separate draw and training seeds. Quote draw-0 numbers for the released file.

### F8. The main zero-shot numbers come from one training run. Copies of the recipe give other values. This shows the spread of the recipe, not an error in your run. (High priority)
- **Setup.**
  - We retrained D1 five times, with seeds 42 to 46. We used the notebook-02 recipe on the same xBD mirror.
  - Each retrain uses 6,177 training pairs and 20 epochs. It uses AdamW 1e-4, a cosine schedule, the CE + Lovász loss and 512 crops. We chose the model on 200 hold tiles.
  - The pooled xBD test score is 0.813, 0.815, 0.811, 0.827 and 0.803 for seeds 42 to 46. Your score is 0.821.
  - The scores for each event follow your pattern (Mexico 0.24 to 0.25). So the retrain is a faithful reproduction of the xBD side.
  - We fine-tuned only the two base models with seeds 42 and 43. For fine-tuning, we used your recipe with three deliberate changes.
  - First, the class weights come from the 200 drawn tiles only. Second, the draw and the training each have a separate seed. Third, we seed the data-loader workers ourselves. New versions of PyTorch also seed NumPy in the workers.
- **Zero-shot on the Türkiye test half, five retrained seeds.**
  - In seed order, false alarms are 20.3, 21.3, 24.0, 32.9 and 31.7 percent (mean 26.0 percent). Recall is 0.49, 0.55, 0.65, 0.70 and 0.72.
  - Your single run gives 37.7 percent false alarms and recall 0.70.
  - Your runs used seed 42. Our seed 42 copies give 20.3 percent for D1 and 37.3 percent for D4. Your released models give 37.7 and 16.2 percent. So the same seed does not give the same result on another setup.
  - In the 43.6 degrees scene, the five seeds give false alarms of 29, 38, 42, 67 and 62 percent. Your run gives 66.9 percent.
  - Ranking varies much less than the operating point. The destroyed-weighted within-scene AUC is 0.709, 0.713, 0.730, 0.666 and 0.706 (mean 0.705).
  - Seed 45 has both the highest false alarms and the lowest AUC. For your model, this AUC is 0.668.
  - So a large part of the run-to-run difference comes from the position of the built-in decision rule on the probability scale. The spread is large.
  - The 37.7 percent figure (RQ1) and the recall change from 0.70 to 0.53 (RQ2) belong to one point in this spread. We recommend that you give them as ranges over several training seeds.
  - The fine-tuning results below use the two bases with lower false alarms (seeds 42 and 43). On a base with 32 percent false alarms, the relative decrease can be different. We did not check this.
- **Fine-tuning on the retrained base.** The base is the seed-42 model. The draws come from your pool. We scored on your test half.
  - 12 random draws of 200 tiles give false alarms of 8.5 percent plus or minus 3.0 points (range 3.4 to 12.6 percent). Recall is 0.53 plus or minus 0.06 (range 0.40 to 0.60). Precision is 0.08.
  - 12 draws stratified by destroyed content give false alarms of 10.8 percent plus or minus 3.3. Recall is 0.58 plus or minus 0.07.
  - False alarms fall by a factor of about 2.4. Your single base gives a factor of 5.6. Recall does not fall (from 0.49 to 0.53).
  - We computed within-scene AUC on 3 draws. The destroyed-weighted value goes from 0.709 to 0.82.
  - In the 43.6 degrees scene, AUC goes from 0.651 to 0.79. In the 29.0 degrees scene, it goes from 0.775 to 0.83. In the 44.2 degrees snow scene, it goes from 0.613 to 0.88.
  - In the near-vertical scenes, AUC stays the same or goes down (GE01 at 23.1 degrees, from 0.925 to 0.86).
  - So the ranking gain is real. It is limited to the oblique and WV02 scenes.
- **Replication on the second seed.**
  - The seed-43 base gives zero-shot false alarms of 21.3 percent and recall 0.55.
  - 12 random draws give false alarms of 9.2 percent plus or minus 4.3 and recall 0.59 plus or minus 0.08.
  - 12 stratified draws give false alarms of 11.9 percent plus or minus 5.3 and recall 0.62 plus or minus 0.10.
  - The 43.6 degrees scene gives false alarms of 28.4 percent plus or minus 13.5 after fine-tuning, against 38.0 percent zero-shot.
  - In leave-one-scene-out on the seed-43 base, pooled false alarms go from 23.9 to 7.0 percent. Recall goes from 0.62 to 0.59.
  - In the snow scene, false alarms go from 78.5 to 3.2 percent. In the 43.6 degrees scene, they go from 38.0 to 30.7 percent. Every other scene improves.
- **Leave-one-scene-out.** We made 30 runs on the seed-42 base. We held out each of the 10 scenes in turn. We used 3 draws of 200 tiles from the other scenes, outside a 600 m buffer.
  - We scored each held-out scene only with models that never saw it. Over all ten held-out scenes, false alarms go from 23.4 to 6.7 percent. Recall goes from 0.59 to 0.57.
  - The next lines give false alarms by scene, from zero-shot to fine-tuned.
  - The 44.2 degrees snow scene goes from 83.4 to 2.8 percent. Its recall goes from 0.94 to 0.48.
  - The 30.8 degrees scene goes from 15.0 to 3.6 percent. The 29.0 degrees scene goes from 7.1 to 0.7 percent. The 34.1 degrees scene goes from 8.5 to 5.2 percent.
  - The 43.6 degrees scene goes from 29.1 to 25.8 percent. The draws there range from 15 to 42 percent.
  - The three near-vertical or low-angle WV03 and GE01 scenes have 1.6 to 2.9 percent zero-shot. They have 1.1 to 2.0 percent after fine-tuning.
  - So the snow-scene improvement is not only within-scene adaptation (F3).
  - We used two bases, the two with the lowest zero-shot false alarms. On both bases, mean false alarms fall in every held-out scene.
  - The fall is strong in the WV02 scenes. It is under 1 point in the near-vertical WV03 and GE01 scenes.
  - Some scenes lose recall (snow scene from 0.94 to 0.48, 29.0 degrees scene from 0.29 to 0.17).
  - The 43.6 degrees scene shows no reliable gain. Some single draws there are worse than zero-shot.
  - On seed 42, one draw gives 42.3 percent against 29.1 percent zero-shot. On seed 43, one draw gives 48.2 percent against 38.0 percent zero-shot.
- **Label efficiency.** This uses the seed-42 base, random draws and the test half. Here k is the number of tiles in one draw. We made 6 draws for each k, except k = 200, which has 12.
  - Zero-shot gives 20.3 percent false alarms and recall 0.49.
  - In the lines below, the percent values are false alarms.
  - k = 10: 7.0 percent plus or minus 5.1 and recall 0.27 plus or minus 0.20.
  - k = 25: 7.2 percent and recall 0.33 plus or minus 0.24.
  - k = 50: 6.2 percent and recall 0.42 plus or minus 0.13.
  - k = 100: 9.3 percent and recall 0.53 plus or minus 0.10.
  - k = 200 (12 draws): 8.5 percent plus or minus 3.0 and recall 0.53 plus or minus 0.06.
  - k = 400: 9.4 percent plus or minus 5.4 and recall 0.53 plus or minus 0.13.
  - So a few tiles already lower false alarms. But recall is not reliable below about 100 tiles. There is no gain beyond about 100 to 200 tiles.
  - The 43.6 degrees scene stays at 16 to 28 percent false alarms for every k.
- **Frozen encoder.** This is decoder-only fine-tuning with k = 200 and 12 draws.
  - False alarms are 2.3 percent plus or minus 1.0. Recall is 0.37 plus or minus 0.07. Precision is 0.18.
  - The 43.6 degrees scene gives 5.8 percent false alarms. Full fine-tuning gives 25.6 percent there.
  - Within-scene AUC is the same as with full fine-tuning. The destroyed-weighted value is 0.830, against 0.818 for full fine-tuning.
  - So the two modes differ in operating point, not in ranking.
  - Your notebooks ran this mode. Figure 8 in the README shows it. The text of the README and the model card do not describe it yet.
- **Caveats.**
  - Your checkpoint and ours can differ in small details. Your `config.json` and `history.csv` files record your settings and your training curves. The library versions and the hardware can still differ.
  - The retrained models are reconstructions, not your checkpoints. You trained those on Colab and they are not published.
  - The released ONNX files (the exported models) do not permit fine-tuning, because the export folds BatchNorm into the convolutions.
  - So the conclusions from the retrain apply to the recipe, not to the released model.
  - We repeated the fine-tuning draws and the leave-one-scene-out runs on the seed-43 base. The results agree (see above). We did not repeat them on the other three seeds.
  - Five zero-shot seeds are a small sample of training variation.
  - Your 37.7 percent is 4.8 points above the observed range (20.3 to 32.9 percent). It is about 2 standard deviations (SD) above the mean of the five.
  - So it looks like a high but plausible result of one training run. It does not look like a wrong number.
  - The test-half intervals are across draws, not across scenes.
  - We did not reproduce the released fine-tuned model (D3) as such. We retrained D4 (F10).
- *What the README already says:* n = 3 draws (README L41). The README does not say this yet: the seed-to-seed variation of D1.
- *Cost:* about an hour for each D1 retrain on one RTX 4090 GPU.
- *Fix:* report D1 over at least 3 seeds with ranges. Compare fine-tuning with zero-shot at matched operating points. README L71 to 73 already does this for D1 and D4. Give the leave-one-scene-out table.

### F9. A training-free resampling of the tiles removes much of the zero-shot false-alarm excess, mostly by shifting the operating point. Label-free BatchNorm adaptation does not help ranking. (Medium priority)
- **Resolution control.** We used the released models on the test half, with no retraining.
  - We resampled the tiles to a coarser pixel size before inference. Scale 0.625 gives about 0.5 m. Scale 0.5 gives about 0.63 m. We resized the probabilities back to 1024 px.
  - The zero-shot false alarms of D1 go from 37.3 to 14.2 to 8.8 percent. Recall goes from 0.70 to 0.46 to 0.36.
  - The effect is limited to the WV02 scenes. These scenes have a native resolution of 0.6 to 0.9 m. The tiles show them upsampled to a grid of 0.31 to 0.36 m.
  - The 43.6 degrees scene goes from 66.6 to 23.8 to 11.0 percent. The 29.0 degrees scene goes from 19.3 to 2.4 percent.
  - The WV03 and GE01 scenes change very little. They have 2.1 to 3.5 percent false alarms before resampling and 2.2 to 3.8 percent after.
  - Part of this is a shifted operating point. Part of it is real.
  - These AUC values come from an earlier scoring script that is not in the kit. The rule may differ from F1 by about 0.001 in the 43.6 degree scene.
  - In the 43.6 degrees scene, AUC rises from 0.597 to 0.680 to 0.719. Recall at 10 percent false alarms rises from 0.20 to 0.24 to 0.31.
  - In the 29.0 degrees scene, AUC goes from 0.729 to 0.795. Recall at 10 percent false alarms goes from 0.32 to 0.51.
  - With your model, fine-tuning reaches AUC 0.82 in the 43.6 degrees scene. So resampling recovers about half of that gain for the released model, and it needs no label.
  - It recovers less for the retrained models (see below).
  - You trained D3 and D4 at the native scale. Their numbers after resampling are not meaningful.
- **The same resampling on the retrained models.** We used both seeds on the test half.
  - For seed 42, false alarms go from 20.3 to 8.0 to 5.6 percent. Recall goes from 0.49 to 0.27 to 0.21.
  - For seed 43, false alarms go from 21.3 to 7.0 to 4.3 percent. Recall goes from 0.55 to 0.37 to 0.29.
  - In the 43.6 degrees scene, the AUC gain is smaller than for the released model. On seed 42, AUC goes from 0.651 to 0.689 to 0.698. On seed 43, it goes from 0.650 to 0.734 to 0.745.
  - In the 29.0 degrees scene, AUC stays flat. It goes from 0.775 to 0.79 to 0.755.
  - So most of the change in false alarms is a shift of the operating point.
  - A real ranking gain exists in the 43.6 degrees scene. The AUC gain there is +0.05 to +0.10.
  - This is about a third to a half of the fine-tuning gain (+0.14 and +0.17). There is no real ranking gain in the other scenes.
- **Label-free BatchNorm adaptation.** This uses the retrained D1 with seed 42.
  - We recomputed all BatchNorm statistics on the pool images. False alarms go from 20.3 to 13.5 percent. But recall goes from 0.49 to 0.21.
  - The destroyed-weighted within-scene AUC goes from 0.709 to 0.609.
  - With the statistics from each scene's own images, false alarms are 18.1 percent, recall is 0.27 and AUC is 0.629.
  - On the second seed, the same adaptation changes false alarms from 21.3 to 17.0 percent. Recall goes from 0.55 to 0.43. AUC goes from 0.713 to 0.698.
  - With the statistics from each scene's own images, the second seed gives 21.4 percent false alarms. Recall is 0.42 and AUC is 0.689.
  - So this adaptation moves the operating point and lowers recall. It does not improve ranking. AUC falls by 0.10 on seed 42 and by 0.02 on seed 43.
  - "Local image statistics" alone do not explain what fine-tuning does.
- *Interpretation.* WV02 imagery has a native resolution of 0.6 to 0.9 m. The tiles show it upsampled to a grid of 0.31 to 0.36 m.
  - To a model trained on xBD (delivered at 0.45 to 0.50 m), this imagery looks unlike the training data.
  - This agrees with a resolution and sensor mismatch (F5).
  - The resampling is also a cheap preprocessing step that needs no labels. We suggest that you report it.
- *Cost:* low (a few lines).
- *Fix:* add a resampling control to the evaluation. State the native GSD (the native resolution) for each scene.

### F10. Our retrained copies do not reproduce the label-convention result (D4). Your released D4 re-scored at 15.8 percent. (Medium priority)
- **Setup.** We retrained D4 four times, with seeds 42 to 45. We counted xBD minor damage as intact, as your notebook does (`MINOR_TO = 'intact'`). The pooled xBD test score is 0.805 to 0.813. The D1 retrains give 0.803 to 0.827.
- **Zero-shot on the Türkiye test half.** Each pair below gives false alarms and then recall.
  - Your D1 gives 37.7 percent and 0.70. Your D4 gives 16.2 percent and 0.54. The README uses this pair as evidence that the label convention explains part of the gap.
  - Over five seeds, retrained D1 gives 20.3 to 32.9 percent (mean 26.0 percent) and 0.49 to 0.72.
  - Over four seeds, retrained D4 gives false alarms of 37.3, 28.7, 44.1 and 32.4 percent (mean 35.6 percent). Its recall is 0.75, 0.71, 0.66 and 0.70.
  - The D4 mean is 9.6 points above the D1 mean.
  - We used an exact permutation test on the mean difference, with 5 against 4 values. It gives p = 0.04 one-sided and 0.07 two-sided. It treats all nine runs as exchangeable.
  - The four shared seeds allow a paired comparison. D4 minus D1 is +17.0, +7.4, +20.1 and −0.5 points. A sign-flip test on these four differences gives p = 0.25 two-sided.
  - This is weak evidence that D4 is higher. It gives no evidence that D4 is lower.
  - Your released D4 re-scored at 15.8 percent, so your number is confirmed. Our four retrained copies gave 29 to 44 percent. Four runs cannot show that your number is wrong.
  - In the 43.6 degrees scene, retrained D4 gives 59 to 67 percent false alarms. Retrained D1 gives 29 to 67 percent.
- **Ranking is unchanged.** The destroyed-weighted within-scene AUC is 0.67 to 0.73 for D1 (mean 0.705). It is 0.62 to 0.72 for D4 (mean 0.685). The D4 mean is not higher.
- **Reading.**
  - With the same recipe, the zero-shot false alarm rate varies between about 20 and 44 percent across training runs and label conventions. The within-scene ranking stays the same.
  - So the single pair of D1 and D4 in the README cannot show an effect of the label convention.
  - Across nine retrained models the direction is the opposite (p is about 0.07, two-sided).
  - If the label convention has an effect, you need more seeds for each arm (D1 and D4) to show it. README L71 to 73 already compares D1 and D4 at the same false alarm rate. Repeat this with more seeds.
- *What the README already says:* the README presents the 16.2 percent as a result of the label convention (the D4 bullet, around L69 to 73). It reports no run-to-run variation for either arm.
- *Cost:* about 80 minutes of GPU time for each arm and seed.
- *Fix:* use three seeds for each arm. Use AUC or recall at a fixed false alarm rate. Otherwise present D4 as one run.

## 3. Other significant findings

- **Zero-shot verdicts are forced where the model sees no building or little image.**
  - 46.1 percent of test buildings have a mean P(building) below 0.5 inside the footprint. P(building) is the building probability from the model.
  - False alarms are 48.1 percent there and 28.8 percent elsewhere.
  - 209 of the 351 correct zero-shot destroyed calls are among these buildings.
  - The test half has 1,971 buildings that lie mostly outside the post-event image. 1,157 of them are in the 43.6 degree scene.
  - On these buildings, zero-shot calls 70.1 percent of intact buildings destroyed. It calls 31 of these 36 destroyed buildings destroyed. Most of the image is empty there.
  - Fine-tuned draws find 9, 11 and 2 of them.
  - For covered buildings only, recall drops from 0.69 to 0.55. README L26 to 30 reports this, but not as the headline.
  - 56 percent of the pixel-score gain from 0.234 to 0.376 is localisation. The footprints are given, so this part is not damage skill.
  - *Fix:* add an abstain outcome and use a covered-only headline.
- **The labels were not made on these images.**
  - BRIGHT provides pre-event optical images, post-event SAR (radar) images and labels.
  - The damage points come from Copernicus EMS, UNOSAT and FEMA by visual interpretation.
  - It is not verified which scenes and dates were used for Türkiye.
  - The label "destroyed" includes "no longer present". So a demolition after 13 February can have the label destroyed on a 7 to 13 February image.
  - The README says "BRIGHT labels light damage". We read the BRIGHT paper differently. We did not check the source again. Please check it.
  - In BRIGHT, damaged includes cracks and missing roof members. This is the same as xBD minor.
  - BRIGHT changed only the "possibly damaged" source labels to intact.
  - So D4 is an empirical ablation. It is not the BRIGHT convention.
  - D4 is one run for each arm. Below 25 degrees it changes almost nothing, from 2.7 percent to 2.2 percent.
  - Retrained pairs do not reproduce the drop in false alarms from D4 (F10).
- **Oracle footprints.**
  - Oracle footprints are footprints that come from the labels, not from the model.
  - The 4-connected components ignore class. So touching buildings merge.
  - There are 440 mixed-class components. Ties go to intact.
  - 19 percent of intact components are larger than 500 square metres.
  - With predicted footprints, D1 destroyed recall is 0.18 and not 0.70.
  - Instance labels now exist in `cvprw26_trainval_instance_labels.zip`.
- **Registration ablation.**
  - The smoothing control uses a (0.5, 0.5) shift.
  - Its smoothing index is 0.75. The index is 0.55 for no alignment and 0.50 for the scene median.
  - The two runs use different validity masks. 377 of 580 tiles changed intact counts.
  - The README says our alignment has "1.7 points fewer false alarms" than one shift per scene. This is an upper bound.
  - README L54 to 58 states the confound and the raw run.
  - Neighbour consensus adds nothing in the committed own-only control. The change is +0.12 points [-0.02, 0.27].
  - The in-app slide "Alignment lowers false alarms" plots the raw run.
  - In the raw run, the scene shift is better, at 34.2 percent against 35.9 percent.
- **xBD baseline.**
  - The pooled 0.821 is a pooled figure. No single event reaches it.
  - The maximum for one event is 0.703. The median damage F1 is 0.32.
  - The Mexico damage F1 of 0.0 is based on one destroyed building in 38 pairs.
  - Mexico is the only earthquake. It has 121 train pairs, 34 hold pairs and 38 test pairs.
  - The xBD train, hold and test sets share the same ten events. So model selection on the xBD hold split is in-distribution.
  - The value 0.234 is below every xBD event. The minimum is 0.248. So "at the low end" is not correct.
  - The tier3 of the mirror has 3,378 of 6,369 official pairs. The missing tiles seem to have no buildings.
  - So D1 uses 6,177 of 9,168 official training pairs. The model card gives the 6,177 pairs. It does not say that the official set has 9,168 pairs.
- **Operational claims.**
  - The 20 percent review rule means 7,790 buildings by hand. This is 15.6 times the 500-building capacity in the text before it.
  - Zero-shot reaches the same recall with the same review, at 0.800 against 0.798.
  - The claim "rank areas" is weak when we compute it.
  - We compare the predicted and the reference count of destroyed buildings for each tile.
  - The Spearman rank correlation is 0.39 to 0.43 for fine-tuned models. It is 0.24 for zero-shot.
  - On reliable tiles, the values are 0.20 to 0.27 for fine-tuned models and -0.04 for zero-shot.
  - Precision depends on the test mix. The destroyed share is 0.05 to 2.7 percent by scene.
  - Fine-tuned draws call 129 to 171 of 501 destroyed buildings intact.
  - The "damaged" verdicts have a precision of 3 to 5 percent.
  - The intended use has no angle limit, but 71 percent of destroyed buildings are above 35 degrees.
  - The in-app text "a usable first screen for field teams" does not fit well with the advice to rank areas and not label buildings.
- **Controls for "local labels help" (run for this review, see F8 and F9).**
  - We tried two controls. One resamples the tiles to an xBD-like pixel size. The other is label-free BatchNorm adaptation.
  - Resampling recovers a third to a half of the within-scene ranking gain in the 43.6 degree scene. It needs no label.
  - It recovers more for the released model than for the retrained models.
  - BatchNorm adaptation moves the operating point, but it lowers the ranking quality.
  - Fine-tuning stays better than both controls.

## 4. If you only fix five things

1. Add the per-scene table to the README and the model card. Add a scene macro-average (a mean over the scenes) and recall by angle too.
   - Label every interval as tile-level. Also add a range by block or by scene.
   - *Hours, no compute.*
2. Reword three claims. These are README L21 ("neighbourhood"), the Grad-CAM bullet and the D4 rationale.
   - For the Grad-CAM bullet, withdraw it or call it exploratory.
   - Keep the angle claim, but add the paired same-tile result and the sensor caveat.
   - *Hours.*
3. Report the four test-only scenes separately. Add the platform and the native GSD (the native resolution) to `scenes.csv`.
   - Use the unused pool tiles as a validation set for the configuration choice.
   - *A day, CPU only.*
4. Flag the shifts that reach the search limit. Widen the search for the two oblique scenes.
   - We measured the effect on the headline numbers. It is about 2 points of false alarms in one scene (see F4).
   - The registration claims still need this fix.
   - *Hours to a day, no retraining.*
5. Retrain D1 with at least 3 seeds. Report the zero-shot and fine-tuned numbers as ranges.
   - Run at least 10 draws. Use separate draw seeds and training seeds.
   - Add a leave-one-scene-out table and a resampling control (F8 to F10).
   - Give the D4 comparison at several seeds, or drop it.
   - *GPU, about an hour for each D1 retraining run.*

**Claims that are safe after these fixes:**

- Zero-shot transfer from xBD to this event is weak at the built-in decision rule.
  - False alarms are 16 to 44 percent. Recall is 0.5 to 0.75. The values depend on the training run.
  - These ranges are across nine retrained models and the released models.
  - Zero-shot within-scene ranking is acceptable in near-vertical scenes. It is poor in the 43.6 degree scene, where AUC is 0.58 to 0.67.
- Fine-tuning on 200 local tiles improves within-scene ranking in the oblique WV02 scenes.
  - In the leave-one-scene-out runs, it also reduces mean false alarms in all ten scenes that it never saw.
  - This is true on both bases that we checked. Recall stays about equal overall.
  - The reduction is under 1 point in the near-vertical scenes.
  - In the 43.6 degree scene, the reduction is only 11 to 19 percent on average.
  - In that scene, some single draws are worse than zero-shot. That scene also holds most of the destroyed buildings.
- False alarms rise strongly with image angle between about 30 degrees and 41 degrees within WV02. The tiles and the labels are the same.
  - False alarms are low in the WV03 and GE01 scenes at 6 to 28 degrees.
  - Resampling to an xBD-like pixel size removes much of the WV02 excess.
  - It does this largely because it lowers recall too. Recall falls to about half.
  - We cannot separate sensor effects at equal angle.
- Per-tile registration is clearly better than no registration. Its gain over one shift for each scene is small.

## Appendix A. Smaller findings by area

**Tests and reproducibility**
- **Number tests.** The number tests are substring matches. Such a test only looks for a short text inside a longer text. For example, we changed the README headline to "27.7% | 9.9 ± 2.5%". The tests still pass. If you edit `summary.csv` or the pinned SHA, the tests also pass.
- **Numbers without a test.** No test covers the angle table, the AUCs, D4, the rule baseline, the CIs (confidence intervals), 340/501, the capacity numbers or the review numbers. 7 tests cover about 14 numbers. It is above the norm to have any tests of this type.
- **Mutants.** A mutant is a copy of the code with one deliberate error. A mutant survives when the tests still pass. 12 of 22 demo mutants and 14 of 18 registration mutants survive. We ran these mutations: a wrong shift sign, a nearest-neighbour warp, a removed coverage check and a flipped tie rule.
- **API test.** One API test fails in a certain order. Run `pytest tests/test_demo_api.py::test_geojson tests/test_demo_api.py::test_prediction_and_building` to see it. The first test fills the prediction cache, so the second test finds a cached result. The full suite of 41 tests passes in the normal order.
- **Notebooks.** The training and evaluation notebooks ran on Google Colab with a GPU. The data and the checkpoints are on your Drive. All six notebooks have no stored outputs. This means the notebooks hold no log of the runs. Four notebooks (02, 04, 05, 06) ship with `QUICK = True`. Your `config.json` files show that the D1 and D4 runs used `QUICK = False`. Cheap fix: run each notebook from start to end once on Colab. Then commit or attach the executed copies together with a `pip freeze`.
- **Evaluator.** The notebooks and the demo each hold a copy of the evaluator. No experiment uses `src/quakedmg/metrics.py`.
- **Notebook 02.** This notebook ignores `MINOR_TO` in `RUN`. If a user follows the D4 hint, the notebook resumes D1 and scores it against D4 labels.
- **Scripts.** `make_figures.py`, `review_rules.py` and `d3_analysis.py` read git-ignored data. `explain_gradcam.py` and `export_onnx.py` need `.pt` checkpoints that are not public. So the README statement that the scripts reproduce the figures holds only for you. It is a common choice not to publish checkpoints. A README note would make this clear. There is no export command for D4.
- **ONNX parity.** ONNX is a file format for trained models. The ONNX parity check uses random noise only, and it has no assertion.
- **Number precision.** The saved results come from CUDA fp16, but the demo runs fp32. These are two different number precisions.
- **Fetch.** The Zenodo URL uses the concept id and gives a 404 error. Hugging Face is unpinned, and the fetch has no retry.
- **Training requirements.** `requirements-train.txt` says the notebooks printed the versions. The notebooks print only one version.
- **Docker dependencies.** Docker installs the direct dependencies with pins, but the transitive packages can change. Transitive packages are the packages that the direct dependencies bring in. There are no hashes. At review time, we saw starlette 1.11.2 and pydantic 2.14.4. The base image is a tag, not a digest.
- **Python version.** `pyproject.toml` declares Python 3.10 or later, but the pinned versions need 3.11.
- **Matplotlib version.** 13 of 16 figures carry Matplotlib 3.10.9. The pin says 3.11.2.

**Demo and infrastructure**

We judged this area from the code and from local runs. Docker was not available to us.

- **Reliable flag.** Buildings with no post image get `reliable: true`. There are 561 such test buildings. Of these, 558 are intact. The zero-shot model calls 249 of them destroyed.
- **Model file names.** The demo uses model file names without escaping in HTML, URLs and a header. In a local Chrome test, a model file name that contains HTML code ran a script. Non-ASCII names make the GeoJSON route return 500. This is a local-file risk only.
- **Tooltip.** Both `i18n.js` and `i18n_pages.js` define `capTip`. The second one replaces the first. When capacity frames are on, the map tooltip shows "undefined". Tour step 4 turns them on.
- **Backpressure.** The server has no backpressure (a limit on incoming load). 90 distinct uncached requests made `/api/health` unresponsive for longer than the 5 s healthcheck allows. 60 identical requests caused 40 model runs.
- **Request checks.** The server accepts POSTs from any origin. It has no Host check and no CSP (content security policy).
- **Cache.** The cache key ignores the model file. We reproduced the `.json.tmp` collision with a forced interleaving.
- **Docker cache and healthcheck.** The Docker findings come from static analysis and a local test with an unwritable cache. On Linux the daemon creates `demo/cache` as root-owned. Then uid 1000 cannot write to it. CI hides this with `chmod`. With an unwritable cache, `/api/reference` returns 500 but `/api/health` reports ok. The HEALTHCHECK ignores the `ok` field.
- **Accessibility.** In presentation mode, the page captures the arrow keys. So a user cannot operate the before/after slider with the keyboard there. There is no focus trap. Building pick and hover work with a pointer only. One control has no accessible name. The "no such tile" message never appears.
- **OpenAPI.** The OpenAPI description has no schemas.
- **Map overlays.** The demo draws the overlays into the lat/lon bounding box of the UTM tiles. The corners are 8 m off.
- **Constructor page.** `#/constructor` gives a blank page.
- **Vendored libraries.** Vendored libraries are the library copies inside the repository. `leaflet.js` matches upstream 1.9.4. One check found that Swagger UI 5.17.14 matches upstream. The vendored PNG images are pixel-identical to upstream. Swagger bundles DOMPurify 3.1.4, a library that cleans HTML. This version has 25 advisories. The app renders only its own spec.
- **Back-end basics.** The back-end basics are solid. The code closes path traversal, and tests cover this. The GeoJSON order and rings are exact. Input validation, a non-root container, read-only mounts and minimal CI permissions are all in place. The vote code is identical to the evaluation code.

**Documentation**
- **Statements that are not correct or are out of date.**
  - The README says that the angle groups hold 1 to 4 scenes each. The test half has 2, 3 and 2.
  - "37,714 buildings with image cover": the README's own definition gives 36,980.
  - The in-app text "±30 pixels" and the `configs/default.yaml` text "observed shifts ~0-20 px": shifts reach 32.5.
  - "120 km²": the BRIGHT pixel sizes give about 115. This is our estimate.
  - Tile counts: the counts differ (1,113 / 1,114 / 1,105).
  - Destroyed buildings above 28 degrees: 420 against 421. The code threshold is 28.3 degrees or less.
  - `find_maxar_post.py`: this script writes to `data/interim/`, not to `data/raw/`.
  - The Maxar and Zenodo links: these links redirect or point to a concept record. The record is now v2.4.
- **Claims without support.**
  - "every number in the report": the report is absent.
  - The README says that every building-level number can be recomputed on a CPU without the images or the models. The size bins need the GeoTIFF pixel size. A bounds approximation gives 47.7 and 8.9 percent against 47.3 and 8.8 percent.
  - The causal clause "learnt mostly from wind, flood and fire damage".
- **Reproduce table.** The table omits `inspect_bright.py`, `make_pipeline_figure.py`, `make_split.py`, `d4_analysis.py` and `calibration_analysis.py`. It also omits figures 11 and 12.
- **Label codes.** The README label table uses codes 1/2/3, but the CSVs use 0/1/2. There is no data dictionary.
- **Verdicts and real buildings.** The tile bounds and the row order let a reader map every verdict to a real building. This includes about 14,900 zero-shot "destroyed" calls that are mostly not correct. We think this is worth one sentence next to "no personal data".

**Figures**
- **Figure 7.** This figure plots the raw run.
- **Figure 8.** This figure formats the F1 ticks (0.025 steps) as 0.03 / 0.08 / 0.12 / 0.18. The error bars have no label.
- **Figure 9.** This figure has no spread. Two of its bars have the same label, 44 degrees.
- **Figure 12.** This figure hardcodes two numbers. Its title says 38,951 buildings, but the plot shows 38,330.
- **Figure 4.** The left panel has no x labels.
- **Figures 10 and 14.** These figures use colour pairs that look close in a colour-blindness simulation.
- **Gallery.** The contrast between the snow scene (fixed) and the oblique scene (not fixed) also compares a seen scene with an unseen scene. The snow row comes from the scene that also has pool tiles. Not fixed is the minority outcome. It is 40 percent of buildings in draw 0 and 20 percent in draws 1 to 2. The caption gives no selection rule.
- **Benchmark.** The benchmark times only `sess.run`. The "19 minutes" and "about an hour" values are model time only. D4 has the same architecture as D1. It is 17 percent slower than D1 in the same session.
- **Registration pipeline.** Zero-padding after the shift removes 3.0 percent of the test-tile area. In the 43.6 degree scene, it removes 5.5 percent. Nearly all tiles get a second bilinear pass.

## Appendix B. Items that need more checking

This appendix lists items that we could not fully check. Treat them as estimates or suspicions.

- Items that need imagery, rasters or checkpoints:
  - The ±60 search re-run. Two separate checks reproduced it. We then re-ran it on all 214 affected tiles with your own functions. See F4.
  - The synthetic lattice test.
  - The 26 to 29 percent disagreement of "own" tiles.
  - The 87 of 150 clipped Grad-CAM windows and the R values. We recomputed them twice from your committed files. We did not run Grad-CAM again.
  - The smoothing indices.
  - The dose model. It gives about +0.4 for the method and about 8.1 for no-alignment, against 9.2. These are model estimates.
  - The 440 mixed-class components.
  - The BatchNorm and parallax hypotheses.
- **Parallax hypothesis:** Parallax is the apparent shift of a tall object in an oblique view. In the two highest-angle scenes, the measured shift points roughly along the satellite look direction.
  - One scene gives 128 degrees against 119 degrees expected, but dx there is clamped.
  - The other scene gives 263 degrees against 281 degrees expected.
  - Five of ten scenes are within 20 degrees.
  - In the two highest-angle scenes, the shift magnitudes equal 9 to 13 m of height.
  - We think the estimator can lock onto roofs. Our confidence is medium.
- Items that need a run of the app or of the tests:
  - The XSS, backpressure, cache-race and mutation counts. XSS is script injection in a web page.
  - The Docker behaviour.
- External facts that the final check did not fetch again:
  - The 135,033 buildings in BRIGHT and the label source.
  - The xBD statistics for GSD and for off-nadir angle. GSD is the ground size of one pixel. The off-nadir angle is the view angle away from vertical.
  - The DOMPurify advisory count. DOMPurify is a library that cleans HTML.
  - The BRIGHT benchmark for Türkiye, with mIoU of 48.6 to 52.7 percent. The mIoU is a score for pixel overlap.

## Appendix C. External facts and literature

- xBD mirror: 2,799 / 3,378 / 933 / 933 pairs (train / tier3 / hold / test).
  - The official numbers are 2,799, 6,369, 933 and 933.
  - Train, hold and test have the same ten events. They share no tile names.
  - The xBD pixel size is 0.45 to 0.50 m. The native resolution is 0.31 to 0.78 m, with a median of 0.64.
  - The post-event off-nadir angle is 7 to 44 degrees. 18 percent of tiles are above 35 degrees. The Harvey event has 43 to 44 degrees.
  - So oblique views are not outside the xBD range.
- The Maxar catalogue (sha256 `2cfb30b8…`) gives the platform and GSD for each scene. They are in the table in F5. WV02 covers 988 of 1,113 tiles.
- Missing references. We checked that each arXiv id and DOI resolves. We also checked that each one matches the title, the authors and the year.
  - Gupta et al. 2019, full version (1911.09296).
  - Benson and Ecker 2020 (2011.10328).
  - Gerard et al. 2024 (2401.17271).
  - RescueNet, Gupta and Shah (2004.07312).
  - Weber and Kané (2004.05525).
  - Xu et al. 2019 (1910.06444).
  - Weir et al. 2019, off-nadir building segmentation (1903.12239).
  - ChangeOS (doi 10.1016/j.rse.2021.112636).
  - Bouchard et al. 2022, few-label fine-tuning (doi 10.3390/rs14112532).
- The literature check also named two more items. The first is 2026 work on xBD transfer to Türkiye-Syria and İslahiye. The second is earlier evidence that snow causes false alarms in the same town.
  - We could not verify these identifiers, so we omit them here.
- Your project adds these things to this literature:
  - Self-registered optical post-event imagery for all BRIGHT Türkiye tiles.
  - Building-level false alarms for each acquisition.
  - A registration ablation and a k-shot curve on a geographic split.

## Appendix D. Method and coverage

We split the repository into six parts. For each part, we kept a list of the files that we checked. These are the six parts:

- Data acquisition and registration. This part covers 12 scripts, `registration.py`, three test files and the control-point data.
- Training and evaluation. This part covers every code cell of notebooks 01 to 06, `src/`, and the split and analysis scripts.
- Figures and analysis scripts. We viewed all 16 PNGs against the tables. This part also covers the error gallery, the operational analysis, the ONNX export and the benchmark. ONNX is a file format for trained models.
- A claim-by-claim audit of all prose and the in-app pages. This part covers about 210 claims, English and Turkish text, QR codes, links and citations.
- Demo and infrastructure. This part covers all JavaScript, CSS, the Dockerfile and the workflows. We ran the tests three times. We also ran mutation tests (tests with deliberate code errors) and a browser XSS check (a check for script injection).
- External facts and literature.

We also used two earlier passes and a set of audit scripts and logs from a separate source. We ran these scripts again from start to end and reproduced all five logs. Before this run, we read the scripts and found them safe.

A final check then recomputed the numbers in an earlier draft of this document and corrected the draft. A further pass checked which limits the README already reports. It adjusted the severity levels. It also marked the items that the README already states. We kept the scratch scripts for every recomputation.

**Independent rebuild.** A separate run used a rented machine with 2 x RTX 4090 GPUs. It rebuilt the tile package from the public BRIGHT and Maxar sources. For this, it applied the published shifts in `results/split/tiles.csv` to freshly fetched, unshifted crops.

- It then ran the three released ONNX models on the package. It used the CPU.
- It compared the results with the committed per-building tables.
- The buildings are the same, in class and in area, for all 67,856.
- Verdict agreement is 99.25 percent for D1, 99.42 percent for D3 and 99.46 percent for D4.
- False alarms on the test half are 37.30 percent for D1, 10.03 percent for D3 and 15.78 percent for D4.
- The published values are 37.72 percent, 10.21 percent and 16.15 percent.

The disagreements lean towards fewer destroyed calls. This is about 0.2 to 0.4 points of false alarms. A likely cause is fp16 on the GPU against fp32 in the evaluation, or library versions. We did not establish the cause.

The scripts and the result tables are in `reproduction/` and `reproduction/results/results_run1/`.

**Paired-scene run.** 774 tiles have two or more Maxar scenes. For these tiles, we scored the released models on the chosen scene and on each alternative scene. The tile, the labels and the registration procedure stay the same. We ran this on the same machine.

- The run gave 169,119 building rows from 766 of the 774 eligible tiles.
- It gave 45 scene-pair summaries.
- The files are in `reproduction/results/results_run2/`. The script is `phase3_paired_scenes.py`.

The first attempt ran inference on the CPU. It was too slow. We moved inference to the GPUs. We used ONNX Runtime built for CUDA 12 with the conda CUDA libraries. This made the run about 20 times faster. A network read hung in the last tiles. We fixed it with an HTTP timeout and a resume.

**Retraining study.** We downloaded xBD on the machine. It is 24 GB from the public mirror. We retrained D1 five times and D4 four times. Each run took about 55 to 80 minutes. We ran two to four runs in parallel.

These steps followed:

- The zero-shot scoring.
- The BatchNorm adaptation.
- 12 random fine-tuning draws on each of two bases.
- 12 stratified fine-tuning draws on each of two bases.
- 12 frozen-encoder draws and 30 label-efficiency draws. These use the seed 42 base.
- 60 leave-one-scene-out runs. This is 30 for each base.

Each fine-tune plus evaluation took about 90 seconds. A resolution control used the released ONNX models. Later, it used the retrained models.

The scripts are in `reproduction/train/`. The results are in `reproduction/results/results_run3/`.

We also note these points about the infrastructure:

- The file CDN of PyPI (its download servers) was very slow from the machine. So we installed the training environment from the Tsinghua PyPI mirror.
- We did not copy two D4 checkpoints off the machine. We did copy the evidence files.

## Appendix E. Retraining study: summary tables

This table shows the D1 models.

| D1 model | xBD test (pooled, 3-class pixel score) | Türkiye test: false alarms | recall | within-scene AUC (destroyed-weighted) |
|---|---|---|---|---|
| author's (released) | 0.821 | 37.7% | 0.703 | 0.668 |
| retrained, seed 42 | 0.813 | 20.3% | 0.493 | 0.709 |
| retrained, seed 43 | 0.815 | 21.3% | 0.551 | 0.713 |
| retrained, seed 44 | 0.811 | 24.0% | 0.649 | 0.730 |
| retrained, seed 45 | 0.827 | 32.9% | 0.701 | 0.666 |
| retrained, seed 46 | 0.803 | 31.7% | 0.725 | 0.706 |
| seed 42 + BatchNorm adaptation (pool images) | n/a | 13.5% | 0.208 | 0.609 |
| seed 42 + fine-tuning, 12 random draws (200 tiles) | n/a | 8.5% ± 3.0 | 0.53 ± 0.06 | about 0.82 (3 draws) |
| seed 42 + fine-tuning, 12 stratified draws | n/a | 10.8% ± 3.3 | 0.58 ± 0.07 | n/a |

This table shows the leave-one-scene-out runs. We used the retrained seed 42 model. We made 3 draws of 200 tiles for each scene. We kept a 600 m buffer. We scored all tiles of the held-out scene.

| held-out scene | sensor, angle | zero-shot false alarms / recall | fine-tuned false alarms (range) / recall |
|---|---|---|---|
| 1050050044DE7E00 | GE01 23.1 degrees | 2.9% / 0.29 | 2.0% (1.6 to 2.3) / 0.38 |
| 10300100E26DC400 | WV02 29.0 degrees | 7.1% / 0.29 | 0.7% (0.5 to 0.9) / 0.17 |
| 10300100E19A4400 | WV02 30.8 degrees | 15.0% / 0.84 | 3.6% (2.0 to 5.6) / 0.69 |
| 10300100E291D100 | WV02 31.8 degrees | 13.9% / 0.88 | 5.6% (3.5 to 6.9) / 0.96 |
| 10300100E2226200 | WV02 34.0 degrees | 13.1% / 1.00 | 2.3% (1.6 to 3.2) / 1.00 |
| 10300100E18CB600 | WV02 34.1 degrees | 8.5% / 0.54 | 5.2% (2.6 to 7.6) / 0.60 |
| 10300500D9F8CC00 | WV02 43.7 degrees | 29.1% / 0.51 | 25.8% (15.1 to 42.3) / 0.59 |
| 10300100E29F9100 | WV02 44.2 degrees | 83.4% / 0.94 | 2.8% (2.5 to 3.2) / 0.48 |
| 1040010082698700 | WV03 6.1 degrees | 1.6% / 0.50 | 1.1% (0.8 to 1.5) / 0.47 |
| 1040010083278E00 | WV03 28.5 degrees | 1.6% / 0.70 | 1.2% (1.0 to 1.4) / 0.60 |
| all ten scenes pooled | | 23.4% / 0.59 | 6.7% / 0.57 |

This table shows the D4 models. D4 counts minor damage as intact. All runs are zero-shot on the Türkiye test half.

| D4 model | xBD test (pooled) | false alarms | recall | within-scene AUC (destroyed-weighted) |
|---|---|---|---|---|
| author's (released) | 0.815 | 16.2% | 0.537 | n/a |
| retrained, seed 42 | 0.808 | 37.3% | 0.745 | 0.715 |
| retrained, seed 43 | 0.805 | 28.7% | 0.711 | 0.703 |
| retrained, seed 44 | 0.812 | 44.1% | 0.661 | 0.619 |
| retrained, seed 45 | 0.813 | 32.4% | 0.701 | 0.702 |

The resolution control used the released models on the test half. It shows D1 zero-shot false alarms and recall at three scales.

- At scale 1.0, false alarms are 37.3 percent and recall is 0.70.
- At scale 0.625, false alarms are 14.2 percent and recall is 0.46.
- At scale 0.5, false alarms are 8.8 percent and recall is 0.36.
