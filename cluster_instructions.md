# Cluster instructions: order of operations on Ptolemy

This is the single place to check what to run next, what has already run, and what to paste
back for review. It is updated with every change to the steps. Last updated: **2026-12-04** (stage 2 on
arm A, step **L**: v3 baselines training, physics / PISCES cubes built, P+N benchmark queued).

- **Results** (every training and evaluation result, exact values, headline conclusions): [RESULTS.md](RESULTS.md).
  Result sections of the decision log moved there verbatim on 2026-12-04; this file keeps steps, commands,
  decisions and the job history.

- Briefs: [docs/phase1_instructions.md](docs/phase1_instructions.md),
  [docs/phase2_instructions.md](docs/phase2_instructions.md)
- Details of each command: [README.md](README.md); project state: [PROJECT_NOTES.md](PROJECT_NOTES.md)

Status key: ✅ done · ▶️ next · ⏳ waiting on an earlier step · 🛠 not built yet (scripts still to write)

---

## ▶️ What to run now (2026-11-23)

Prep v2 (job 116124) has finished. The remaining steps before training, in order. A and B are
independent and can run at the same time; C needs B; D needs A, B and C.

**A. Evaluation targets + PISCES nutrients (2.6, 2.7).** ✅ (job 116167: PISCES 3,295 of 3,301 days,
3,218 reanalysis + 77 forecast, median tile coverage 1.00; evaluation sets matched).

**A2. Refreshed eDNA targets: sequencing platform and depth (2026-11-20).** ✅ joined (job 116353; sample counts unchanged; confirm the `seq_` column count once). Any time before F; it
runs on `service`, so it can run during training. The two eDNA files now also carry `seq_*` columns
(platform, runs, Element share, replicates, input and table reads); every other column is
identical to the copy from 116167 (checked to 3e-13). From the laptop, in `multimodal_seusmbol/`:
```bash
scp eval_targets/edna_16S.csv.gz eval_targets/edna_18S.csv.gz eval_targets/fit_info.json hmp278@ptolemy-login-2.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data/processed/regional/eval/
```
Then on Ptolemy (only the join; nothing is downloaded):
```bash
git pull
sbatch --account=191001-366746 --export=ALL,STEPS=evalsets cluster/targets.sbatch
zcat data/processed/regional/eval/matched/edna_16S.csv.gz | head -1 | tr ',' '\n' | grep -c '^seq_'   # expect 6
```
Paste back: `tail -20 logs/oefm_targets_<id>.out` and the number from the last line.

**B. GPU environment (2.8b),** at the same time as A (if you already ran it before the xarray pin, run it again after `git pull`; pip downgrades xarray in place):
```bash
sbatch --account=191001-366746 cluster/setup_gpu_env.sbatch
```
Paste back: `tail -10 logs/oefm_gpuenv_<id>.out`.

**C. GPU check,** when B has finished (a few minutes on 4 A100s):
```bash
sbatch --account=191001-366746 cluster/gpu_check.sbatch
```
Paste back: `tail -30 logs/oefm_gpucheck_<id>.out`.

**D. Benchmarks (2.8c).** First run (job 116176) failed on every configuration with `anchors 0`:
the GPU environment has pandas 3, which parses dates at microsecond resolution, so the loader's
times came out 1,000× too small (all in January 1970) and no observation fell in the training years.
Not a memory problem. Fixed in `oefm/loader.py` (tests now pass under pandas 3.1). An empty
training set now stops with a clear error, and the benchmark stops if its first configuration fails.

D1. ✅ (rebuilt in 116188). Check whether prep's training statistics were affected (if the CPU environment also had pandas 3
when prep ran, `normstats` silently skipped):
```bash
git pull
source cluster/env.sh && python -c "import pandas; print(pandas.__version__)"
grep -h "normstats\|pace ridge" logs/oefm_prep_116124.out
```
If the grep shows "no training observations ... skipped" (or nothing), or pandas is 3.x, rebuild the
sequence summary and statistics (minutes to an hour):
```bash
sbatch --account=191001-366746 --export=ALL,STEPS="sequences normstats" cluster/prep.sbatch
```
D2. Benchmark ✅ (116191, 116200, 116201; table in the job history). Settings now in
`config/train_stage1.yaml`: length 16, per-GPU batch 32 (no accumulation), 30,000 steps × 128 sequences
(~4 passes over the 932,992 training anchors) for every arm: ~25 h (A), ~27 h (B, C).

**E. Train the three arms (2.9).** Each fits in one 48 h job; `CHAIN=1` queues one follow-on as a
safety net, which cancels itself when the arm has finished. The QOS allows 4 A100s per user, so the
arms run one after another (~3.5 days in all):
```bash
git pull
sbatch --account=191001-366746 --export=ALL,ARM=A,CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=B,CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=C,CHAIN=1 cluster/train.sbatch
```
Check now and then: `tail -3 data/runs/stage1_<ARM>/log.jsonl` (per-sensor losses, SIGReg,
effective rank of E1). Warning signs: `effective_rank_e1` falling steadily toward single digits
(collapse), a loss rising for one sensor while the others fall, or NaN.

**F. Evaluation (2.10)** ✅ job 116376 (1 h 30 min; results in the decision log, "Stage 1 results"). **F2 below is still to run.** Original instructions, when all three arms have finished (`weights_final.pt` in each
`data/runs/stage1_<ARM>/`; it needs a GPU, and training holds all four until arm C is done):
```bash
git pull
sbatch --account=191001-366746 cluster/evaluate.sbatch
```
Runs on 1 A100 (a few hours): embeddings at every evaluation sample for each arm (causal and
retrospective windows, PACE visible and dropped), ridge probes on the held-out labels, and the PACE
spectral-retention decoder on April–October 2026 and the geographic test blocks. eDNA probes are
reported with and without the sequencing covariates (column `covariates`: `seq` / `none`; decision
log, 2026-11-20); needs A2 first. Results in
`data/runs/eval_stage1/`. Paste back `tail -120 logs/oefm_eval_<id>.out` (embedding ranks, the probe
table, the PACE table) and copy back `data/runs/eval_stage1/*.csv` for the full tables.
Optional, to try it on intermediate weights once a GPU is free:
`--export=ALL,TAG=check,WEIGHTS=checkpoint,EXTRA="--limit 300 --pace-anchors 100 50"`.

**F2. Probes again (2026-11-23), after two fixes:** ✅ job of 2026-11-23 10:05 (SFER results and PACE on/off in the decision log; CSVs in `eval_results/stage1/`). (1) SFER ran with 0 targets: Chl is missing for
13% of the samples and any target with a missing training value was dropped; each target now uses
its own measured samples. (2) The summary now uses the median over the targets of a family and
leaves out targets whose test spread is < 0.25 × the training spread (18S NMF k15/k20 component 10
and *Chloropicon*: almost absent in 2024, R² of −15 to −31 dominated the means). Only the probes
rerun (the embeddings are reused; a few minutes):
```bash
git pull
sbatch --account=191001-366746 --export=ALL,EXTRA="--steps probes" cluster/evaluate.sbatch
```
Paste back `tail -80 logs/oefm_eval_<id>.out` and copy `data/runs/eval_stage1/probes*.csv` to the
laptop (into `multimodal_seusmbol/eval_results/stage1/`, outside the repo).

**G0. Refreshed targets + NASA MOANA matchups (2026-11-23, second review)** ✅ (MOANA matchups used in G). On `service`, minutes
plus a ~1 GB download; run it before G. New target columns, every existing column identical (checked):
`phyto_*` in both eDNA files (CLR of phytoplankton groups: 18S diatoms, Dinophyceae, haptophytes,
prasinophytes, other Chlorophyta; 16S Prochlorococcus, Synechococcus, plastids) and `hab_*` habitat
covariates in both fish files (CRCP survey depth and habitat type; MaxN depth and distance to shore).
`moana` downloads PACE_OCI_L4M_MOANA daily 4 km files (~6 MB each) only for the days within ±3 d of a
PACE-era eDNA or SFER sample and writes `eval/moana_matchups.csv.gz`. From the laptop, in
`multimodal_seusmbol/`:
```bash
scp eval_targets/* hmp278@ptolemy-login-2.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data/processed/regional/eval/
```
Then on Ptolemy (`credentials.sh` must be sourced for Earthdata, as for the downloads):
```bash
git pull
sbatch --account=191001-366746 --export=ALL,STEPS="evalsets moana" cluster/targets.sbatch
zcat data/processed/regional/eval/matched/edna_18S.csv.gz | head -1 | tr ',' '\n' | grep -c '^phyto_'   # expect 5
zcat data/processed/regional/eval/matched/fish_crcp.csv.gz | head -1 | tr ',' '\n' | grep -c '^hab_'    # expect 9
```
Paste back `tail -20 logs/oefm_targets_<id>.out` (the `moana:` lines give the files found and the
samples with a matchup) and the two numbers.

**G. Robustness and focused checks on A, B, C (2026-11-23)** ✅ job 116439 (results: decision log "G results"). Two evaluation fixes since (phyto point deltas, CRCP groups) take effect in I. They reuse the stage 1
embeddings (windows causal and retro), so no re-embedding is needed. Decision log: "Stage 1.5 and
robustness checks". About 2–4 h on 1 A100, mostly CPU fits. Steps:
- test-year rotation (`robust_rotate*.csv`);
- paired bootstrap intervals on the official split (`robust_bootstrap.csv`);
- PACE visible vs dropped, with probes trained on PACE-era samples (`robust_pace_era.csv`);
- input retention (`robust_retention.csv`);
- the design-document amplitude test on the trained weights, token and E1 levels (`amplitude_check.csv`);
- **focused phyto:** PACE-era eDNA only, phytoplankton groups, leave-one-cruise-out, E1 PACE visible
  vs dropped and vs the MOANA baseline (`focused_phyto*.csv`; the ±1/±3 d windows come in I);
- **focused fish:** Poisson ridge on counts with habitat covariates, added value over habitat alone,
  D², level-free D² and Spearman (`focused_fish*.csv`; the 90-day seasonal window comes in I).
```bash
git pull
sbatch --account=191001-366746 --export=ALL,EXTRA="--steps robust amplitude focused" cluster/evaluate.sbatch
```
Paste back `tail -250 logs/oefm_eval_<id>.out`. Copy `data/runs/eval_stage1/robust_*.csv`,
`focused_*.csv` and `amplitude_check.csv` to `multimodal_seusmbol/eval_results/stage1/`.

**H. Stage 1.5: train arm D at two reconstruction weights** ✅ (jobs 116468 `stage1_D`, 116469 `stage1_D3`; job history) G's amplitude test is read: B and C
fail it (E1 moves 0.1–0.3 % under a 2× brightness change; threshold 5 %), so arm D now also has an
amplitude-retention term, κ = 0.1 (`loss.kappa`; a linear head on the context tokens predicts each
cell's two amplitude features). Both D runs use it, so the ν comparison stays clean. Effective rank
is fine for every arm (E1 A 116, B 103, C 127). Arm D is fork 2, hybrid JEPA + light
reconstruction: arm C's loss plus arm A's band decoder at weight ν (`loss.nu`): ν = 0.1 (`stage1_D`)
and ν = 0.3 (`stage1_D3`). Config, data and 30,000 steps are the same as the other arms. Each run
takes about 28–32 h; peak memory should be about 30 GB of 80. Each needs all 4 GPUs, so they run one
after the other (the second queues behind the first).
```bash
git pull
sbatch --account=191001-366746 --export=ALL,ARM=D,CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=D,NAME=stage1_D3,OVERRIDES="loss.nu=0.3",CHAIN=1 cluster/train.sbatch
```
After about 10 minutes of each, paste back the first lines of `logs/oefm_train_<id>.out` (it prints
the run name and overrides) and `tail -3 data/runs/<run>/log.jsonl`. The log should show `recon`,
the `recon_*` keys and `amp` next to `pred`, `sigreg` and `pace_residual`; for D3, check
`data/runs/stage1_D3/train_config.json` has `"nu": 0.3`.

**I. Evaluate all five runs (after H)** ✅ job 116711 (results: decision log "Stage 1.5 results"). Use a new tag. `embed` writes every run into the same
`embeddings_*.npz`, so evaluating only D under the tag `stage1` would overwrite A, B and C. Windows:
causal and retro as before, plus ±1 d and ±3 d matchups (eDNA and SFER) and the 90-day seasonal
window (fish). Each embedding file now records the span actually covered (`span_days`; at most 16
observations nearest the sample are used, so the nominal ±15 d may cover only a few days; the log
prints the median).
```bash
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_B stage1_C stage1_D stage1_D3",TAG=stage1_5,EXTRA="--windows causal retro retro1 retro3 seasonal --steps embed probes pace robust amplitude focused" cluster/evaluate.sbatch
```
The run takes about 6–10 h. Paste back `tail -400 logs/oefm_eval_<id>.out` and copy
`data/runs/eval_stage1_5/*.csv` to `multimodal_seusmbol/eval_results/stage1_5/`.

Also paste back from the finished prep, if not done yet: `tail -80 logs/oefm_prep_116124.out`,
`cat data/processed/regional/tiles/v2/index/summary_by_product.csv data/processed/regional/tiles/v2/index/eval_coverage_summary.csv`,
and copy back `data/processed/regional/tiles/v2/examples/`.

**I2. Granite benchmark on the eDNA probes (2026-11-28)** ✅ probes (116743 / 116744): Granite is below stage1_A/e1 in 111 of 112 eDNA family x window cells; see the decision log, "Granite benchmark". Test-year rotation not printed yet (check the log tail). Your question: is Granite
(`ibm-granite/granite-geospatial-ocean`, from `multimodal_granite`) better than our runs on the same
eDNA targets? If so, that argues against continuing this training. Granite's embedding per eDNA event:
the last hidden state mean-pooled over one whole 42 x 42 OLCI tile (~12.6 km), the overpass nearest in
time (median 0.43 d, max 5 d) and up to 25 km away (median 6.9 km). All 913 of our eDNA evaluation
samples have one (`edna_event_id` = our `sample_id`). Two runs, same targets, splits and ridge probe:
- `granite/tile`: Granite as used in that work (913 samples).
- `granite/strict`: only samples inside their tile (<= 6.3 km) and <= 3 d from the overpass (393
  samples: 311 train, 82 test); every feature set is scored on that subset. Compare with our retro3.
Built on the laptop by `scripts/granite_features.py` (-> `eval_results/granite/*.npz`). Copy both
files to `data/eval_external/` on Ptolemy, then (CPU only, minutes; reads stage1_5's embeddings):
```bash
git pull
mkdir -p data/eval_external   # put granite_tile.npz and granite_strict.npz here
for v in tile strict; do
  sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --job-name=oefm_granite_${v} \
    --export=ALL,RUNS="stage1_A stage1_D3",TAG=granite_${v},EXTRA="--embeddings-from stage1_5 --extra-features data/eval_external/granite_${v}.npz --windows causal retro retro1 retro3 --steps probes robust --robust rotate bootstrap" cluster/evaluate.sbatch
done
```
If `--gres=none` is refused, use `--gres=gpu:a100_1g.10gb:1`. Paste back
`grep -A80 "Median test R" logs/oefm_granite_<v>_<id>.out | head -90` and
`grep -A60 "Test-year rotation" logs/oefm_granite_<v>_<id>.out | head -70` for each.

**I3. A vs D3 on eDNA: the 2.11 rule (2026-11-28)** ✅ run: A ahead on eDNA by ~0.02 R^2, interval excludes 0, A wins 66 % of causal cells (between the rule's cases; decision log "A vs D3 on eDNA"). Decision: yours. Your rule: over all eDNA family x test-year
cells, if D3 >= A in roughly half or more -> tied on eDNA -> D3 (it wins silicate, coarse communities,
the amplitude test and stage-2 fit); if A wins clearly (>= 70 % of cells, paired interval on the mean
A - D3 excluding 0) -> A is the better eDNA model. From the 116711 log (years better than A): D3 beats A in
92 of 280 cells (33 %): 16S 23-29 % per window, 18S 31-46 %; mean D3 - A -0.001 to -0.037. That is between
the two cases, so the interval decides. Login node, seconds (pandas only):
```bash
source /scratch/ptolemy/users/$USER/envs/oefm/bin/activate
python scripts/a_vs_d3.py data/runs/eval_stage1_5/robust_rotate.csv
```
Paste the whole output. Two intervals: `cells` (cells resampled as independent, as planned) and `years`
(whole test years resampled: families of one year share cruises, so this is the honest one; 5 years,
coarse). Causal is the headline window; the four windows reuse the same years.

**I4. Tuning before the global run: nu 0.5 and the amplitude test (2026-11-28)** ▶️ D5 trained (116749, job history); next the stage1_6 evaluation below.
- nu 0.5 (`stage1_D5`): D3 (nu 0.3) beat D (nu 0.1) on almost everything, so the trend may not have
  peaked. Same config and 30,000 steps (~28 h on 4 A100):
  ```bash
  sbatch --account=191001-366746 --export=ALL,ARM=D,NAME=stage1_D5,OVERRIDES="loss.nu=0.5",CHAIN=1 cluster/train.sbatch
  ```
  Then evaluate A, D3 and D5 together (tag stage1_6; D5 needs embed):
  ```bash
  sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D3 stage1_D5",TAG=stage1_6,EXTRA="--windows causal retro retro1 retro3 seasonal --steps embed probes pace robust amplitude focused" cluster/evaluate.sbatch
  python scripts/a_vs_d3.py data/runs/eval_stage1_6/robust_rotate.csv --b stage1_D5/e1
  ```
- Amplitude: the spec's amplitude features are in the tokenizer (`SpectralTokenizer._amp`: mean
  transformed value and asinh of mean raw reflectance, through a 2 -> 64 -> D MLP, no LayerNorm on the
  token) and arm D adds the retention head (`amp_head`, kappa 0.1). On real samples D3 keeps log
  brightness at R^2 0.981-0.985 (A 0.979-0.984; B/C 0.21-0.52). The synthetic E1 test that D3 "fails"
  (0.944) fits a nearly unregularised ridge (alpha 1e-2, 513 coefficients) on 201 scenes: its blue/green
  R^2 is -1.55 (A) and -0.72 (D3), so it measures overfitting too. Added `log_*_r2_cv` (1,500 scenes,
  ridge alpha by 5-fold CV); the v1 metrics are kept on the first 300 scenes (same values as before).
  Rerun on A and D3 (minutes; needs the models, so ask for a MIG slice):
  ```bash
  sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 --export=ALL,RUNS="stage1_A stage1_B stage1_C stage1_D stage1_D3",TAG=amp_cv,EXTRA="--steps amplitude" cluster/evaluate.sbatch
  grep -A16 "Amplitude check" logs/oefm_eval_<id>.out
  ```
  If D3 passes `log_amplitude_r2_cv`, no loss change is needed.
  Result (job 116748, A B C D D3): e1 `log_amplitude_r2_cv` 0.987 / 0.988 / 0.988 / 0.986 / 0.986, all pass;
  v1 values reproduced exactly (0.926 / 0.985 / 0.984 / 0.897 / 0.944). e1 `log_blue_green_r2_cv` 0.658 /
  0.951 / 0.957 / 0.688 / 0.681 (v1 -1.549 / 0.916 / 0.921 / -1.223 / -0.719). B and C still fail
  rel_distance (e1 x0.5 0.002 / 0.001, x2 0.003 / 0.001; token x0.5 0.034): the real amplitude failure.
  D3 passes every amplitude criterion; no loss change for D5 (kappa stays 0.1). If not, add a brightness term
  (raise kappa) in the D5 run instead of a separate one.

**I5. Sample-size control for A vs D3 on the strict subset (2026-11-29)** ✅ size, not closeness (below). On the strict subset A's
lead over D3 roughly doubles (causal +0.037 vs +0.022 on all 913). Two explanations: close matchups favour
A, or fewer training samples favour A (~311 instead of ~730). `scripts/subsample_control.py` draws 20
random subsets of the 913 events with the strict set's count in every year (2018: 4, 2020: 37, 2021: 70,
2022: 83, 2023: 117, 2024: 82 = 393). Every test-year fold then has the strict run's train and test sizes,
with no closeness filter (43 % of each subset is strict, as chance gives). Each subset is a one-column
noise "extra feature" that is NaN outside the subset, the same mechanism that restricted the Granite-strict
run. Task 20 uses the strict mask itself and must reproduce eval_granite_strict exactly (checked by
`summarise`). Reading: if the lead stays near +0.022, it's the close-matchup effect; if it grows to ~+0.037,
it's the sample-size effect (A is easier for a linear probe with few labels). CPU only, an array of 21
tasks, minutes each:
```bash
git pull
source /scratch/ptolemy/users/$USER/envs/oefm/bin/activate
python scripts/subsample_control.py make data/eval_external/granite_strict.npz data/eval_external/subsample --n 20
sbatch --account=191001-366746 cluster/subsample_control.sbatch
# when all 21 are done:
python scripts/subsample_control.py summarise data/runs --n 20 \
  --strict data/runs/eval_granite_strict/robust_rotate.csv --full data/runs/eval_stage1_5/robust_rotate.csv
```
If `--gres=none` is refused, edit the sbatch to `--gres=gpu:a100_1g.10gb:1`. Paste back the whole
`summarise` output.
✅ Result (2026-11-30): training-set size, not closeness. Random 393-event subsets give causal +0.0375
[+0.0266, +0.0484] (strict +0.0374, full +0.0221); 101 % of the gap explained by size (decision log,
"A vs D3 on eDNA"). For D5 after stage1_6 (✅ done 2026-11-30, decision log "D5 (ν 0.5) vs A"; no --strict needed: the strict re-run is the strict result):
```bash
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D5",EMB=stage1_6,PREFIX=subsample_d5 cluster/subsample_control.sbatch
python scripts/subsample_control.py summarise data/runs --n 20 --prefix subsample_d5 --b stage1_D5/e1 \
  --full data/runs/eval_stage1_6/robust_rotate.csv
```

**I6. Before choosing: seed noise, ν 0.7, and two pressure tests (2026-11-30)** ▶️. Your plan:
(1) a second D5 seed, since A - D5 on the full set is only +0.004 and run-to-run noise is unknown;
(2) D7 (ν 0.7) as the last point on the curve: it wins if it closes the fine-16S and few-label gaps without
losing the coarse-community and silicate gains, otherwise stay with D5; (3) a where-and-when baseline;
(4) repeated-station leakage. ✅ (3)/(4) on stage1_6 (2026-12-01): the rotation partly measures site recognition, much more for the D arms (decision log "Pressure tests"); judge eDNA on siteout from here.

*Pressure tests now, on the stage1_6 embeddings (A, D3, D5), CPU only.* New in the probes (all datasets):
`meta_rff` (random Fourier features of lat, lon and season at 0.05-2 degree scales: any smooth where x when
pattern) and `site_season` (one-hot station + month + station x seasonal cycle: memorises repeated
stations), next to the linear `meta`. New robust step `spatial` (eDNA, SFER): the same test years and test
sets as the rotation, but each test sample is predicted by a probe that saw neither its year nor its site
fold (5 folds). Three fold assignments: `randfold` (random samples: the control, same training size, sites
shared), `siteout` (stations held out), `blockout` (0.5 degree blocks held out). The stations repeat:
66 stations, 95 % of the 913 events at stations visited in >= 3 years.
```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --job-name=oefm_pressure6 \
  --export=ALL,RUNS="stage1_A stage1_D3 stage1_D5",TAG=pressure6,EXTRA="--embeddings-from stage1_6 --windows causal retro retro1 retro3 --steps robust --robust rotate spatial" cluster/evaluate.sbatch
# when done (login node, seconds):
python scripts/pressure_tests.py data/runs/eval_pressure6
```
Paste the whole `pressure_tests.py` output. Reading:
- (3) "embedding - best baseline" per cell, with 95 % intervals resampling whole test years. Embeddings must
  clearly beat the best of the three baselines (interval above 0, most cells).
- (4) "drop to siteout" per feature set. `site_season` shows what pure site memorisation looks like (its
  drop should be large). If the embeddings drop sharply too, the probes recognise sites; a small drop
  (and embeddings still above the baselines under siteout / blockout) means they read ocean state.
  On synthetic data a station-only embedding drops +0.51, an ocean-state embedding +0.02.

*Training (GPU; the per-user GPU cap runs them one after the other, ~28 h each):* (2026-12-01: D5s2 cancelled, D7 running; evaluation commands now in I7)
```bash
sbatch --account=191001-366746 --export=ALL,ARM=D,NAME=stage1_D5s2,OVERRIDES="loss.nu=0.5 run.seed=20261113",CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=D,NAME=stage1_D7,OVERRIDES="loss.nu=0.7",CHAIN=1 cluster/train.sbatch
```
`run.seed` changes the initialisation and the training-sample order only; the held-out tiles and periods
come from `config/pilot.yaml` and stay the same. Check the first lines of each log show the overrides.

*Then evaluate all four together (tag stage1_7, with the pressure tests), and the few-label control:*
```bash
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D5 stage1_D5s2 stage1_D7",TAG=stage1_7,EXTRA="--windows causal retro retro1 retro3 seasonal --steps embed probes pace robust amplitude focused --robust rotate bootstrap pace_era retention spatial" cluster/evaluate.sbatch
# after it (CPU array, reuses data/eval_external/subsample/):
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D5 stage1_D5s2 stage1_D7",EMB=stage1_7,PREFIX=subsample7 cluster/subsample_control.sbatch
```
Then (login node):
```bash
R=data/runs/eval_stage1_7/robust_rotate.csv
python scripts/a_vs_d3.py $R --a stage1_D5/e1 --b stage1_D5s2/e1    # seed noise: D5 vs its repeat
python scripts/a_vs_d3.py $R --b stage1_D5s2/e1                     # A - D5 (seed 2)
python scripts/a_vs_d3.py $R --b stage1_D7/e1                       # A - D7
for b in stage1_D5 stage1_D5s2 stage1_D7; do
  python scripts/subsample_control.py summarise data/runs --n 20 --prefix subsample7 --b $b/e1 --full $R; done
python scripts/pressure_tests.py data/runs/eval_stage1_7
```
and copy back `data/runs/eval_stage1_7/probes_summary.csv`, `robust_bootstrap.csv`, `robust_rotate.csv`,
`robust_spatial.csv`; paste the amplitude table from the log. Seed noise reading: if D5 vs D5s2 differs by
about as much as A vs D5 (+0.004 full set), the A / D5 tie is within run-to-run noise.
D7 rule (yours): D7 wins if, against D5, it closes A's lead on the fine 16S families (16S pc, nmf_k20,
phyto, taxon) and the few-label gap (subsample7, A - D7 vs A - D5), without losing nmf_k5 (both markers)
or silicate (SFER si, all four windows above A). Otherwise D5.

**I7. Stage 2 with A, after the D7 check; sensor-identity test (2026-12-01)** ✅ D7 checked (eval_stage1_7,
2026-12-03): it does not close A's lead on new stations (A - D7 siteout causal +0.100, D7 >= A in 0 % of
cells; D7 ties D5), so by your rule stage 2 goes ahead with A. Sensor identity: every arm's E1 tells the
sensor apart almost perfectly, A most of all (decision log "Sensor identity"). subsample7 was not run and is
no longer needed (D7 is not a candidate). Your decision: A for
stage 2, after D7 (ν 0.7) has finished and been checked. D5's second seed was cancelled (the held-out-site
gap of +0.10 is far beyond run-to-run noise); D7 is training. Bio-GO-SHIP stays the real out-of-place,
out-of-time test (no repeated stations to memorise), once its tiles are in.

*Sensor-identity leakage, now (A, D3, D5; GPU for embedding, ~30-60 min).* Can a probe tell from E1 which
sensor produced an observation? Matched same-tile same-day pairs of two products (<= 4 h apart, each
product's best observation that day, valid share >= 0.3), each observation embedded alone, E1 at cells
valid in both; per product pair a ridge classifier, out of fold with 5 folds grouped by tile.
`paired_2afc` (same cell, same day: share where the classifier ranks the right observation higher) and
`auc`: 0.5 = cannot tell. `dist_ratio`: sensor change / scene-to-scene change at E1. `raw` (Rrs on the
MODIS bands) is the input control. Same-family pairs (VIIRS SNPP / NOAA-20 / NOAA-21, OLCI A / B) are the
near-identical-instrument reference. OLCI passes ~3 h before the afternoon sensors (geometry + real change).
```bash
git pull
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D3 stage1_D5",TAG=sensor6,EXTRA="--steps sensor" cluster/evaluate.sbatch
```
Paste the table after "Sensor identity from E1" in the log, and copy back
`data/runs/eval_sensor6/sensor_identity.csv`. Reading: E1 near 0.5 with raw well above 0.5 = the encoder
removed what the input shows; E1 near 1 (and dist_ratio not small) = sensor artefacts survive.

*D7 check, when training is done* (supersedes the stage1_7 commands in I6; GPU):
```bash
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D5 stage1_D7",TAG=stage1_7,EXTRA="--windows causal retro retro1 retro3 seasonal --steps embed probes pace robust amplitude focused sensor --robust rotate bootstrap pace_era retention spatial" cluster/evaluate.sbatch
# after it (CPU array; the same 20 random 393-event subsets):
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D5 stage1_D7",EMB=stage1_7,PREFIX=subsample7 cluster/subsample_control.sbatch
```
Then on the login node:
```bash
R=data/runs/eval_stage1_7
python scripts/a_vs_d3.py $R/robust_spatial.csv --split siteout --b stage1_D7/e1                      # A - D7, new stations
python scripts/a_vs_d3.py $R/robust_spatial.csv --split siteout --a stage1_D5/e1 --b stage1_D7/e1     # D5 - D7, new stations
python scripts/a_vs_d3.py $R/robust_spatial.csv --split blockout --b stage1_D7/e1
python scripts/a_vs_d3.py $R/robust_rotate.csv --b stage1_D7/e1                                       # A - D7, year rotation
python scripts/pressure_tests.py $R
python scripts/subsample_control.py summarise data/runs --n 20 --prefix subsample7 --b stage1_D7/e1 --full $R/robust_rotate.csv
```
Paste those outputs and the amplitude table from the log; copy back `probes_summary.csv`,
`robust_bootstrap.csv`, `robust_spatial.csv` and `sensor_identity.csv` from `$R`. Your D7 rule, applied on
held-out stations (the fair eDNA headline since the pressure tests): D7 wins only if it closes A's lead on
new stations (fine 16S families and the few-label gap) without losing nmf_k5 or silicate; otherwise stage 2
goes ahead with A.

**I8. Before stage 2: A + D5 concatenated, and MODIS-only transfer (2026-12-03)** ▶️. Your decision: run
both, A vs D5, before stage 2; stage 2 may also wait for Bio-GO-SHIP.

*(a) A + D5 concatenated (CPU, existing stage1_7 embeddings; Granite tile added so it gets held-out stations
too).* `--concat` joins the two E1 vectors column-wise (each column standardised, one ridge penalty).
```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --export=ALL,RUNS="stage1_A stage1_D5",TAG=concat7,EXTRA="--embeddings-from stage1_7 --concat stage1_A/e1+stage1_D5/e1 --extra-features data/eval_external/granite_tile.npz --windows causal retro retro1 retro3 seasonal --steps probes robust --robust rotate bootstrap spatial --seq-covariates on" cluster/evaluate.sbatch
```
Then on the login node:
```bash
R=data/runs/eval_concat7; AD="stage1_A/e1+stage1_D5/e1"
python scripts/a_vs_d3.py $R/robust_spatial.csv --split siteout --b $AD                    # eDNA, new stations: A - (A+D5)
python scripts/a_vs_d3.py $R/robust_spatial.csv --split siteout --datasets sfer --b $AD    # SFER nutrients + Chl
python scripts/a_vs_d3.py $R/robust_spatial.csv --split blockout --datasets sfer --b $AD
python scripts/a_vs_d3.py $R/robust_rotate.csv --datasets sfer --b $AD
python scripts/a_vs_d3.py $R/robust_spatial.csv --split siteout --b granite/tile           # Granite on new stations
python scripts/pressure_tests.py $R
```
Copy back `probes_summary.csv`, `robust_rotate.csv`, `robust_spatial.csv`, `robust_bootstrap.csv`.
Your rule: A + D5 is worth offering if it beats A on nutrients without losing eDNA. On held-out stations
NO3 and PO4 have no skill for any model (R^2 < 0), so "nutrients" here means silicate and Chl.

*(b) MODIS-only transfer.* Embed the evaluation samples again with MODIS-Aqua as the only sensor in the context
(GPU; written next to the stage1_7 embeddings as embeddings_<window>_modis.npz), then score
(CPU): probe trained on all-sensor embeddings applied to MODIS-only ones (`all_modis`), against
`all_all` and `modis_modis`.
```bash
jid=$(sbatch --parsable --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_D5",TAG=stage1_7,EXTRA="--windows causal retro retro1 retro3 --pace modis --steps embed" cluster/evaluate.sbatch)
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$jid --export=ALL,RUNS="stage1_A stage1_D5",TAG=transfer7,EXTRA="--embeddings-from stage1_7 --concat stage1_A/e1+stage1_D5/e1 --windows causal retro retro1 retro3 --steps robust --robust transfer" cluster/evaluate.sbatch
# when both are done:
python scripts/transfer_test.py data/runs/eval_transfer7
```
(The embed job rewrites eval_stage1_7/models.json with A and D5 only; nothing reads it.) Paste the
transfer_test output; copy back `data/runs/eval_transfer7/robust_transfer.csv`. Reading: shift cost
(modis_modis - all_modis) near 0 = the sensor shift seen in the identity test is harmless for probes;
large = a probe trained on today's mixed-sensor record must be refitted for MODIS-only years. Info cost
(all_all - modis_modis) is what the other sensors add. The question for A: does its lead over D5 survive
in all_modis?

**J. Bio-GO-SHIP global benchmark (2026-11-23; runs alongside H on `service`)** ▶️. A downstream
test outside Florida: the Granite / Bio-GO-SHIP metagenome benchmark (same samples, targets and
protocol; instructions in `multimodal_seusmbol/instructions_agent_biogoship.md`). Decision log:
"Bio-GO-SHIP as a global downstream benchmark". Its own config (`config/biogoship.yaml`, generated
by `scripts/make_biogoship_config.py`) and data root (`data_biogoship/`), so nothing in `data/`
changes: 16 cruises (2011–2025), 1,977 samples → 50 zones (each its own LAEA projection, ≤ 1,500 km),
377 corridor boxes, ~13,400 tiles. Windows per box: the cruise window (30 d before the first sample
to 15 d after the last) plus two 45-day PACE-era windows in other seasons. The seven encoder
products as in Florida (no PACE SFREFL: not an encoder input); no physical products (stage 1 is optical).

*J1. Copy the bundle and link GEBCO* (from the laptop, in `multimodal_seusmbol/`):
```bash
scp biogoship_granite_kegg/data/results/benchmark_export.zip hmp278@ptolemy-login-2.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/
```
Then on Ptolemy:
```bash
git pull
mkdir -p data_biogoship/raw data_biogoship/processed/regional/eval
ln -s "$PWD/data/raw/gebco" data_biogoship/raw/gebco
unzip -q benchmark_export.zip -d data_biogoship/processed/regional/eval/
ls data_biogoship/processed/regional/eval/benchmark_export   # benchmark_eval.py granite kegg samples.csv targets targets_sample tiles.csv within_tile_pairs.csv
```
(If the zip unpacks without the `benchmark_export/` folder, move its contents into one.)

*J2. Dry-run inventory (downloads nothing; ~9,000 CMR searches, a few hours).* `credentials.sh` sourced:
```bash
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/biogoship.yaml,OEFM_DATA_ROOT=$PWD/data_biogoship cluster/inventory.sbatch
```
Paste back `tail -60 logs/oefm_inventory_<id>.out` (the per-product file counts and GB). I check the
size (estimate 8–10 TB raw) before anything downloads.
✅ Inventory job 116443 (2026-11-24): the searches all ran and the manifest was written per product;
the closing status table crashed (`KeyError: 'core'`, it assumed Florida's `time.core`; fixed).
PACE SFREFL alone was 10,546 files, 7,632 GB. SFREFL is not an encoder input
(`training.sensors.include`), so config/biogoship.yaml now has `exclude_products: [pace_oci_sfrefl]`:
it is never downloaded or tiled (its manifest rows stay `planned`, unused). Per-product totals
without it, on the login node (reads the manifest only):
```bash
git pull
source cluster/env.sh && OEFM_CONFIG=config/biogoship.yaml OEFM_DATA_ROOT=$PWD/data_biogoship python -m oefm status
```
✅ Status (2026-11-24), without SFREFL: 107,100 files, **10.2 TB** (7.7 TB in 2024+, mostly the two
PACE-era seasonal windows; 2.5 TB historical). MODIS 487 GB (from 2011-08-30), OLCI-A 2,306, OLCI-B
2,171, PACE AOP 1,762, VIIRS-J1 1,289, VIIRS-J2 899, VIIRS-SNPP 1,299 GB. Approved for download (J3).

*J3 — superseded by K4 (download-tile-delete, tiles only). Kept for reference:*
```bash
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/biogoship.yaml,OEFM_DATA_ROOT=$PWD/data_biogoship,CHAIN=3 cluster/download.sbatch
# when the download has finished:
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/biogoship.yaml,OEFM_DATA_ROOT=$PWD/data_biogoship,STEPS="layout grid tiles sequences" cluster/prep.sbatch
```

*J4. Embed with the Florida-trained runs, then score* (embedding ~1 h on one A100; scoring ~10–20 h
on `service`):
```bash
sbatch --account=191001-366746 --export=ALL,RUNS="stage1_A stage1_B stage1_C",TAG=stage1 cluster/biogoship_embed.sbatch
# when it has finished:
sbatch --account=191001-366746 --export=ALL,TAG=stage1 cluster/biogoship_bench.sbatch
```
Paste back `tail -40` of the embed log and `tail -200` of the bench log; copy
`data_biogoship/runs/eval_stage1/biogoship_*.csv` to `multimodal_seusmbol/eval_results/biogoship_stage1/`.
The bench log starts with the Granite reproduction check (must give all KOs 17.60, C 53.80, D 13.96,
A 13.71, Dp 16.36, B 10.33, De 18.89). After H, rerun J4 with D and D3 added (`TAG=stage1_5`); after
the global retrain (J5), with the retrained winner.

*J4 on the v3 runs (2026-12-08; Bio-GO-SHIP exists only as v3 tiles, so the v2 stage-1 runs cannot be
embedded there).* The embed step now takes the tile store from the runs, `processing.stats_dir` in
config/biogoship.yaml maps v2 / v3 to Florida's statistics (v3: tiles/v3/train_stats/pilot_florida_gulf),
and evaluation points on v3 read only the region tiles that hold a sample. Embedding on a 1g.10gb slice
(the full A100s are busy with training), batch 4:
```bash
git pull
jid=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 v3_N1",TAG=v3_n1,EXTRA="--batch 4" cluster/biogoship_embed.sbatch)
sbatch --account=191001-366746 --gres=none --dependency=afterok:$jid --export=ALL,TAG=v3_n1 cluster/biogoship_bench.sbatch
```
Paste back `tail -40` of the embed log and `tail -200` of the bench log; copy
`data_biogoship/runs/eval_v3_n1/biogoship_*.csv` to `multimodal_seusmbol/eval_results/biogoship_v3_n1/`.
Granite reproduction check: with the current bundle (R71) all KOs 16.86, C 51.87, D 13.18, A 13.01,
Dp 15.57, B 10.68, De 20.01. **The cluster had the pre-R71 bundle** (v3_n1 reproduced 17.60 / 53.80 / ...,
depth covariate = KO-assigned reads). Replace it, then rescore (CPU only; the embeddings are kept):
```bash
# laptop, from multimodal_seusmbol/:
scp biogoship_granite_kegg/data/results/benchmark_export.zip hmp278@ptolemy-login-2.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data_biogoship/processed/regional/eval/
# Ptolemy:
cd data_biogoship/processed/regional/eval && mv benchmark_export benchmark_export_preR71 && unzip -q benchmark_export.zip && cd -
git pull
sbatch --account=191001-366746 --gres=none --export=ALL,TAG=v3_n1 cluster/biogoship_bench.sbatch
```
Rescore 119157 (R71 bundle): Granite check reproduced 16.86 / 51.87 / 13.18 / 13.01 / 15.57 / 10.68 / 20.01;
paired and pace done; extended crashed on 2 HiSeq I09N-2016 samples without read pairs (fixed: left
out, as in the bundle's own benchmark). Rerun the extended step and the report only:
```bash
git pull
sbatch --account=191001-366746 --gres=none --export=ALL,TAG=v3_n1,STEPS="extended report" cluster/biogoship_bench.sbatch
```
Copy `data_biogoship/runs/eval_v3_n1/biogoship_*.csv` to `multimodal_seusmbol/eval_results/biogoship_v3_n1_r71/`.
Done 2026-12-09 (R71 results in RESULTS.md "Bio-GO-SHIP benchmark on the R71 bundle"; headline 11 updated).
Rerun with N3 / P / PN / A seed 2 added (new TAG) when they exist.

*J5. Arm A trained on Florida + the Bio-GO-SHIP corridors (built 2026-12-08; your decision: now, not
after stage 2; optical only like v3_A_s1, no physics, no nutrients).* Both regions are already in the one
v3 tile store, each with its own index phase, so J5 is a config: `config/j5_florida_biogoship.yaml`
(generated by `scripts/make_j5_config.py`; regenerate after changing pilot.yaml or biogoship.yaml).
- Regions: the 3 Florida regions (domain `florida`, 293 tiles) + the 377 corridor regions (domain
  `biogoship`, 12,251 tiles); index phases pilot_florida_gulf + biogoship_global.
- Own normalisation statistics: `train_stats/j5_florida_biogoship` (both domains). Every run now records
  its statistics (train_config data.stats_dir), and evaluation embeds each run with its own, so J5 and the
  Florida runs can be evaluated together (old runs without the record keep the config's statistics).
  With mixed statistics the pace / amplitude / sensor steps are skipped (run them per run).
- Sampling: 50 % of training sequences from each domain (training.domain_share; month and PACE-era
  balance within each domain). Same 30,000 steps x 128 as v3_A_s1.
- Geographic hold-out blocks are drawn per domain, so Florida's held-out blocks are exactly v3_A_s1's
  (tested). The corridors get their own: 7,666 train / 2,534 geo_test / 2,051 buffer tiles. Of the
  benchmark samples, 1,188 are on training tiles, 389 on held-out tiles, 349 on buffer tiles, 51 on
  no region tile (zone edge); 32 GOMECC4 samples fall in the Florida domain. Training imagery is
  2018-2025 as for Florida, so the five pre-2018 cruises (BVAL46, AE1319, NH1418, I09N-2016, P18; 389
  samples) are seen only through the 2024-2025 seasonal windows. Both give a seen / unseen contrast
  inside the benchmark (to report after the run).

*J5a. Sequences and statistics (CPU, any time):*
```bash
git pull
sbatch --account=191001-366746 --gres=none --export=ALL,OEFM_CONFIG=config/j5_florida_biogoship.yaml,STEPS="sequences normstats" cluster/prep.sbatch
```
Paste back `tail -40 logs/oefm_prep_<id>.out` (anchors per split and domain, normstats lines) and
`cat data/processed/global/tiles/v3/index/sequence_summary_j5_florida_biogoship.csv`.

*J5b. Train (4 GPUs, after J5a; queue it behind the running full-GPU job with `--dependency=afterany:<id>`):*
```bash
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/j5_florida_biogoship.yaml,ARM=A,NAME=j5_A_s1,OVERRIDES="data.tile_store=v3",CHAIN=1 cluster/train.sbatch
```
The log starts with the anchors and sampling share per domain. Paste back `head -30` once it has logged
a few hundred steps: if the loader wait is far above v3_A_s1's 22.8 % (bigger index), cancel and we
look at the loader first.

*J5 round 2 (2026-12-13; after J5b 119161 ✅, P failed the rule, N dropped). Priorities:* (1) J5c, the
evaluation of j5_A_s1 on both benchmarks, now with in-situ temperature added at the probe and a
seen / unseen split; (2) two training runs that settle the sampling choices for a multi-region (and later
global) model without waiting for J5c: **J5n** = J5 with natural proportions (no domain share; Florida ~14.5 %
of draws; same phase, tiles, statistics and held-out blocks as J5, no prep) and **J5-corridors** = the
corridor regions only (phase j5_biogoship_only, own statistics; prep first). Read together: 50/50 vs natural
(what global sampling to use), and corridors with vs without Florida (does mixing regions help or cost each
one). The benchmark's new feature sets (built 2026-12-13, `oefm/model/biogoship.py`):
- paired: `temperature` (in-situ temperature spline alone), `granite+T` (32 Granite PCs + spline, the Granite
  project's "baseline"), `<run>_e1+T` and `raw+T` (E1's first 32 PCs + spline); checks on all 1,215 tiles
  reproduce the project's values exactly (local test: temperature 11.17 / 47.51 / 6.80, granite+T 16.60 /
  51.22 / 13.04 for all KOs / C / A). In-situ temperature is ship data: an upper bound for what a satellite
  SST added at the probe could give.
- split (new step): every paired feature set's leave-one-cruise-out predictions scored within groups: J5's
  geographic label of each benchmark tile (1,215 tiles: 700 train, 248 geo_test, 229 buffer, 38 none) and
  cruise era (118 tiles before 2018, P18 and I09N-2016; 1,097 from 2018) -> `biogoship_split.csv`.
```bash
git pull
# E1. J5c Bio-GO-SHIP: embed on the 1g slice, then score (CPU; temperature sets and the split included)
jid=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 j5_A_s1",TAG=j5,EXTRA="--batch 4" cluster/biogoship_embed.sbatch)
sbatch --account=191001-366746 --gres=none --dependency=afterok:$jid \
  --export=ALL,TAG=j5,STEPS="paired split extended report" cluster/biogoship_bench.sbatch
# E2. J5c Florida: does adding the corridors cost anything in Florida? (1g slice; may wait for E1's slice)
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 j5_A_s1",TAG=stage2_j5,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --steps embed probes robust --robust rotate bootstrap spatial --extra-features data/eval_external/physics_v3.npz --concat v3_A_s1/e1+physics/all j5_A_s1/e1+physics/all" cluster/evaluate.sbatch
# T1. J5n: natural proportions (4 GPUs, ~43 h; no prep)
t1=$(sbatch --parsable --account=191001-366746 --export=ALL,OEFM_CONFIG=config/j5n_florida_biogoship.yaml,ARM=A,NAME=j5n_A_s1,OVERRIDES="data.tile_store=v3",CHAIN=1 cluster/train.sbatch)
# T2. J5-corridors: sequences + statistics (CPU, now), then train after T1
p=$(sbatch --parsable --account=191001-366746 --gres=none --export=ALL,OEFM_CONFIG=config/j5b_biogoship_only.yaml,STEPS="sequences normstats" cluster/prep.sbatch)
sbatch --account=191001-366746 --dependency=afterok:$p,afterany:$t1 --export=ALL,OEFM_CONFIG=config/j5b_biogoship_only.yaml,ARM=A,NAME=j5b_A_s1,OVERRIDES="data.tile_store=v3",CHAIN=1 cluster/train.sbatch
echo "E1 embed $jid  T1 $t1  T2 prep $p"
```
(If T1 hits the 48 h limit, its follow-on and T2 could both become eligible; J5 took 43.1 h, so unlikely.)
Bring back: `eval_j5` biogoship_*.csv (incl. biogoship_split.csv) -> `eval_results/biogoship_j5/`;
`eval_stage2_j5` CSVs -> `eval_results/stage2_j5/`; T1 / T2 training log heads (domain counts) and tails;
`tail -40` of the T2 prep log; all job numbers. Evaluating T1 and T2 (the same two benchmarks) comes next.
Corridors-only labels: the 12,251 corridor tiles keep exactly J5's labels; the 77 tiles that J5 gave to
Florida (overlaps) are corridor tiles there.

**T3. J5 at 60,000 steps (queued behind T2, 2026-12-14) ⏸ submitted as 120434, waits for T1 / T2.** Question: is J5's small Florida
cost (v3 ahead by 0.00-0.04 in G-fair and E2) step dilution? At share 0.5, J5 saw half as many Florida
batches as v3 in 30,000 steps; 60,000 steps matches v3's Florida exposure. If the cost vanishes, it was
dilution and longer (global) training removes it; if not, it is competition for capacity. Fresh run (not a
resume of j5_A_s1), same config, cosine schedule over 60,000 steps; ~86 h, so CHAIN=2.
`--dependency=singleton` keeps it from running beside any other `oefm_train` job (one full-GPU allocation at
a time), so it starts after T2 and T2's follow-on, whichever order Slurm picks:
```bash
git pull
sbatch --account=191001-366746 --dependency=singleton --exclude=ptolemy-gpu-0[2-4] \
  --export=ALL,EXCLUDE=ptolemy-gpu-0[2-4],OEFM_CONFIG=config/j5_florida_biogoship.yaml,ARM=A,NAME=j5_A_s1_60k,OVERRIDES="data.tile_store=v3 optim.steps=60000",CHAIN=2 cluster/train.sbatch
```
Drop the `--exclude` / `EXCLUDE` once the admins have cleared gpu-02..04. Check the log head shows
`overrides data.tile_store=v3 optim.steps=60000`. Cancel it (`scancel`) if T1 / T2 make it moot.
Evaluation afterwards: E2 (Florida) and G-fair with RUNS="v3_A_s1 j5_A_s1 j5_A_s1_60k".

*J5c. Evaluate (after J5b):* the Bio-GO-SHIP benchmark (current R71 bundle) with v3_A_s1 and j5_A_s1
together (`RUNS="v3_A_s1 j5_A_s1"`, TAG=j5, commands as J4), and the Florida stage-2 evaluation with
j5_A_s1 added (does adding the corridors cost anything in Florida?). The comparisons to log:
Florida -> Bio-GO-SHIP (v3_A_s1, done: far below Granite), Florida + P -> Bio-GO-SHIP (needs the physics
cube on the corridors: not built, needs global physics downloads for the cruise and season windows),
Florida + corridors (J5) and, later, J5 + P.

**L. Stage 2 on A (2026-12-03)** ▶️ (decision log "Stage 2 on A"). L1 v3 loader ✅ built -> L2 A on v3,
two seeds -> L3 MUR / physics and PISCES tiling into catalog_v1, P / N / PN code (during L2) -> L4 train P, N
(two weights), PN -> L5 evaluate by the fixed rule.

*L1. v3 loader (built 2026-12-03).* `TileSequences` reads catalog_v1 stores when the tile store is v3
(`training.tile_store`, env `OEFM_TILE_STORE`, or a run's `data.tile_store`, which training records and
evaluation applies; runs on different stores cannot be evaluated together). It reproduces v2's
training-mask reflectance from the v3 clean means, builds OLCI's 1.2 km cells from 300 m, and takes the
catalog_v1 tiles touching the config regions (293 for the pilot, each location once; v2 had 272 on its own
grid, so the geographic test blocks differ from v2's). Normalisation statistics for v3 go to
`<v3_root>/train_stats/<phase>/` (v2's stay where they are). Physics, PISCES targets and bathymetry are
off for v3 until L3. Prune the stale index rows, re-export the index, check the sequences and build the
v3 statistics (CPU, a few hours; the prune runs on the 38 GB processing.sqlite):
```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --export=ALL,OEFM_TILE_STORE=v3,STEPS="index3 sequences normstats" cluster/prep.sbatch
```
(Job 117943, the first try, failed in normstats: `BoundsCheckError ... length 368`. Cause: a re-tile with new
rules that stores fewer tiles left the earlier tiling's v3_tiles rows of the dropped tiles in the index, with
row numbers past the end of the store, or pointing at another tile. Fixed 2026-12-03: `record` now deletes a
granule's rows before writing, `index3` prunes rows whose overpass says not stored, and the loader checks that
every row's tile ID matches the store. That job also wrote its v3 sequence summary over the v2 file
`tiles/v2/index/sequence_summary.csv`; v3 summaries now go to `tiles/v3/index/sequence_summary_<phase>.csv`,
and `STEPS=sequences` without OEFM_TILE_STORE regenerates the v2 one.)
Paste back `grep -A40 "sequences" logs/oefm_prep_<id>.out | head -60` and the normstats lines (`tail -40`).
I compare anchors per split and year with the v2 numbers before L2.

*L3a. Physics and PISCES targets on the v3 tiles (✅ built and run 2026-12-03).* New:
GLORYS mixed-layer depth (`glorys_mld`, mlotst, MY -> MY interim -> analysis/forecast, tagged origin
model) as a physics variable (log-transformed; precipitation log1p); every physics variable has a
normalisation (training tiles x training days) and an origin tag in the cube; PISCES targets also per
4 x 4 coarse cell (8 x 8 fine cells each, the nutrient head's grid). Cubes go to
`<v3_root>/physics|targets/<phase>/`. (1) MLD download on `service` (credentials.sh sourced; the
Florida manifest, so not the Bio-GO-SHIP stream's):
```bash
git pull
sbatch --account=191001-366746 --export=ALL,PRODUCTS=glorys_mld cluster/inventory.sbatch
# when it is done (paste its last lines):
sbatch --account=191001-366746 --export=ALL,PRODUCTS=glorys_mld cluster/download.sbatch
```
(2) then crop MLD and build both v3 cubes (CPU):
```bash
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --export=ALL,OEFM_TILE_STORE=v3,PRODUCTS=glorys_mld,STEPS="crop physics targets" cluster/prep.sbatch
```
Paste back the `physics` lines (days with data per variable, incl. mld) and the `PISCES targets` line.
If the inventory says a GLORYS dataset ID is not in the catalogue, paste that line (the IDs are my best
knowledge of the Copernicus names).
(2026-12-03: inventory 117967 stopped on `DatasetNotFound: cmems_mod_glo_phy_myint_0.083deg_P1D-m`; download
117968 then had nothing to fetch. Unknown IDs are now skipped with a warning and the interim ID is out of the
config until confirmed. List the real daily IDs on the login node, then rerun the inventory:)
```bash
python -c "
import copernicusmarine as cm
for pid in ('GLOBAL_MULTIYEAR_PHY_001_030', 'GLOBAL_ANALYSISFORECAST_PHY_001_024'):
    for p in cm.describe(product_id=pid, disable_progress_bar=True).products:
        for d in p.datasets:
            if 'P1D' in d.dataset_id: print(pid, d.dataset_id)"
sbatch --account=191001-366746 --export=ALL,PRODUCTS=glorys_mld cluster/inventory.sbatch
```

*L3b/c. P / N / PN code (built 2026-12-03).* Arm A plus `stage2` (config/train_stage1.yaml):
- P (`stage2.physics=true`): per physics variable and 4 x 4 coarse cell, an MLP over the 90 daily values
  (+ availability) -> one token, + variable / position / view embeddings; bathymetry -> 16 static tokens;
  2 cross-attention fusion blocks after the temporal stage (output projections zero-initialised: fusion
  starts as the identity); modality dropout 0.3 (whole sequences without physics). Input only.
- N (`stage2.nutrients=true`, `stage2.nut_weight=0.1 | 0.3`): a linear head on E1 pooled over each coarse
  cell (8 x 8 fine cells, E1 weighting with gradients) -> PISCES PO4 / NO3 (normalised log, coarse coverage
  >= 0.5). The first 200 steps run with nutrient weight 0 and measure reconstruction / nutrient loss; the
  weight is then nominal x that ratio (logged "nutrient weight calibrated ...", saved in the checkpoint).
- Evaluation: `--pace nophys` embeds the same runs without physics; `--with-paces nophys` adds them as
  `<run>/e1@nophys` to every probe step; `scripts/pisces_features.py` -> PISCES PO4 / NO3 at the samples
  (extra features); `--concat <run>/e1+pisces/po4`; `scripts/residual_phosphate.py` = the gain from PO4
  on top of each run's E1 (should shrink for N).
- Two-GPU sync is tested with physics on one rank only. 99 tests pass.

*L3d. Benchmark P+N before the long runs (after L3a; ~1 h on 4 GPUs; waits behind L2 if the cap applies).*
Checks memory and speed with fusion, and that calibration fires at step 200:
```bash
sbatch --account=191001-366746 --export=ALL,ARMS=A,LENGTHS=16,BATCHES=32,BENCH_STEPS=300,TAG=_pn,OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.nutrients=true" cluster/benchmark.sbatch
```
Paste the BENCHMARK line and the "nutrient weight calibrated" line.

*L4. Stage 2 runs (N ~44 h, P ~41 h projected; CHAIN=1 covers an overrun of 48 h). Order (your call 2026-12-04): N1, N3 first (they add only a linear head:
no need to wait for the benchmark, which checks P's fusion memory), then P after the benchmark, then PN
with the better N weight. v3_A_s2 is postponed (weekend); no run depends on it, but the stage-2 decision
needs the seed spread of v3_A_s1 and v3_A_s2, so final calls wait for it:*
```bash
sbatch --account=191001-366746 --export=ALL,ARM=A,NAME=v3_P,OVERRIDES="data.tile_store=v3 stage2.physics=true",CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=A,NAME=v3_N1,OVERRIDES="data.tile_store=v3 stage2.nutrients=true stage2.nut_weight=0.1",CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=A,NAME=v3_N3,OVERRIDES="data.tile_store=v3 stage2.nutrients=true stage2.nut_weight=0.3",CHAIN=1 cluster/train.sbatch
# PN after N1 / N3 are evaluated (W = the better weight):
# sbatch --account=191001-366746 --export=ALL,ARM=A,NAME=v3_PN,OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.nutrients=true stage2.nut_weight=W",CHAIN=1 cluster/train.sbatch
```

*L5. Evaluation of the v3 runs (written 2026-12-07).*
L5a (CPU, now; the GPU env, since the scripts import evaluate -> torch; 118946 failed in the CPU env): PISCES and physics at the evaluation samples, as extra probe features (also the coastal check (a)):
```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --cpus-per-task=8 --mem=64G --time=48:00:00 \
  --job-name=oefm_feat --output=logs/%x_%j.out --error=logs/%x_%j.err \
  --wrap "export OEFM_ENV=/scratch/ptolemy/users/$USER/envs/oefm_gpu && source cluster/env.sh && export OEFM_TILE_STORE=v3 && python scripts/pisces_features.py data/eval_external/pisces_v3.npz && python scripts/physics_features.py data/eval_external/physics_v3.npz"
```
L5a ✅ (118948): PISCES at 8,406 of 10,725 samples (the rest outside the cube or coarse coverage < 0.5),
physics at 10,725 of 10,725.

L5b (one 1g.10gb GPU slice; runs beside the training queue): first read of A seed 1 vs N1, on all samples.
Direction only: the decision needs v3_A_s2 (seed spread), N3, then one full evaluation of all runs.
`--batch 4`: batch 16 ran out of memory on the 10 GB slice (118949). PISCES is NOT in this job: probes
score only samples with every feature set, and PISCES is missing at 2,319 (likely coastal) samples, which
would drop them from the A vs N comparison too.
```bash
jid=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 v3_N1",TAG=stage2_n1,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --steps embed probes robust --robust rotate bootstrap spatial --extra-features data/eval_external/physics_v3.npz --concat v3_A_s1/e1+physics/all" cluster/evaluate.sbatch)
```
L5c (CPU, after L5b, same embeddings): residual-phosphate test on the 8,406 samples with PISCES.
```bash
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$jid \
  --export=ALL,RUNS="v3_A_s1 v3_N1",TAG=stage2_n1_resid,EXTRA="--embeddings-from stage2_n1 --windows causal retro retro1 retro3 --steps robust --robust rotate spatial --extra-features data/eval_external/pisces_v3.npz --concat v3_A_s1/e1+pisces/po4 v3_N1/e1+pisces/po4" cluster/evaluate.sbatch
```
Paste back: `tail -150 logs/oefm_eval_<L5b id>.out`, `tail -80 logs/oefm_eval_<L5c id>.out`, and bring
back `data/runs/eval_stage2_n1/*.csv` and `data/runs/eval_stage2_n1_resid/*.csv`.

L5c ✅ (119154): no sign N1 put phosphate into E1, and PISCES phosphate adds <= 0.006 on top of either E1
(RESULTS.md "Residual-phosphate test").

L5d (one 1g.10gb slice, beside training; 2026-12-09): N3 with A and N1 re-embedded in the same job (one
consistent set of embeddings; ~15-20 h), then the residual test on the same embeddings (CPU):
```bash
git pull
jid=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 v3_N1 v3_N3",TAG=stage2_n3,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --steps embed probes robust --robust rotate bootstrap spatial --extra-features data/eval_external/physics_v3.npz --concat v3_A_s1/e1+physics/all" cluster/evaluate.sbatch)
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$jid \
  --export=ALL,RUNS="v3_A_s1 v3_N1 v3_N3",TAG=stage2_n3_resid,EXTRA="--embeddings-from stage2_n3 --windows causal retro retro1 retro3 --steps robust --robust rotate spatial --extra-features data/eval_external/pisces_v3.npz --concat v3_A_s1/e1+pisces/po4 v3_N1/e1+pisces/po4 v3_N3/e1+pisces/po4" cluster/evaluate.sbatch
```
Bring back `data/runs/eval_stage2_n3/*.csv` and `data/runs/eval_stage2_n3_resid/robust_*.csv` to
`multimodal_seusmbol/eval_results/stage2_n3/` and `.../stage2_n3_resid/`; no logs needed unless one fails.
L5d ✅ (119163 / 119164, 2026-12-10; copied to `eval_results/stage2_n3_reside/`, residual in its `residual/` subfolder): N3 no
better than N1, worse at retro3; N closed (RESULTS.md "N3 evaluation").

L5e (P, one 1g.10gb slice beside J5b; 2026-12-11): P stopped at step 29,519 of 30,000 (time limit). Its
learning rate there is ~1.35e-6 (cosine floor 1e-6), so the last 481 steps would change nothing measurable:
evaluate the checkpoint now (WEIGHTS=final falls back to checkpoint.pt; the log records step 29519) and
cancel the follow-on 119360, so that every later evaluation reads the same weights. First the runs without
physics in the context (`--pace nophys`, P only: A has no physics, so its nophys embedding is identical),
then A and P with physics, P without physics as `v3_P/e1@nophys`, and the downstream physics control:
```bash
scancel 119360
git pull
j1=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_P",TAG=stage2_p,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --pace nophys --steps embed" cluster/evaluate.sbatch)
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 --dependency=afterok:$j1 \
  --export=ALL,RUNS="v3_A_s1 v3_P",TAG=stage2_p,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --steps embed probes robust --robust rotate bootstrap spatial --with-paces nophys --extra-features data/eval_external/physics_v3.npz --concat v3_A_s1/e1+physics/all v3_P/e1+physics/all" cluster/evaluate.sbatch
```
Bring back `data/runs/eval_stage2_p/*.csv` to `multimodal_seusmbol/eval_results/stage2_p/`, plus the job
numbers. Readouts (decision log "Stage 2 on A"): P - A, P - (A + physics/all) (the bar: +0.020 to +0.032 on
eDNA), P@nophys - A (does the encoder still work without physics), P + physics/all - P (physics P left unused).
L5e ✅ (120053 / 120054, 2026-12-12): P fails the rule and never beats A + downstream physics; costs SFER
(RESULTS.md "P evaluation", headline 12). Decision on physics in the encoder vs at the probe: yours.

*L2. A on v3, two seeds (ready 2026-12-03; GPU; ~28 h each, in parallel if the GPU cap allows, else one after the other):*
```bash
sbatch --account=191001-366746 --export=ALL,ARM=A,NAME=v3_A_s1,OVERRIDES="data.tile_store=v3",CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=A,NAME=v3_A_s2,OVERRIDES="data.tile_store=v3 run.seed=20261113",CHAIN=1 cluster/train.sbatch
```

**K. Tiling v3: catalog_v1, download-tile-delete (2026-11-24)** ▶️ (decision log "Tiling v3").
Built: `oefm/catalog.py` (catalog_v1: 196 zones, scale error ≤ 0.21 % in band zones, ≤ 0.86 % at the
cap rims), `oefm/tiling3.py` (full swath, int16 at source scale, flag shares, clean mean in mixed
cells, angles, all single-layer fields, PACE Rrs_unc, SFREFL int16 with land cells empty (cloud kept, K1c),
OLCI at 300 m only), `oefm/stream.py` (download → tile → delete), `python -m oefm tiles3 | index3 |
stream | purge-raw`, PACE BGC (`pace_oci_bgc`, v3.2) in the products. Tiles go to the shared store
`data/processed/global/tiles/v3/` (catalog.json, `<product>/<year>/<granule>__<zone>.zarr.zip`,
`index/tile_observations_<phase>.parquet` and `index/overpasses_<phase>.parquet`). The v2 tiles and
everything reading them (H, I, J4 with Florida-trained runs on v2) are unchanged. Not built yet: the
v3 loader (needed before J4 on BioGO-SHIP and the stage-2 baseline) and MUR tiling into catalog_v1.
Check the 2 GB write test before each step (storage pool).

*K1. Trial on Florida (3 granules per product, raw kept):*
```bash
git pull
sbatch --account=191001-366746 --export=ALL,STEPS=tiles3,PER_PRODUCT=3 cluster/prep.sbatch
```
Paste back `tail -40 logs/oefm_prep_<id>.out` (seconds per granule, tiles and overpasses per
product, clipped values) and:
```bash
du -sh data/processed/global/tiles/v3/*/ ; du -ch data/processed/global/tiles/v3/*/*/*.zarr.zip | tail -1
```
I extrapolate the full Florida size and time from it before K2.

*K1 result (job 116488, 2026-11-24):* 3 granules per product, all done, none failed. See the
decision log "Tiling v3" for the numbers. Extrapolated to all Florida granules: ~3.0 TB of v3 tiles
vs ~4.0 TB raw. PACE AOP tiles are 2.2x their raw size, so K2 waits for the size breakdown.

*K1b. Size cuts 1-4 on the same granules (2026-11-24, your decision; decision log "Tiling v3").*
The re-tile with the new rules (FORCE=1) was submitted 2026-11-24, after the first breakdown script
ran > 20 min without output (it recompressed every tile; now it reads only the zip directories, in
seconds). K1 timing: 24/24 done, 16.1 s per granule wall (12 workers). The forced re-tile replaced
the K1 stores, so the before-per-field split is gone; the before totals are the K1 `du` above.
When the job is done:
```bash
git pull
python scripts/v3_size_breakdown.py
du -sh data/processed/global/tiles/v3/*/ ; grep "s per granule" logs/oefm_prep_<id>.out
```
Paste back all three. The header line of each product says which rules its stores were written with;
if SFREFL says "SFREFL empty CLDICE+LAND", the job ran the code before the cloud change and step K1c.1
re-tiles it.

*K1b result (job 116510, 2026-11-24):* 24/24 done with the size rules and SFREFL clouds kept
(stores say "SFREFL empty LAND", so K1c.1 is not needed). Florida ~2.3 TB (was ~3.0 TB) but
59.5 s per granule wall (was 16.1 s): zstd level 9. All of Florida at that rate: ~400 h on 12
workers. Numbers in the decision log "Tiling v3".

*K1d. zstd level and the candidate tile rules (login node, read-only, a few minutes each), on the K1b stores:*
```bash
git pull
python scripts/v3_codec_bench.py
python scripts/v3_whatif.py
```
Paste back both outputs. From them: `processing.v3_store.zstd_level`; the cloud/land rule
(threshold, basis tile or water); whether to cut the swath edge (`max_senz_deg`). Then one more forced
re-tile of the trial with the chosen settings, before K2. Note: the code now defaults to the
cloud/land rule (0.75, basis tile) and compact Rrs_unc, so do not run tiles3 until this is settled.

*K1d result (2026-11-24):* see the decision log "Tiling v3". Settings chosen: zstd level 7, your
tile rule, compact Rrs_unc, chlor_a as log10 int16 (your decision); no swath-edge cut (your decision).
Tiling needs no internet, so prep.sbatch now runs on `gpu-a100-mig7` (32 CPUs, 256 GB, 28 workers, no
GPU requested; your note, 2026-11-24).

*K1e. Re-tile the trial with the final settings, then the K1c checks:*
```bash
git pull
sbatch --account=191001-366746 --export=ALL,STEPS=tiles3,PER_PRODUCT=3,FORCE=1 cluster/prep.sbatch
```
When it's done: `python scripts/v3_size_breakdown.py`, `du -sh data/processed/global/tiles/v3/*/`,
`grep "s per granule" logs/oefm_prep_<id>.out`, and the K1c fill check and test_ddp (K1c.2, K1c.3).

*K1c. Before deleting raw at scale (after the K1b job has finished; do not `git pull` while a
tiles3 job runs, because its worker processes re-read the code):*
1. **(Not needed: job 116510 already ran with this rule.) SFREFL keeps cloud pixels (2026-11-24, your decision):** re-tile the trial's SFREFL granules
   with the new rule:
   ```bash
   git pull
   sbatch --account=191001-366746 --export=ALL,STEPS=tiles3,PER_PRODUCT=3,FORCE=1,PRODUCTS=pace_oci_sfrefl cluster/prep.sbatch
   ```
   Then rerun the breakdown and `du` as in K1b step 3.
Login-node commands use the project venv, not a conda env:
`conda deactivate; source /scratch/ptolemy/users/$USER/envs/oefm/bin/activate; export OEFM_DATA_ROOT=$PWD/data` (from the repo root).

2. **Fill-value check on more granules** (login node, read-only): Florida with 8 granules per
   product, plus the Bio-GO-SHIP files already downloaded (other latitudes):
   ```bash
   python scripts/flag_fill_check.py --per-product 8 --out data/reports/flag_fill_check_8.csv 2>&1 | tail -80
   OEFM_CONFIG=config/biogoship.yaml OEFM_DATA_ROOT=$PWD/data_biogoship python scripts/flag_fill_check.py --per-product 4 --out data_biogoship/reports/flag_fill_check.csv 2>&1 | tail -80
   ```
3. **test_ddp on Ptolemy** (two CPU processes over gloo, under a minute; it crashes locally from an OpenMP clash):
   ```bash
   source /scratch/ptolemy/users/$USER/envs/oefm_gpu/bin/activate   # torch.distributed; envs/oefm skips it
   python -m unittest discover -s tests -p test_ddp.py -v 2>&1 | tail -15
   ```
4. **SFREFL clipped values (added after K2):** K2 reported 291,515,357 clipped SFREFL cell-band values.
   A cell mean below -0.1106 is stored as FILL (missing), above 2.5107 as 2.5107. Find which side, which
   bands and which flags (login node, read-only, a few minutes):
   ```bash
   python scripts/sfrefl_range_check.py --granules 6 --files PACE_OCI.20240408T181326.L2.SFREFL.V3_1.nc PACE_OCI.20251108T134129.L2.SFREFL.V3_1.nc 2>&1 | tail -150
   python scripts/sfrefl_range_check.py --product pace_oci_aop --granules 4 2>&1 | tail -80   # same question for Rrs
   ```
   Result 2026-11-26: K1c.2 and K1c.3 pass. The first range check read with netCDF4 masking (hides values outside
   valid_min/valid_max) and found nothing; rerun the rewritten one (reads like tiling):
   ```bash
   python scripts/sfrefl_range_check.py --granules 6 --files PACE_OCI.20240408T181326.L2.SFREFL.V3_1.nc 2>&1 | tail -150
   ```
   SFREFL raw stays until this is understood (re-tiling SFREFL with a different range needs it).
5. **Result and decision (2026-11-26):** the clipped SFREFL values are pixels NASA marks invalid
   (outside rhos valid_min/valid_max -0.05..1.5), all cloud-flagged; tiling now treats them as fill before
   averaging (`processing.v3_store.mask_valid_range: [pace_oci_sfrefl]`; store attr
   `variables.refl.mask_valid_range`). Rrs products are unchanged (out-of-range Rrs <= 1e-4 of values,
   on flagged pixels; Florida and Bio-GO-SHIP stay consistent). The eclipse is excluded from training,
   evaluation embeddings and matchup counts (`processing.exclude_windows`, 2024-04-08 15:30-21:30 UTC
   over the Americas; `oefm/exclusions.py`). Re-tile Florida SFREFL (raw still there), then purge:
   ```bash
   git pull     # safe while the Bio-GO-SHIP stream runs: the change only affects SFREFL
   sbatch --account=191001-366746 --export=ALL,STEPS=tiles3,PRODUCTS=pace_oci_sfrefl,FORCE=1 cluster/prep.sbatch
   python -m oefm purge-raw --products modisa_oc olcia_efr_oc olcib_efr_oc pace_oci_aop viirsj1_oc viirsj2_oc viirsn_oc --yes
   ```
   When the SFREFL job ends, paste back `grep -E "s per granule|FAILED|tiles3:" logs/oefm_prep_<id>.out | tail -12`
   (clipped should be ~0) and `du -sh data/processed/global/tiles/v3/pace_oci_sfrefl/`; then
   `python -m oefm purge-raw --products pace_oci_sfrefl` (report, then `--yes`).
Paste back all of it.

*K1e result (job 116522, 2026-11-24):* 24/24 done with the final settings, 9.4 s per granule wall
(28 workers on gpu-a100-mig7; 24 granules < 28 workers, so this is the slowest granule / 24, not
full-load throughput). Florida ~1.7 TB. Numbers in the decision log "Tiling v3".

*K2. Re-tile all Florida raw (raw kept until verified). Can start now; the K1c checks only gate
deleting raw:*
```bash
dd if=/dev/zero of=data/processed/ddtest bs=1M count=2048 && rm data/processed/ddtest && echo BYTES_OK
sbatch --account=191001-366746 --export=ALL,STEPS=tiles3 cluster/prep.sbatch
```
Resumable: if it reaches 48 h, submit the same line again (done granules are skipped). The 24 trial
granules are already done with these settings. Paste back `grep -E "s per granule|FAILED|tiles3:" logs/oefm_prep_<id>.out | tail -20`
and `du -sh data/processed/global/tiles/v3/*/` when it finishes.
Then, after K1c: `python -m oefm purge-raw` (report), and `--yes` after review, deletes the Florida
raw satellite files.

*K3. PACE BGC for Florida (download → tile → delete, ~16 GB transient):*
```bash
sbatch --account=191001-366746 --export=ALL,PRODUCTS=pace_oci_bgc cluster/inventory.sbatch
sbatch --account=191001-366746 --export=ALL,PRODUCTS=pace_oci_bgc cluster/stream.sbatch
```

*K4. Bio-GO-SHIP via download-tile-delete (replaces J3).* The manifest already lists every product
(incl. SFREFL); add BGC, then stream. The 101 GB already downloaded is tiled and deleted first.
```bash
# 2026-11-26: start with the seven products whose tiling is confirmed (SFREFL waits for K1c.4, BGC for K3).
# Only one manifest-writing job at a time: squeue -u $USER first.
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/biogoship.yaml,OEFM_DATA_ROOT=$PWD/data_biogoship,CHAIN=5,PRODUCTS="modisa_oc viirsn_oc viirsj1_oc viirsj2_oc olcia_efr_oc olcib_efr_oc pace_oci_aop" cluster/stream.sbatch
# later, after K1c.4 / K3 and once the first chain has finished:
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/biogoship.yaml,OEFM_DATA_ROOT=$PWD/data_biogoship,PRODUCTS=pace_oci_bgc cluster/inventory.sbatch
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/biogoship.yaml,OEFM_DATA_ROOT=$PWD/data_biogoship,CHAIN=5,PRODUCTS="pace_oci_sfrefl pace_oci_bgc" cluster/stream.sbatch
```

*K4b. Re-export the Bio-GO-SHIP index (2026-12-07; stream 118784 OOM-killed in the export).* Downloads
and tiles are complete for the seven products; only the overpass parquet (and the status print) is missing.
Cancel any follow-on stream job of the chain first (it would just re-export), then run offline:
```bash
squeue -u $USER                       # scancel <id> any queued oefm_stream follow-on
git pull
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/biogoship.yaml,OEFM_DATA_ROOT=$PWD/data_biogoship,STEPS="index3 status" cluster/prep.sbatch
```
Paste back `grep -E "index v3|removed|done|failed|verified|tiled" logs/oefm_prep_<id>.out | tail -40`.

---

## Bio-GO-SHIP diagnosis (D1-D4, 2026-12-14) ▶️ (D1 120395 ✅, D2 120396 ✅, D3 120397 ✅ 2018+, D4 ✅; all-tile rerun + D5 in 120428): why E1 is below Granite there

Your review of RESULTS (2026-12-14), three explanations, tested on the probe side first (no training):
1. Temperature: Granite's input has an SST channel (OSTIA; biogoship_granite_kegg FIGURES.md: SST is
   recoverable from its embedding), our encoder is optical only. Granite + in-situ T = Granite (13.80 vs
   13.99); T closes ~60 % of the j5 - Granite gap (7.82 -> 11.66 vs 13.99, causal all KOs).
2. Domain / normalisation: s(lambda), m, sd are fitted per run on its training observations (normstats),
   so v3 uses Florida statistics and j5 Florida + corridor statistics. D4 shows where Bio-GO-SHIP inputs
   sit under each.
3. The protocol keeps 32 of 64 PCs; E1 has 512 dimensions (effective rank ~120): pcs 0 helps (j5 7.82 ->
   9.35). Granite also has 512 dimensions, so pcs 0 is applied to it too.

What `--steps diagnose` scores (`biogoship_diagnose.csv`), on one common set of paired tiles per window:
Granite, raw, v3 and j5 E1 (and e1r2 = 5 x 5 cells, e1r5 = 11 x 11 cells ~ 13 km, Granite's tile is
12.6 km), each at 32 PCs and pcs 0, alone, + in-situ temperature and + MUR SST (both as the Granite
project's cubic spline); temperature and SST alone. Reading: if j5 pcs 0 + SST with wider pooling reaches
Granite, the encoder is fine and the gap was protocol + temperature; if not, the domain (T1 / T2) or an SST
input view is next.

```bash
git pull
# D1. embeddings with wider pooling (1g slice; PACE visible only)
e=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 j5_A_s1",TAG=j5pool,EXTRA="--batch 4 --pool-radii 1 2 5 --paces visible" cluster/biogoship_embed.sbatch)
# D2. MUR SST at every benchmark sample (CPU; global MUR files in data/raw/mur_sst)
s=$(sbatch --parsable --account=191001-366746 cluster/biogoship_sst.sbatch)
# D3. score (CPU) once both are done
sbatch --account=191001-366746 --gres=none --dependency=afterok:$e:$s --export=ALL,TAG=j5pool,STEPS="diagnose" cluster/biogoship_bench.sbatch
echo "D1 $e  D2 $s"
# D4. input normalisation check (login node, seconds; uses the J5 embeddings already on disk)
/scratch/ptolemy/users/hmp278/envs/oefm/bin/python scripts/input_zscores.py \
  --emb bgs=data_biogoship/runs/eval_j5/embeddings_causal_visible.npz florida=data/runs/eval_stage2_j5/embeddings_causal_visible.npz \
  --stats v3=data/processed/global/tiles/v3/train_stats/pilot_florida_gulf j5=data/processed/global/tiles/v3/train_stats/j5_florida_biogoship \
  --out data_biogoship/runs/eval_j5/input_zscores.csv
```
(D4: if a stats path is missing, `grep stats_dir data/runs/v3_A_s1/config.json data/runs/j5_A_s1/config.json`
gives each run's directory; it holds normstats.json.)

Paste back: the D2 log (SST coverage by year), the end of the D3 log (the diagnose table and the SST vs
in-situ line), the D4 output. Copy back `data_biogoship/runs/eval_j5pool/biogoship_diagnose.csv` and
`data_biogoship/runs/eval_j5/input_zscores.csv` to `eval_results/biogoship_diag/`.
Notes: MUR covers 2017-11-03 to 2026-11-11 (3,290 days); D2 found no SST for the 389 points from 2011-2017,
so those cruises drop out of the common tiles and every D3 row is on 2018+ tiles. Pooling is clipped at the 38.4 km tile edge.

## Physics data for masked channels: wind, sea level, MLD on the corridors (2027-01-01) ▶️ to run

Your decision (2027-01-01): prepare wind, sea level and MLD now; masked-physics runs on the best of RP / RH later
(order wind -> sea level -> MLD; keep sea level for the open ocean). On disk: CCMP wind global from 2017-11; CMEMS sea
level and GLORYS MLD only for Florida. The cube needs every corridor region and window (with the 90-day lead) from
2011-06 on. scripts/physics_fetch.py (new; resumable, no manifest, so it runs beside anything):
- `cmems --product cmems_sealevel | glorys_mld`: Copernicus Marine subsets per (month, 20 x 20 degree block touched by
  an active region box + 1 degree), reprocessed dataset first, then interim / near-real-time. ~1,665 requests each
  (planned locally), ~20 GB sea level (adt, sla, ugos, vgos), ~12 GB MLD as float32. -> data/raw/<product>_extra
- `ccmp`: global daily CCMP files for the physics days before 2017-11 (~35 MB each) -> data/raw/ccmp_wind_extra
Then the cube (config/j5m_florida_biogoship_phys.yaml: sst, sst_error, wind u / v / speed, adt, sla, geo u / v,
mld; SST stays variable 0) is built from the raw files once all three finish. Nothing trains on it yet.

```bash
git pull
A=191001-366746
S="--account=$A --partition=service --cpus-per-task=2 --mem=8G --time=48:00:00 --output=logs/%x_%j.out"
F="source cluster/env.sh; export OEFM_CONFIG=config/j5m_florida_biogoship_phys.yaml"
sl=$(sbatch --parsable $S --job-name=oefm_fetch_sl --wrap "$F; python scripts/physics_fetch.py cmems --product cmems_sealevel --dry-run && python scripts/physics_fetch.py cmems --product cmems_sealevel; du -sh data/raw/cmems_sealevel_extra")
ml=$(sbatch --parsable $S --job-name=oefm_fetch_mld --wrap "$F; python scripts/physics_fetch.py cmems --product glorys_mld --dry-run && python scripts/physics_fetch.py cmems --product glorys_mld; du -sh data/raw/glorys_mld_extra")
cw=$(sbatch --parsable $S --job-name=oefm_fetch_ccmp --wrap "$F; python scripts/physics_fetch.py ccmp --dry-run && python scripts/physics_fetch.py ccmp; du -sh data/raw/ccmp_wind_extra")
# the cube, after all three (CPU; few workers: each holds one global MUR day, ~5 GB)
pc=$(RAW_PRODUCTS="mur_sst ccmp_wind cmems_sealevel glorys_mld" sbatch --parsable --account=$A --gres=none --dependency=afterok:$sl:$ml:$cw \
  --export=ALL,OEFM_CONFIG=config/j5m_florida_biogoship_phys.yaml,STEPS=physics,WORKERS=6 cluster/prep.sbatch)
echo "fetch sea level $sl  MLD $ml  CCMP $cw  cube $pc"
```
Paste back: the echo line; after ~10 min `head -20 logs/oefm_fetch_sl_<sl>.out logs/oefm_fetch_mld_<ml>.out
logs/oefm_fetch_ccmp_<cw>.out` (the datasets found with their date ranges, the request counts, "to download by year").
Things to watch: a dataset line "not usable" (catalogue ID changed; MLD's interim ID is a guess and may be skipped),
"month-days not covered", and repeated "failed" lines (credentials or quota). If a job hits 48 h, resubmit the same
line (finished files are skipped); the cube job then needs a new dependency. When the cube is built: `tail -15
logs/oefm_prep_<pc>.out` (days with data per variable).

## Next trainings RP + RH, extra bootstraps, bring-back for J5p and T (2027-01-01) ▶️ submitted: prereg boots R 121149, J5p 121150, T 121151; SST diag 121152; smoke 121153; RP 121154; RH 121155

Submitted 2027-01-01 (block below): J5p BGS embed 121128, bench + diagnose 121129-121133, bootstrap 121134, Florida embed
121135, probes 121136, G-fair 121137. T BGS embed 121138, bench + diagnose 121139-121144, bootstrap 121145, Florida embed
121146, probes 121147, G-fair 121148 (all wait for T 121122).

**Why these two runs.** R showed that SST helps when it is a *masked channel the model must reconstruct from E1*
(Florida eDNA 0.330 = best; J5bT, with SST only as an input, 0.312). Reconstruction forces temperature into E1, where
the probe can use it (R rank 139.8 vs J5bT 76.9). Before R, physics was only ever an input (P: 13 variables, Florida;
J5T / J5bT / S3: SST) or only a target (N: PISCES nutrients; T: SST).
- **RP = j5pr_A_s1**: R's recipe on J5p's data (Florida + exactly j5b's corridor observations, 50/50). The global
  direction: does R keep Florida = S3 and Bio-GO-SHIP >= Granite when Florida is in training? Compare with R (cost of
  Florida on Bio-GO-SHIP) and J5p (gain from SST reconstruction on the combined data).
- **RH = j5brh_A_s1**: R + thermal-history targets (stage2.phys_recon_summaries = anchor, mean30, mean90, trend30 of SST
  per hidden coarse cell; new code, tests/test_phys_recon.py). R's anchor-day SST is reconstructed almost perfectly
  (phys_rec 0.009-0.050), so the task is easy; history targets make E1 carry the last 1-3 months of temperature,
  which drives community composition. One change vs R.
**Pre-registered Bio-GO-SHIP probes (decided 2027-01-01, before RP / RH / T / J5p results):** main = plain E1, all
dimensions, no SST feature (`<run>_e1_pcs0_causal`; R 15.12, Granite 14.55, j5b 11.72); secondary = E1 all dimensions +
unpenalised SST spline (`<run>_e1_pcs0+SSTw100_causal_w100`; R 13.40, Granite 13.97, j5b 16.49). Every model is
bootstrapped against Granite and j5b under both; no per-model best probe is reported as a headline any more.
**RH settings are provisional:** the SST diagnostic (`sd`) decides whether RH also gets a harder SST task (more
whole-sequence SST dropout, or more hidden cells) before it starts; RH is pending until ~Jan 3, so it can be
cancelled and resubmitted without losing queue time.
Both on the cache (~30 h each expected). Queue: T (121122, running) -> RP -> RH; the smoke test (CPU) checks both first.

```bash
git pull
A=191001-366746; B="--account=$A --gres=none"; G=/scratch/ptolemy/users/hmp278/envs/oefm_gpu
PHYS=$PWD/data/processed/global/tiles/v3/physics/j5t_florida_biogoship_sst/physics_daily.zarr
TC=$PWD/data/processed/global/tiles/v3/train_cache/j5p
# 1. pre-registered probes (2027-01-01), bootstrapped for every model against Granite and j5b:
#    main = plain E1, all dimensions (pcs 0, no SST feature); secondary = E1 all dimensions + unpenalised SST spline (w 100)
pre() {  # $1 = run name -> the four pre-registered pairs
  for q in "pcs0_causal" "pcs0+SSTw100_causal_w100"; do
    printf -- ' --pair %s' "$1_e1_${q}~granite_${q}"
    [ "$1" != j5b_A_s1 ] && printf -- ' --pair %s' "$1_e1_${q}~j5b_A_s1_e1_${q}"
  done; }
BOOT="$B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --job-name=oefm_bgs_boot --output=logs/%x_%j.out"
rb=$(sbatch --parsable $BOOT --wrap "source cluster/env.sh && python scripts/bgs_boot.py $(pre j5br_A_s1) $(pre j5bt_A_s1) $(pre j5b_A_s1) --out data_biogoship/reports/bgs_boot_prereg_j5br.csv")
pb=$(sbatch --parsable $BOOT --dependency=afterok:121129:121130:121131:121132:121133 \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $(pre j5p_A_s1) $(pre j5_A_s1) --out data_biogoship/reports/bgs_boot_prereg_j5p.csv")
tb=$(sbatch --parsable $BOOT --dependency=afterok:121139:121140:121141:121142:121143:121144 \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $(pre j5btg_A_s1) $(pre j5br_A_s1) --out data_biogoship/reports/bgs_boot_prereg_j5btg.csv")
# 1b. SST task difficulty for R (CPU, ~1-3 h): SST input present (half the cells hidden) vs dropped, train vs held-out tiles
sd=$(sbatch --parsable $B --partition=gpu-a100-mig7 --cpus-per-task=32 --mem=160G --time=48:00:00 --job-name=oefm_sst_diag --output=logs/%x_%j.out \
  --wrap "export OEFM_ENV=$G OEFM_TILE_CACHE=$TC OEFM_PHYSICS_PATH=$PHYS OEFM_CONFIG=config/j5p_florida_biogoship.yaml; source cluster/env.sh; \
  python scripts/phys_recon_diag.py --runs j5br_A_s1 --splits train test_geo --batches 25 --batch 8 --threads 32 --out data/runs/phys_recon_diag_r.csv")
# 2. smoke test (CPU): 3 steps of RP and RH, on the cache
SM="python -m oefm.model.train --arm A --benchmark 3 --override data.tile_store=v3 optim.per_gpu_batch=2 optim.effective_batch=2 data.num_workers=2 stage2.physics=true stage2.phys_recon=true stage2.physics_dropout=0.5 stage2.phys_recon_calib_steps=2"
s=$(sbatch --parsable $B --partition=gpu-a100-mig7 --cpus-per-task=16 --mem=96G --time=48:00:00 --job-name=oefm_smoke --output=logs/%x_%j.out --wrap "export OEFM_ENV=$G OEFM_TILE_CACHE=$TC OEFM_PHYSICS_PATH=$PHYS; source cluster/env.sh; set -e; \
  OEFM_CONFIG=config/j5p_florida_biogoship.yaml $SM --name smoke_rp; \
  OEFM_CONFIG=config/j5b_biogoship_only.yaml $SM 'stage2.phys_recon_summaries=[anchor,mean30,mean90,trend30]' --name smoke_rh; echo SMOKE OK")
# 3. trainings (full GPU, one at a time): RP after T, RH after RP. OVERRIDES goes in the environment (commas)
rp=$(OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.phys_recon=true stage2.physics_dropout=0.5" \
  sbatch --parsable --account=$A --dependency=afterok:$s,afterany:121122 \
  --export=ALL,OEFM_TILE_CACHE=$TC,OEFM_CONFIG=config/j5p_florida_biogoship.yaml,OEFM_PHYSICS_PATH=$PHYS,ARM=A,NAME=j5pr_A_s1,CHAIN=1 cluster/train.sbatch)
rh=$(OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.phys_recon=true stage2.physics_dropout=0.5 stage2.phys_recon_summaries=[anchor,mean30,mean90,trend30]" \
  sbatch --parsable --account=$A --dependency=afterok:$s,afterany:$rp \
  --export=ALL,OEFM_TILE_CACHE=$TC,OEFM_CONFIG=config/j5b_biogoship_only.yaml,OEFM_PHYSICS_PATH=$PHYS,ARM=A,NAME=j5brh_A_s1,CHAIN=1 cluster/train.sbatch)
echo "prereg boots R $rb J5p $pb T $tb  SST diag $sd  smoke $s  RP $rp  RH $rh"; squeue -u $USER
```
Paste back: the echo line; `tail -4 logs/oefm_smoke_<s>.out` (expect SMOKE OK; look for the "tile cache ... cached" and
"physics reconstruction weight calibrated" lines with `grep -E "tile cache|calibrated" logs/oefm_smoke_<s>.out`). If the
smoke test fails, RP and RH stay PD (cancel and wait for the fix; T is unaffected).

**Bring back J5p** (when 121128-121137 and the bootstraps `rb`, `pb` are done):
```bash
X=data_biogoship/processed/regional/eval/benchmark_export
tar czf bring_back_j5p.tgz --ignore-failed-read logs/oefm_bgs_embed_121128.out logs/oefm_bgs_bench_1211{29,30,31,32,33}.out \
  logs/oefm_bgs_boot_121134.out logs/oefm_bgs_boot_121149.out logs/oefm_bgs_boot_121150.out logs/oefm_sst_diag_121152.out data/runs/phys_recon_diag_r.csv logs/oefm_eval_12113{5,6}.out logs/oefm_granite_fair_121137.out \
  logs/oefm_train_120980.out data_biogoship/runs/eval_j5p/biogoship_*.csv data_biogoship/runs/eval_j5p/qc_*.npz \
  data_biogoship/reports/bgs_boot_j5p.csv data_biogoship/reports/bgs_boot_prereg_j5br.csv data_biogoship/reports/bgs_boot_prereg_j5p.csv data/runs/eval_stage2_j5p/*.csv \
  data/runs/granite_fair_stage2_j5p_tc/*.csv data/runs/j5p_A_s1/train_config.json $X/eval_*/per_cruise.csv $X/eval_*/partition.csv
```
**Bring back T** (when 121138-121148 and `tb` are done; T may have a follow-on train log if it ran past 48 h):
```bash
X=data_biogoship/processed/regional/eval/benchmark_export
tar czf bring_back_j5btg.tgz --ignore-failed-read logs/oefm_bgs_embed_121138.out logs/oefm_bgs_bench_1211{39,40,41,42,43,44}.out \
  logs/oefm_bgs_boot_121145.out logs/oefm_bgs_boot_121151.out logs/oefm_eval_1211{46,47}.out logs/oefm_granite_fair_121148.out \
  logs/oefm_train_121122.out data_biogoship/runs/eval_j5btg/biogoship_*.csv data_biogoship/runs/eval_j5btg/qc_*.npz \
  data_biogoship/reports/bgs_boot_j5btg.csv data_biogoship/reports/bgs_boot_prereg_j5btg.csv data/runs/eval_stage2_j5btg/*.csv \
  data/runs/granite_fair_stage2_j5btg_tc/*.csv data/runs/j5btg_A_s1/train_config.json $X/eval_*/per_cruise.csv $X/eval_*/partition.csv
```
(IDs filled in: rb 121149, pb 121150, tb 121151, sd 121152.) Check a job's state first with `sacct -j <id> -X -o JobID,State`.

## J5p evaluation (now) + T evaluation (queued after T 121122) (2027-01-01) ▶️ submitted: J5p 121128-121137, T 121138-121148 (see the section above for bring-back)

R's evaluation is back (RESULTS.md, "R (j5br_A_s1) evaluation"): Florida eDNA 0.330 = S3 (best; R - J5bT +0.011 to +0.028,
R - j5b +0.038 to +0.048); Bio-GO-SHIP best probe is E1 alone 15.13 (J5bT 15.10, Granite 14.81, j5b 16.49), while j5b's
best probe (SST w 100) drops R to 13.40. The block below therefore also bootstraps R's E1-alone probe (job rb), and T's.
J5p trained 45.12 h (no cache), 23.68 seq/s, wait 21.2 %, rank 101.37.

J5p (120980) finished; T runs as 121122 on the cache (OLCI .bin deleted, T resubmitted 2026-12-31). Same tests as R.
- **J5p** (tag j5p; runs J5 j5_A_s1, j5b j5b_A_s1, J5p j5p_A_s1). Key: J5p vs j5b on Bio-GO-SHIP = the cost of adding
  Florida with exactly j5b's corridor observations and statistics; J5p vs J5 on Florida = does dropping the Gulf pilot
  observations from the corridor domain cost Florida? No SST in these runs, so no nophys views.
- **T** (tag j5btg; runs j5b, J5bT, R, T): waits for 121122 (afterok: if T times out and chains, these are cancelled
  and I'll re-issue them). Key: T vs j5b (does SST as a target only help without the input cost?), T vs R, T vs J5bT,
  T vs Granite, T@nophys vs j5b.

```bash
git pull
A=191001-366746; B="--account=$A --gres=none"
tail -25 logs/oefm_train_120980.out
# ---------- J5p ----------
e=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5_A_s1 j5b_A_s1 j5p_A_s1",TAG=j5p,EXTRA="--batch 4 --pool-radii 1 5 --paces visible modis" cluster/biogoship_embed.sbatch)
ids=$(sbatch --parsable $B --dependency=afterok:$e --export=ALL,TAG=j5p,STEPS="paired split extended report diagnose" cluster/biogoship_bench.sbatch)
for X in "--windows causal --diag-sst-weight 10" "--windows causal --diag-sst-weight 100" "--diag-years 2018 -" "--diag-pace modis"; do
  ids="$ids:$(sbatch --parsable $B --dependency=afterok:$e --export=ALL,TAG=j5p,STEPS="diagnose",EXTRA="$X" cluster/biogoship_bench.sbatch)"
done
P=""
for p in "j5p_A_s1_e1_pcs0+SSTw100_causal_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5p_A_s1_e1_pcs0+SSTw100_causal_w100~j5_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5p_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5p_A_s1_e1+SST_causal~j5b_A_s1_e1+SST_causal" "j5p_A_s1_e1+SST_causal~j5_A_s1_e1+SST_causal" \
         "j5p_A_s1_e1+SST_causal~granite+SST_causal" "j5p_A_s1_e1_pcs0_causal~j5b_A_s1_e1_pcs0_causal"; do P="$P --pair $p"; done
pb=$(sbatch --parsable $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --dependency=afterok:$ids \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot_j5p.csv")
f=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5_A_s1 j5b_A_s1 j5p_A_s1",TAG=stage2_j5p,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --pace visible drop --steps embed" cluster/evaluate.sbatch)
fp=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$f \
  --export=ALL,RUNS="j5_A_s1 j5b_A_s1 j5p_A_s1",TAG=stage2_j5p,EXTRA="--windows causal retro retro1 retro3 seasonal --steps probes robust --robust rotate bootstrap spatial --extra-features data/eval_external/physics_v3.npz --concat j5_A_s1/e1+physics/all j5b_A_s1/e1+physics/all j5p_A_s1/e1+physics/all" cluster/evaluate.sbatch)
fg=$(sbatch --parsable --account=$A --dependency=afterok:$f \
  --export=ALL,EMB=stage2_j5p,SUFFIX=_tc,EXTRA="--sets j5_A_s1/e1 j5b_A_s1/e1 j5p_A_s1/e1 --extras temperature --pairs j5p_A_s1/e1@causal~j5_A_s1/e1@causal j5p_A_s1/e1@causal~j5b_A_s1/e1@causal" cluster/granite_fair.sbatch)
# R's best probe is E1 alone (no SST feature); bootstrap it against the best of j5b / J5bT / Granite (CPU, now)
P=""
for p in "j5br_A_s1_e1_causal~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" "j5br_A_s1_e1_causal~granite_pcs0+SSTw10_causal_w10" \
         "j5br_A_s1_e1_causal~j5bt_A_s1_e1_pcs0+SSTw100_causal_w100" "j5br_A_s1_e1_causal~granite_causal" \
         "j5br_A_s1_e1_pcs0_causal_modis~granite_pcs0_causal_modis" "j5br_A_s1_e1_causal_2018-~j5b_A_s1_e1+SST_causal_2018-"; do P="$P --pair $p"; done
rb=$(sbatch --parsable $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot_j5br_best.csv")
echo "R best-probe bootstrap $rb"
echo "J5p: BGS embed $e  bench+diag $ids  boot $pb  |  Florida embed $f  probes $fp  G-fair $fg"
# ---------- T (after 121122) ----------
R4="j5b_A_s1 j5bt_A_s1 j5br_A_s1 j5btg_A_s1"
te=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 --dependency=afterok:121122 \
  --export=ALL,RUNS="$R4",TAG=j5btg,EXTRA="--batch 4 --pool-radii 1 5 --paces visible nophys modis" cluster/biogoship_embed.sbatch)
tids=$(sbatch --parsable $B --dependency=afterok:$te --export=ALL,TAG=j5btg,STEPS="paired split extended report diagnose" cluster/biogoship_bench.sbatch)
for X in "--windows causal --diag-sst-weight 10" "--windows causal --diag-sst-weight 100" \
         "--windows causal --diag-sst-weight 100 --diag-pace nophys" "--diag-years 2018 -" "--diag-pace modis"; do
  tids="$tids:$(sbatch --parsable $B --dependency=afterok:$te --export=ALL,TAG=j5btg,STEPS="diagnose",EXTRA="$X" cluster/biogoship_bench.sbatch)"
done
P=""
for p in "j5btg_A_s1_e1_pcs0+SSTw100_causal_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5btg_A_s1_e1_pcs0+SSTw100_causal_w100~j5br_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5btg_A_s1_e1_pcs0+SSTw100_causal_w100~j5bt_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5btg_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5btg_A_s1_e1_pcs0+SSTw100_causal_nophys_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5btg_A_s1_e1+SST_causal~j5b_A_s1_e1+SST_causal" "j5btg_A_s1_e1+SST_causal~granite+SST_causal" \
         "j5btg_A_s1_e1_pcs0_causal~j5b_A_s1_e1_pcs0_causal" \
         "j5btg_A_s1_e1_causal~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" "j5btg_A_s1_e1_causal~granite_pcs0+SSTw10_causal_w10" \
         "j5btg_A_s1_e1_causal~j5br_A_s1_e1_causal"; do P="$P --pair $p"; done
tb=$(sbatch --parsable $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --dependency=afterok:$tids \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot_j5btg.csv")
tf=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 --dependency=afterok:121122 \
  --export=ALL,RUNS="$R4",TAG=stage2_j5btg,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --pace visible drop nophys --steps embed" cluster/evaluate.sbatch)
tp=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$tf \
  --export=ALL,RUNS="$R4",TAG=stage2_j5btg,EXTRA="--windows causal retro retro1 retro3 seasonal --steps probes robust --robust rotate bootstrap spatial --with-paces nophys --extra-features data/eval_external/physics_v3.npz --concat j5b_A_s1/e1+physics/all j5bt_A_s1/e1+physics/all j5br_A_s1/e1+physics/all j5btg_A_s1/e1+physics/all" cluster/evaluate.sbatch)
tg=$(sbatch --parsable --account=$A --dependency=afterok:$tf \
  --export=ALL,EMB=stage2_j5btg,SUFFIX=_tc,EXTRA="--sets j5b_A_s1/e1 j5bt_A_s1/e1 j5br_A_s1/e1 j5btg_A_s1/e1 j5btg_A_s1/e1:nophys --extras temperature --pairs j5btg_A_s1/e1@causal~j5b_A_s1/e1@causal j5btg_A_s1/e1@causal~j5br_A_s1/e1@causal j5btg_A_s1/e1:nophys@causal~j5b_A_s1/e1@causal" cluster/granite_fair.sbatch)
echo "T: BGS embed $te  bench+diag $tids  boot $tb  |  Florida embed $tf  probes $tp  G-fair $tg"
squeue -u $USER
```
Paste back: the `tail -25` of J5p's log, the two echo lines. When T starts embedding, check its physics line:
`python -c "import json; c=json.load(open('data/runs/j5btg_A_s1/train_config.json'))['stage2']; print(c.get('physics'), c.get('phys_recon'), c.get('physics_input'), c.get('physics_path'))"`
(expect `True True False .../physics_daily.zarr`).

Bring-back archives (same file list as R's, with the tag swapped): `bring_back_j5p.tgz` (tag j5p / stage2_j5p /
granite_fair_stage2_j5p_tc, train log 120980, data/runs/j5p_A_s1/train_config.json) and later `bring_back_j5btg.tgz`
(tag j5btg, train log 121122, j5btg_A_s1).

## Cache cleanup + T on the cache (2026-12-31) ✅ OLCI .bin deleted; T resubmitted as 121122 (running; 120970 cancelled)

**Why.** OLCI's cache files (~66 GB) are never read in training or evaluation (both read OLCI at 300 m from the
stores), so delete them. A deleted product's .bin now counts as "not cached" (read from the stores), so nothing
breaks (tests/test_tilecache.py). T (120970, PD) gets the cache only by resubmitting: Slurm fixes a job's
environment at submit time, and adding `tile_cache` to config/j5b_biogoship_only.yaml would also change every
other job that reads that config. The samples are bit-identical (C2: 0 mismatches), so T stays comparable with
R and j5b; it only waits less for data. J5p (120980, running) is not touched.

```bash
git pull
CA=data/processed/global/tiles/v3/train_cache/j5p
ls $CA/shard_000/; du -ch $CA/shard_*/olci*_f.bin | tail -1      # expect ~66G
rm $CA/shard_*/olci*_f.bin
du -sh $CA                                                         # expect ~386G
# T: same command as before + OEFM_TILE_CACHE, after J5p
scancel 120970
A=191001-366746; PHYS=$PWD/data/processed/global/tiles/v3/physics/j5t_florida_biogoship_sst/physics_daily.zarr
t=$(sbatch --parsable --account=$A --dependency=afterany:120980 \
  --export=ALL,OEFM_TILE_CACHE=$PWD/$CA,OEFM_CONFIG=config/j5b_biogoship_only.yaml,OEFM_PHYSICS_PATH=$PHYS,ARM=A,NAME=j5btg_A_s1,OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.phys_recon=true stage2.physics_input=false",CHAIN=1 cluster/train.sbatch)
echo "T $t"; squeue -u $USER
```
Paste back: the two `du` lines and the echo line. When T starts, `grep "tile cache" logs/oefm_train_<T>.out`
should report nearly all of T's observations cached except OLCI (~17 %).

## R (j5br_A_s1) evaluation + loader rerun with the cache actually on (2026-12-30) ✅ brought back and analysed (RESULTS.md): BGS embed 121079, bench 121080, diagnose 121081-121085, boot 121086, Florida 121087 / 121088, G-fair 121089; L1 121090 ✅ (cache 2.5x: 14.0-14.7 vs 5.7-5.8 seq/s per loader)

R (120967) finished: 30,000 steps in 31.73 h, 33.69 sequences/s, loader wait 8.8 %, effective rank E1 139.75 (j5b 93.4,
J5bT 76.9); SST reconstruction phys_rec 0.009-0.050 (z units) over the last 8 records. Same tests as J5bT: Bio-GO-SHIP
embed of j5b, J5bT and R (with SST, without = nophys, MODIS-only), bench + diagnose variants, cruise bootstrap; Florida
embed / probes / robust and G-fair. Key comparisons: R vs j5b (does SST as a masked channel cost Bio-GO-SHIP like
J5bT's input did, -1.39?), R vs J5bT, R vs Granite, R@nophys vs j5b.

Loader: D showed the cache was never used in training-style loading. TrainData reads OLCI at 300 m
(include_300m=True), and the cache skipped every product in that case; fixed (only OLCI now comes from the stores,
~17 % of observations). D's numbers are therefore all store reads: one loader alone scales 2.0 / 3.8 / 7.3 / 9.9 / 15.4
sequences/s at 1 / 2 / 4 / 8 / 16 workers, 1 thread per process adds ~10-15 % (11.5 at 8, 16.7 at 16), the
no-transfer test 11.8 (main process not the cap), 4 loaders at once ~8 each. L1 below repeats C2's on / off test.

```bash
git pull
A=191001-366746; B="--account=$A --gres=none"
python -c "import json; c=json.load(open('data/runs/j5br_A_s1/train_config.json'))['stage2']; print(c.get('physics'), c.get('phys_recon'), c.get('n_physics_vars'), c.get('physics_path'))"
# Bio-GO-SHIP: embed (1g), then scoring (CPU)
e=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5b_A_s1 j5bt_A_s1 j5br_A_s1",TAG=j5br,EXTRA="--batch 4 --pool-radii 1 5 --paces visible nophys modis" cluster/biogoship_embed.sbatch)
d0=$(sbatch --parsable $B --dependency=afterok:$e --export=ALL,TAG=j5br,STEPS="paired split extended report diagnose" cluster/biogoship_bench.sbatch)
ids=$d0
for X in "--windows causal --diag-sst-weight 10" "--windows causal --diag-sst-weight 100" \
         "--windows causal --diag-sst-weight 100 --diag-pace nophys" "--diag-years 2018 -" "--diag-pace modis"; do
  ids="$ids:$(sbatch --parsable $B --dependency=afterok:$e --export=ALL,TAG=j5br,STEPS="diagnose",EXTRA="$X" cluster/biogoship_bench.sbatch)"
done
P=""
for p in "j5br_A_s1_e1_pcs0+SSTw100_causal_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5br_A_s1_e1_pcs0+SSTw100_causal_w100~j5bt_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5br_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5br_A_s1_e1r5_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5br_A_s1_e1_pcs0+SSTw100_causal_nophys_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5br_A_s1_e1+SST_causal~j5b_A_s1_e1+SST_causal" "j5br_A_s1_e1+SST_causal~granite+SST_causal" \
         "j5br_A_s1_e1_pcs0_causal~j5b_A_s1_e1_pcs0_causal"; do P="$P --pair $p"; done
sbatch $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --dependency=afterok:$ids \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot_j5br.csv"
# Florida: embed (1g), then probes / robust (CPU) and G-fair (CPU)
f=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5b_A_s1 j5bt_A_s1 j5br_A_s1",TAG=stage2_j5br,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --pace visible drop nophys --steps embed" cluster/evaluate.sbatch)
sbatch --account=$A --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$f \
  --export=ALL,RUNS="j5b_A_s1 j5bt_A_s1 j5br_A_s1",TAG=stage2_j5br,EXTRA="--windows causal retro retro1 retro3 seasonal --steps probes robust --robust rotate bootstrap spatial --with-paces nophys --extra-features data/eval_external/physics_v3.npz --concat j5b_A_s1/e1+physics/all j5bt_A_s1/e1+physics/all j5br_A_s1/e1+physics/all" cluster/evaluate.sbatch
sbatch --account=$A --dependency=afterok:$f \
  --export=ALL,EMB=stage2_j5br,SUFFIX=_tc,EXTRA="--sets j5b_A_s1/e1 j5bt_A_s1/e1 j5br_A_s1/e1 j5br_A_s1/e1:nophys --extras temperature --pairs j5br_A_s1/e1@causal~j5b_A_s1/e1@causal j5br_A_s1/e1@causal~j5bt_A_s1/e1@causal j5br_A_s1/e1:nophys@causal~j5b_A_s1/e1@causal" cluster/granite_fair.sbatch
# L1. loader with the cache really on: 4 loaders x 8 workers, cache on / off, 1 thread per process (CPU, ~20 min)
l1=$(sbatch --parsable $B --partition=gpu-a100-mig7 --cpus-per-task=32 --mem=192G --time=48:00:00 --job-name=oefm_loader_cache2 --output=logs/%x_%j.out --wrap '
export OEFM_ENV=/scratch/ptolemy/users/hmp278/envs/oefm_gpu OEFM_CONFIG=config/j5p_florida_biogoship.yaml OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; source cluster/env.sh
TC=data/processed/global/tiles/v3/train_cache/j5p
for CACHE in on off; do
  if [ $CACHE = on ]; then export OEFM_TILE_CACHE=$TC; else unset OEFM_TILE_CACHE; fi
  for r in 0 1 2 3; do
    python scripts/loader_profile.py --override data.tile_store=v3 --throughput-only --domain mixed --workers 8 \
      --batches 30 --seed $((4000 + r)) --out data/runs/loader_cache2_${CACHE}_r${r}.csv 2>/dev/null | sed "s/^/cache $CACHE: /" | grep DataLoader &
  done
  wait
done')
echo "BGS embed $e  bench $d0  Florida embed $f  L1 $l1"
squeue -u $USER
```
Paste back: the physics line (expect `True True 2 .../j5t_florida_biogoship_sst/physics_daily.zarr`), the echo line,
when L1 is done `cat logs/oefm_loader_cache2_<id>.out` (8 lines). Bring-back archive
when the evaluation jobs finish:
```bash
B=data_biogoship/processed/regional/eval/benchmark_export
tar czf bring_back_j5br.tgz logs/oefm_bgs_bench_<ids>.out logs/oefm_bgs_embed_<e>.out logs/oefm_eval_<ids>.out \
  logs/oefm_bgs_boot_<id>.out logs/oefm_granite_fair_<id>.out logs/oefm_train_120967.out \
  data_biogoship/runs/eval_j5br/biogoship_*.csv data_biogoship/runs/eval_j5br/qc_*.npz data_biogoship/reports/bgs_boot_j5br.csv \
  data/runs/eval_stage2_j5br/*.csv data/runs/granite_fair_stage2_j5br_tc/*.csv data/runs/j5br_A_s1/train_config.json \
  $B/eval_*/per_cruise.csv $B/eval_*/partition.csv
```

## Loader diagnosis D: what caps a loader at ~8.5 sequences/s? (2026-12-29) ✅ 121070: the cache was never used (include_300m bypass bug, fixed)

Cache test (C1 120994 ✅, C2 121069 ✅): 64 shards, 7,250,344 observations (all of J5p's split 'all'), 451.9 GB
(du 422G), 7.6-9.1 min per shard; 1,995 observations bit-identical (0 mismatches); a read takes 1.22 ms from the
cache vs 72.64 ms from the stores. **But 4 concurrent loaders still give 8.2-8.8 sequences/s each with the cache
(8.3-8.9 without)**. So the cap was never the file reads: at 1.2 ms x 16 observations a worker should make well over
10 sequences/s, yet each gets ~1. Every earlier result fits a per-loader cap (8.4 / 8.0 / 7.8 at 8 / 12 / 16 workers;
same with 96 CPUs). Suspects: the loader's main process (receiving ~100 shared-memory tensors per batch), or
CPU-thread oversubscription in the workers (numpy / BLAS / torch threads, none are limited anywhere). One job:

```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --cpus-per-task=32 --mem=192G --time=48:00:00 \
  --job-name=oefm_loader_diag --output=logs/%x_%j.out --wrap '
export OEFM_ENV=/scratch/ptolemy/users/hmp278/envs/oefm_gpu OEFM_CONFIG=config/j5p_florida_biogoship.yaml; source cluster/env.sh
export OEFM_TILE_CACHE=data/processed/global/tiles/v3/train_cache/j5p
P="python scripts/loader_profile.py --override data.tile_store=v3 --domain mixed --batches 20"
echo "== D1 single process with the cache + one loader alone at 1-16 workers"
$P --mixed-only --n 150 --workers 1 2 4 8 16 --out data/runs/diag_d1.csv 2>/dev/null
echo "== D2 one loader, 8 workers, no transfer to the main process"
$P --throughput-only --workers 8 --light --out data/runs/diag_d2.csv 2>/dev/null | grep -e DataLoader -e CPUs
echo "== D3 one loader, 1 thread per process"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $P --throughput-only --workers 8 16 --out data/runs/diag_d3.csv 2>/dev/null | grep -e DataLoader -e CPUs
echo "== D4 4 loaders at once, 8 workers, 1 thread per process"
for r in 0 1 2 3; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $P --throughput-only --workers 8 --seed $((3000 + r)) \
    --out data/runs/diag_d4_r${r}.csv 2>/dev/null | grep DataLoader &
done
wait'
```
Paste back: the job id, then `cat logs/oefm_loader_diag_<id>.out` (about 100 lines with the cProfile table).
Reading it: D1's single-process s/seq gives the worker cost; if one loader alone scales with workers past ~8.5 the
cap comes from running 4 at once; D2 >> 8.5 = main-process transfer; D3 / D4 >> 8.5 = thread oversubscription.

## Loader fix, test: tile cache for J5p's observations (2026-12-29) ✅ C1 120994, C2 121069: exact, 60x faster reads, no throughput gain

Loader steps 2-3: 4 concurrent loaders cap at ~33 sequences/s with 32 or 96 CPUs; L1 put ~62 % of each read in
zip-directory / group / array-metadata overhead (each of the ~16 observations of a sequence sits in a different
granule store). `oefm/tilecache.py` reads each granule store once and writes every observation as one fixed-size
record in a few flat files per product; the loader then does one `pread` per observation (env
`OEFM_TILE_CACHE=<dir>`; uncached observations fall back to the stores; OLCI 300 m for evaluation bypasses it).
Records are the stored int16 codes (MODIS / VIIRS / PACE, decoded with the same expression) or OLCI's 1.2 km
floats, so samples are bit-identical (tests/test_tilecache.py; C2 re-checks on real stores). Expected size for
J5p's ~4.25 M observations: ~150-250 GB (PACE ~350 KB per observation, VIIRS ~22 KB). Nothing in the queue
uses the cache: J5p (120980) and T (120970) run unchanged unless we decide otherwise after C2.

```bash
git pull
df -h data/processed/global/tiles/v3 ; lfs quota -h -u $USER /scratch 2>/dev/null | head -4
A=191001-366746; G=/scratch/ptolemy/users/hmp278/envs/oefm_gpu
C="--account=$A --partition=gpu-a100-mig7 --gres=none --time=48:00:00"
TC=data/processed/global/tiles/v3/train_cache/j5p
# C1. build: 64 shards by granule, at most 8 at once (R is reading the same file system)
c1=$(sbatch --parsable $C --array=0-63%8 --cpus-per-task=4 --mem=64G --job-name=oefm_tcache --output=logs/%x_%A_%a.out \
  --wrap "export OEFM_ENV=$G OEFM_CONFIG=config/j5p_florida_biogoship.yaml; source cluster/env.sh; python -m oefm.tilecache build --out $TC --shards 64")
# C2. bit-for-bit check on 2,000 observations, then the step-3 throughput test with and without the cache (32 CPUs, like a rank's share)
c2=$(sbatch --parsable $C --dependency=afterok:$c1 --cpus-per-task=32 --mem=192G --job-name=oefm_tcache_test --output=logs/%x_%j.out --wrap '
export OEFM_ENV=/scratch/ptolemy/users/hmp278/envs/oefm_gpu OEFM_CONFIG=config/j5p_florida_biogoship.yaml; source cluster/env.sh; set -e
TC=data/processed/global/tiles/v3/train_cache/j5p
python -m oefm.tilecache status --cache $TC; du -sh $TC
python -m oefm.tilecache check --cache $TC --n 2000 2>&1 | grep -v RuntimeWarning | grep -v "raw_mean"
for CACHE in on off; do
  if [ $CACHE = on ]; then export OEFM_TILE_CACHE=$TC; else unset OEFM_TILE_CACHE; fi
  for r in 0 1 2 3; do
    python scripts/loader_profile.py --override data.tile_store=v3 --throughput-only --domain mixed --workers 8 \
      --batches 30 --seed $((2000 + r)) --out data/runs/loader_cache_${CACHE}_r${r}.csv 2>/dev/null | sed "s/^/cache $CACHE: /" | grep DataLoader &
  done
  wait
done'
)
echo "C1 $c1  C2 $c2"
```
Paste back: the df / quota lines and the echo line; while C1 runs, `tail -2 logs/oefm_tcache_${c1}_0.out` (progress, GB
per shard: x 64 = total; cancel with `scancel $c1` if that will not fit); when C2 is done, `cat logs/oefm_tcache_test_<id>.out`
(expect "0 mismatches", "CACHE CHECK OK", then 4 "cache on" and 4 "cache off" lines; off should repeat ~8 seq/s per loader).

## J5p replaces L and N: Florida + exactly j5b's corridor observations (2026-12-28) ✅ P1 120979 passed (0 extra corridor observations, smoke OK); J5p 120980 queued after R

The index audit (120974) found that J5's corridor domain is not j5b's: 1,728,670 of its 5,110,964 observations
(33.8 %) come from the pilot_florida_gulf index on 904 Gulf / Caribbean / western-Atlantic tiles (zone Z+15_05 alone
935,727), and they carry **47.2 % of the corridor sampling weight** (top 10 % of tiles 53.2 % of it; j5b 20.6 %).
So J5's "50/50" was ~50 % Florida + ~24 % Gulf pilot + ~26 % true corridors, and every J5-family run (J5, j5n, J5T, T3,
S3) saw a Gulf-heavy corridor sample. "Florida costs Bio-GO-SHIP" is confounded; L and N train on the same data and
inherit it. **J5p** = J5's Florida domain + only the corridor observations listed in biogoship_global (new
`training.domain_phases`), 50/50, j5b's statistics: J5p vs j5b isolates the cost of adding Florida.
(J5c was the first name; it is already the 2026-12-13 evaluation step, hence J5p.)
Loader step 3 (120975, 96 CPUs) gave the same ~33 sequences/s total as 32 CPUs: the file system is the cap, not CPU;
the loader fix waits for the global run.

Queue after this: R (120967, running) -> J5p -> T (120970). L and N are cancelled.

```bash
git pull
scancel 120968 120969
A=191001-366746; G=/scratch/ptolemy/users/hmp278/envs/oefm_gpu
C="--account=$A --partition=gpu-a100-mig7 --gres=none --time=48:00:00 --output=logs/%x_%j.out"
SM="python -m oefm.model.train --arm A --benchmark 3 --override data.tile_store=v3 optim.per_gpu_batch=2 optim.effective_batch=2 data.num_workers=2"
# P1. CPU check: the corridor domain must have 0 observations outside biogoship_global, then a 3-step smoke test
p1=$(sbatch --parsable $C --cpus-per-task=16 --mem=96G --job-name=oefm_j5p_check --wrap "export OEFM_ENV=$G OEFM_CONFIG=config/j5p_florida_biogoship.yaml; source cluster/env.sh; set -e; \
  python scripts/index_audit.py --compare-config config/j5b_biogoship_only.yaml --out data/runs/index_audit_j5p.csv | tee logs/j5p_audit.txt; \
  grep -q 'domain biogoship: .*NOT in biogoship_global: 0 (' logs/j5p_audit.txt; echo AUDIT OK; \
  $SM --name smoke_p; echo SMOKE OK")
# J5p training (4 GPUs, ~43 h) after R, only if P1 passed
j=$(sbatch --parsable --account=$A --dependency=afterok:$p1,afterany:120967 \
  --export=ALL,OEFM_CONFIG=config/j5p_florida_biogoship.yaml,ARM=A,NAME=j5p_A_s1,OVERRIDES="data.tile_store=v3",CHAIN=1 cluster/train.sbatch)
scontrol update job 120970 Dependency=afterany:$j
echo "P1 $p1  J5p $j"
squeue -u $USER
```
Paste back: the echo line and squeue; when P1 finishes, `grep -v RuntimeWarning logs/oefm_j5p_check_<id>.out | grep -v "^ *Z+"`
(expect "AUDIT OK", "SMOKE OK", ~3.38 M corridor observations, shared with j5b ~3.38 M). If P1 fails, J5p stays PD
(DependencyNeverSatisfied) and T waits on it: paste the error; to keep the GPU busy meanwhile,
`scontrol update job 120970 Dependency=afterany:120967`.

## Loader, step 3: is the cap CPU or file system? Same test with 96 CPUs (2026-12-28) ✅ 120975: same cap, file system

Step 2 (120972, 32 CPUs, while R trains on the same file system): 4 concurrent loaders give 8.4-8.9 sequences/s each
at 8 workers, 7.4-8.2 at 12, 7.8-7.9 at 16, i.e. a fixed ~32-34 sequences/s in total whatever the worker count. That
matches the training demand (28-44 / s), so it explains the 12-28 % waits, and more workers on 32 CPUs do not help.
Two candidates: CPU (4 x 8 workers already fill 32 CPUs; train.sbatch asks for 32 of the node's 128) or the file
system (~530 zip opens/s, each several small reads; R's loaders share it). Same test with 96 CPUs, 8 and 16 workers:
if the total rises clearly, the fix is cheap (train.sbatch --cpus-per-task=96 + more workers); if it stays ~33, it is
the file system and the fix is fewer reads per sequence (metadata caching now; a tile-major training cache for the
global run).

```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --cpus-per-task=96 --mem=192G --time=48:00:00 \
  --job-name=oefm_loader_conc --output=logs/%x_%j.out --wrap '
export OEFM_ENV=/scratch/ptolemy/users/hmp278/envs/oefm_gpu OEFM_CONFIG=config/j5_florida_biogoship.yaml; source cluster/env.sh
for W in 8 16; do
  for r in 0 1 2 3; do
    python scripts/loader_profile.py --override data.tile_store=v3 --throughput-only --domain mixed --workers $W \
      --batches 30 --seed $((1000 + 100 * W + r)) --out data/runs/loader_conc96_w${W}_r${r}.csv 2>/dev/null | grep DataLoader &
  done
  wait
done'
```
Paste back: the job id and `cat logs/oefm_loader_conc_<id>.out` (8 lines).

## Index audit: do J5 and j5b train on the same corridor observations? (2026-12-28) ✅ 120974 (120973 failed: no torch): no, 33.8 % extra Gulf pilot observations, 47.2 % of the corridor weight -> J5p

A1 (120964) did not support L's premise: Florida's share of the summed squared error is 0.38-0.71 at 50/50 and
0.07-0.29 at j5n's 14.5 %, not the ~95 % / 77 % expected from its ~20x variance (the trained models leave a similar or
smaller fraction of variance unexplained in Florida). But the loader profile showed J5's corridor domain with 5.11 M
observations in 6,533 tiles against j5b's 3.41 M in 6,572: J5 merges the pilot_florida_gulf and biogoship_global
indexes (deduplicated on granule x tile), j5b reads biogoship_global only. If the 1.7 M extra observations come from
the pilot (Gulf) processing on a subset of corridor tiles, J5 / j5n / J5T / T3 / S3 never trained on j5b's corridor
data, and "any Florida data costs Bio-GO-SHIP" is confounded. Login node or CPU job, a few minutes:

```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --cpus-per-task=4 --mem=64G --time=48:00:00 \
  --job-name=oefm_index_audit --output=logs/%x_%j.out --wrap "export OEFM_ENV=/scratch/ptolemy/users/hmp278/envs/oefm_gpu OEFM_CONFIG=config/j5_florida_biogoship.yaml; source cluster/env.sh; \
  python scripts/index_audit.py --compare-config config/j5b_biogoship_only.yaml"
```
Paste back: the job id, then `grep -v -e RuntimeWarning logs/oefm_index_audit_<id>.out`.
If the extra observations are real and carry much of J5's corridor sampling weight, L and N (both on J5's data) are
replaced by **J5p** (named J5c at first; J5c is the 2026-12-13 evaluation step): Florida + j5b's exact corridor observations (a per-domain phase filter), the clean test of
whether Florida itself costs Bio-GO-SHIP. L (120968) does not start before R ends (~34 h), so there is time.

## Loader, step 2: 4 loaders at once, 8 / 12 / 16 workers each (2026-12-28) ✅ 120972

L1 (120957-120959) found each sequence opens ~15.6 different granule zip files (the open-store cache never hits)
and spends its time waiting on the file system: zip directory parsing ~22 %, zarr array metadata ~23 %, group open
and attributes ~17 %, chunk data + decode ~23 %; normalisation 2-7 %, physics 0-2 %. Cold files double the cost
(corridors 0.88 s / sequence in the first profile, 0.43 s in the third on the same data). Its throughput numbers at
32 workers were inflated (all batches were already in flight; fixed: the first `workers` batches are now skipped).
Training needs ~28-44 sequences/s in total (compute-only rates of J5, S3, T3), i.e. 7-11 per rank. This measures
what one rank's loader delivers while three others read at the same time (as in training), at 8 (current), 12 and
16 workers each, on J5's data (what L and N train on). If 12-16 workers give > 2x the demand, L, N and T get
`data.num_workers` raised before they start (R, corridors only like J5bT, waited < 4 %: leave it).

```bash
git pull
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --cpus-per-task=32 --mem=128G --time=48:00:00 \
  --job-name=oefm_loader_conc --output=logs/%x_%j.out --wrap '
export OEFM_ENV=/scratch/ptolemy/users/hmp278/envs/oefm_gpu OEFM_CONFIG=config/j5_florida_biogoship.yaml; source cluster/env.sh
for W in 8 12 16; do
  for r in 0 1 2 3; do
    python scripts/loader_profile.py --override data.tile_store=v3 --throughput-only --domain mixed --workers $W \
      --batches 30 --seed $((100 * W + r)) --out data/runs/loader_conc_w${W}_r${r}.csv 2>/dev/null | grep DataLoader &
  done
  wait
done'
```
Paste back: the job id, then `cat logs/oefm_loader_conc_<id>.out` (12 lines: 4 ranks x 3 worker counts). Also: how
many CPUs the GPU nodes have (`scontrol show node ptolemy-gpu-02 | grep -o "CPUTot=[0-9]*"`), since 16 workers x 4
ranks may need more than the 32 CPUs train.sbatch asks for.

## Week plan: R (Granite-style SST on j5b), L (per-domain loss balance), N (balanced statistics), T (SST as target only) (2026-12-28) ▶️ submitted: A1 120964, S1 120965 ✅, S2 120966, R 120967, L 120968 ✖ cancelled, N 120969 ✖ cancelled (-> J5p), T 120970

Order (one full-GPU run at a time, ~34-45 h each; reorder with `scontrol update job <id> Dependency=afterany:<id>`
as results come in, never `singleton`):
1. **R = j5br_A_s1**: j5b + MUR SST as a masked, reconstructed channel (stage2.phys_recon). Per sequence a random
   25-100 % of the 4 x 4 coarse cells lose their SST input (all days) and a linear head on E1 must predict their
   anchor-day SST; in 50 % of sequences the SST input is dropped and every cell is predicted from the optics alone.
   Loss = reconstruction + 0.3 x calibrated SST MSE. Question: does Granite-style SST beat j5b and J5bT?
2. **L = j5l_A_s1**: J5's data and 50/50 mix, no SST, reconstruction loss averaged per (sensor, domain)
   (loss.balance=modality_domain) instead of per sensor. Question: is Florida's larger error (inputs spread 3-6x
   wider than the corridors in normalised units) what costs Bio-GO-SHIP? The logs then show recon per domain.
3. **N = j5nb_A_s1**: J5 with statistics fitted on equal observations per (domain, product)
   (config/j5nb_florida_biogoship.yaml; J5's own statistics are ~85 % corridor observations, so "balanced" moves
   them toward Florida: if Bio-GO-SHIP drops, statistics matter).
4. **T = j5btg_A_s1**: j5b with SST as a target only (stage2.physics_input=false): never an input, always predicted.
Later: R on whichever of L / N works.

CPU first (today, in parallel with the loader profiles): (A1) the loss audit, the cheapest test of L's reasoning:
per (sensor, domain) reconstruction error and variance of trained runs on the same masked sequences, and
Florida's share of the summed squared error at 50/50 and at j5n's 14.5 %; (S1) N's statistics; (S2) a CPU
smoke test of R, T, L and N (3 training steps each, batch 2); the GPU queue waits for it (afterok).

```bash
git pull
A=191001-366746; G=/scratch/ptolemy/users/hmp278/envs/oefm_gpu
PHYS=$PWD/data/processed/global/tiles/v3/physics/j5t_florida_biogoship_sst/physics_daily.zarr
C="--account=$A --partition=gpu-a100-mig7 --gres=none --time=48:00:00 --output=logs/%x_%j.out"
# A1. loss audit (CPU, ~1-2 h)
a1=$(sbatch --parsable $C --cpus-per-task=32 --mem=128G --job-name=oefm_loss_dom --wrap "export OEFM_ENV=$G OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml; source cluster/env.sh; \
  python scripts/loss_by_domain.py --runs j5_A_s1 j5n_A_s1 j5b_A_s1 j5t_A_s1 j5bt_A_s1 j5t_pd6_A_s1 j5_A_s1_60k --batches 20 --batch 8 --threads 32")
# S1. N's statistics (CPU, minutes)
s1=$(sbatch --parsable $C --cpus-per-task=8 --mem=32G --job-name=oefm_normstats --wrap "export OEFM_CONFIG=config/j5nb_florida_biogoship.yaml; source cluster/env.sh; python -m oefm normstats")
# S2. smoke tests (CPU): 3 steps each, batch 2, SST weight calibrated after 2 steps
SM="python -m oefm.model.train --arm A --benchmark 3 --override data.tile_store=v3 optim.per_gpu_batch=2 optim.effective_batch=2 data.num_workers=2"
s2=$(sbatch --parsable $C --cpus-per-task=16 --mem=96G --job-name=oefm_smoke --dependency=afterok:$s1 --wrap "export OEFM_ENV=$G; source cluster/env.sh; set -e; \
  OEFM_CONFIG=config/j5b_biogoship_only.yaml OEFM_PHYSICS_PATH=$PHYS $SM stage2.physics=true stage2.phys_recon=true stage2.physics_dropout=0.5 stage2.phys_recon_calib_steps=2 --name smoke_r; \
  OEFM_CONFIG=config/j5b_biogoship_only.yaml OEFM_PHYSICS_PATH=$PHYS $SM stage2.physics=true stage2.phys_recon=true stage2.physics_input=false stage2.phys_recon_calib_steps=2 --name smoke_t; \
  OEFM_CONFIG=config/j5_florida_biogoship.yaml $SM loss.balance=modality_domain --name smoke_l; \
  OEFM_CONFIG=config/j5nb_florida_biogoship.yaml $SM --name smoke_n; echo SMOKE OK")
# GPU queue (full GPU, one at a time): R -> L -> N -> T
r=$(sbatch --parsable --account=$A --dependency=afterok:$s2 \
  --export=ALL,OEFM_CONFIG=config/j5b_biogoship_only.yaml,OEFM_PHYSICS_PATH=$PHYS,ARM=A,NAME=j5br_A_s1,OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.phys_recon=true stage2.physics_dropout=0.5",CHAIN=1 cluster/train.sbatch)
l=$(sbatch --parsable --account=$A --dependency=afterany:$r \
  --export=ALL,OEFM_CONFIG=config/j5_florida_biogoship.yaml,ARM=A,NAME=j5l_A_s1,OVERRIDES="data.tile_store=v3 loss.balance=modality_domain",CHAIN=1 cluster/train.sbatch)
n=$(sbatch --parsable --account=$A --dependency=afterany:$l \
  --export=ALL,OEFM_CONFIG=config/j5nb_florida_biogoship.yaml,ARM=A,NAME=j5nb_A_s1,OVERRIDES="data.tile_store=v3",CHAIN=1 cluster/train.sbatch)
t=$(sbatch --parsable --account=$A --dependency=afterany:$n \
  --export=ALL,OEFM_CONFIG=config/j5b_biogoship_only.yaml,OEFM_PHYSICS_PATH=$PHYS,ARM=A,NAME=j5btg_A_s1,OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.phys_recon=true stage2.physics_input=false",CHAIN=1 cluster/train.sbatch)
echo "A1 $a1  S1 $s1  S2 $s2  |  R $r  L $l  N $n  T $t"
squeue -u $USER
```
Paste back: the echo line and squeue; when they finish, the A1 log (`logs/oefm_loss_dom_<id>.out`; the table and the
"Florida share" lines at the end), `tail -5` of the S1 log and the S2 log. If S2 fails, R..T stay PD
(DependencyNeverSatisfied): paste the error, I fix, you `scancel` and resubmit those four. Check in R's log after
~15 min: the line "physics reconstruction weight calibrated over ... micro-batches" (at step 200) and
`phys_rec` / `phys_w` in the step records. Note: if a run hits 48 h its follow-on and the next run both
become eligible; if that happens, tell me and we hold the next one.

## CPU week, step 1: normalisation check (D4 with j5b's statistics) and loader profile (2026-12-28) ✅ N1; loader profiles 120957 / 120958 / 120959 ✅

J6 is on hold. Two CPU checks first.

(N1) Normalisation. Hypothesis: any Florida data costs Bio-GO-SHIP through the input statistics. Every run
trained with Florida (J5, j5n, J5T, T3, S3) uses `train_stats/j5_florida_biogoship` (j5n too, despite only
~14.5 % Florida steps); j5b and J5bT use `train_stats/j5_biogoship_only`; v3 runs `pilot_florida_gulf`.
D4 again, now with all three files: where Bio-GO-SHIP and Florida inputs land, their spread, the ratio of
spreads against j5's statistics, and the statistics themselves at the MODIS bands. Seconds, login node.

(L1) Loader. Each training worker needs ~1 s per sequence; the wait share ranged 0.5 % (J5bT, corridors only)
to 28 % (S3) and 34 % (j5n) on the same node. `scripts/loader_profile.py` builds the training dataset as
training does and times the pieces per domain (store opens, array reads, OLCI block mean, physics,
normalisation), repeats with the store handles closed (page cache warm), cProfiles a mixed sample, then
measures DataLoader sequences/s at 8 and 32 workers, mixed and per domain. Three configs, one after the
other so they don't compete for the file system: S3's (Florida + corridors + SST), J5bT's (corridors + SST),
T3's (Florida + corridors, no physics). ~1 h each, probably less.

```bash
git pull
# N1 (login node, seconds)
/scratch/ptolemy/users/hmp278/envs/oefm/bin/python scripts/input_zscores.py \
  --emb bgs=data_biogoship/runs/eval_j5/embeddings_causal_visible.npz florida=data/runs/eval_stage2_j5/embeddings_causal_visible.npz \
  --stats j5=data/processed/global/tiles/v3/train_stats/j5_florida_biogoship \
          j5b=data/processed/global/tiles/v3/train_stats/j5_biogoship_only \
          v3=data/processed/global/tiles/v3/train_stats/pilot_florida_gulf \
  --out data_biogoship/runs/eval_j5/input_zscores_j5b.csv
# L1 (CPU, three jobs in a chain)
A=191001-366746; G=/scratch/ptolemy/users/hmp278/envs/oefm_gpu
P="--account=$A --partition=gpu-a100-mig7 --gres=none --cpus-per-task=32 --mem=96G --time=48:00:00 --job-name=oefm_loader_prof --output=logs/%x_%j.out"
L="python scripts/loader_profile.py --n 150 --workers 8 32 --batches 15"
l1=$(sbatch --parsable $P --wrap "export OEFM_ENV=$G OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml; source cluster/env.sh; $L --override data.tile_store=v3 stage2.physics=true --out data/runs/loader_profile_s3.csv")
l2=$(sbatch --parsable $P --dependency=afterany:$l1 --wrap "export OEFM_ENV=$G OEFM_CONFIG=config/j5b_biogoship_only.yaml OEFM_PHYSICS_PATH=$PWD/data/processed/global/tiles/v3/physics/j5t_florida_biogoship_sst/physics_daily.zarr; source cluster/env.sh; $L --override data.tile_store=v3 stage2.physics=true --out data/runs/loader_profile_j5bt.csv")
l3=$(sbatch --parsable $P --dependency=afterany:$l2 --wrap "export OEFM_ENV=$G OEFM_CONFIG=config/j5_florida_biogoship.yaml; source cluster/env.sh; $L --override data.tile_store=v3 --out data/runs/loader_profile_j5.csv")
echo "loader profiles $l1 $l2 $l3"
```
Paste back: the whole N1 output (tables at the end), the three job ids, and when they finish
`cat logs/oefm_loader_prof_<id>.out` for each (or copy `data/runs/loader_profile_*.csv` and the logs).
If the first one stops with an error in the profiler itself, paste it and cancel the other two.

Reading N1: if j5b's statistics spread Bio-GO-SHIP inputs much wider than j5's (SD ratio well above 1 in
488-678 nm) and push Florida's coastal values further out, the mechanism is plausible. That still doesn't
prove it: statistics and Florida data change together in every run so far, and a per-band rescaling is
something the encoder's first layer could in principle absorb. The decisive test is one GPU run: J5's data and
domain shares with j5b's statistics (a config with `processing.stats_dir` pointing at j5_biogoship_only).
If the two files are close, the hypothesis is out and the cost comes from the Florida data itself.

## Bring back the J5bT / T3 and S3 evaluations (2026-12-28) ✅ brought back and analysed (RESULTS.md, "J5bT, T3 (60k) and S3 evaluation")

All jobs from the two sections below are done. Two archives (run from the repo root on Ptolemy):
```bash
B=data_biogoship/processed/regional/eval/benchmark_export
# 1. J5bT + T3 (60k): BGS embed 120741, bench 120742, diagnose 120743-120747, bootstrap 120748; Florida embed 120749, probes 120750, G-fair 120751
tar czf bring_back_j5bt.tgz \
  logs/oefm_bgs_embed_120741.out logs/oefm_bgs_bench_1207{42,43,44,45,46,47}.out logs/oefm_bgs_boot_120748.out \
  logs/oefm_eval_1207{49,50}.out logs/oefm_granite_fair_120751.out logs/oefm_train_120594.out logs/oefm_train_120595.out \
  data_biogoship/runs/eval_j5bt/biogoship_*.csv data_biogoship/runs/eval_j5bt/qc_*.npz data_biogoship/reports/bgs_boot_j5bt.csv \
  data/runs/eval_stage2_j5bt/*.csv data/runs/granite_fair_stage2_j5bt_tc/*.csv \
  data/runs/j5bt_A_s1/train_config.json data/runs/j5_A_s1_60k/train_config.json \
  $B/eval_j5bt_*/per_cruise.csv $B/eval_j5bt_*/partition.csv $B/eval_j5_A_s1_60k_*/per_cruise.csv $B/eval_j5_A_s1_60k_*/partition.csv \
  $B/eval_j5b_*/per_cruise.csv $B/eval_j5b_*/partition.csv $B/eval_granite*/per_cruise.csv $B/eval_granite*/partition.csv
# 2. S3 (j5t_pd6_A_s1): BGS embed 120763, scoring 120764-120769, bootstrap 120770; Florida embed 120771, probes 120772, G-fair 120773
tar czf bring_back_s3.tgz \
  logs/oefm_bgs_embed_120763.out logs/oefm_bgs_bench_1207{64,65,66,67,68,69}.out logs/oefm_bgs_boot_120770.out \
  logs/oefm_eval_1207{71,72}.out logs/oefm_granite_fair_120773.out logs/oefm_train_120587.out \
  data_biogoship/runs/eval_s3/biogoship_*.csv data_biogoship/runs/eval_s3/qc_*.npz data_biogoship/reports/bgs_boot_s3.csv \
  data/runs/eval_stage2_s3/*.csv data/runs/granite_fair_stage2_s3_tc/*.csv data/runs/j5t_pd6_A_s1/train_config.json \
  $B/eval_j5t_pd6_*/per_cruise.csv $B/eval_j5t_pd6_*/partition.csv
ls -lh bring_back_j5bt.tgz bring_back_s3.tgz
```
If tar says "Cannot stat" for a file, the archive is still written with the rest; paste the message. Copy both
into `eval_results/` on the Mac (scp from hmp278@ptolemy-login.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/).

## S3 (J5T with physics dropout 0.6) evaluation; check the J5bT bootstrap (2026-12-26) ✅ done: BGS embed 120763, scoring 120764-120769, bootstrap 120770; Florida embed 120771, probes / robust 120772, G-fair 120773 (120748 was pending, no resubmit)

S3 (j5t_pd6_A_s1, 120587) finished. Question: with SST dropped 60% of the time in training, does the embedding
keep J5T's Florida gain, stay good without SST (nophys), and stop breaking at the protocol's 32 PCs + SST on
Bio-GO-SHIP? Same tests as J5bT, compared with J5T, j5b and Granite (their bundle folders already exist).

First, the J5bT bootstrap 120748 left the queue while bench 120742 and diagnose 120747 were still running. It
waits on all of them (afterok), so either one of 120743-120746 failed and Slurm dropped it, or it is still
pending. Check:
```bash
sacct -j 120741,120742,120743,120744,120745,120746,120747,120748,120749,120750,120751 -X --format=JobID,JobName%16,State,ExitCode,Elapsed
ls logs/*120748* 2>/dev/null
```
If 120748 shows CANCELLED or no log, resubmit it after the two running jobs (missing pairs are skipped):
```bash
B="--account=191001-366746 --gres=none"
P=""
for p in "j5bt_A_s1_e1_pcs0+SSTw100_causal_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5bt_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5bt_A_s1_e1r5_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5bt_A_s1_e1_pcs0+SSTw100_causal_nophys_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5bt_A_s1_e1+SST_causal~j5b_A_s1_e1+SST_causal" "j5bt_A_s1_e1+SST_causal~granite+SST_causal" \
         "j5bt_A_s1_e1_pcs0_causal~j5b_A_s1_e1_pcs0_causal" \
         "j5_A_s1_60k_e1_pcs0+SSTw100_causal_w100~j5_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5_A_s1_60k_e1+SST_causal~j5_A_s1_e1+SST_causal"; do P="$P --pair $p"; done
sbatch $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --dependency=afterany:120742:120747 \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot_j5bt.csv"
```

S3 evaluation. The Bio-GO-SHIP scoring waits for 120742 / 120747 (they rewrite the same Granite folders):
```bash
git pull
A=191001-366746; B="--account=$A --gres=none"
python -c "import json; c=json.load(open('data/runs/j5t_pd6_A_s1/train_config.json'))['stage2']; print(c.get('physics'), c.get('n_physics_vars'), c.get('physics_dropout'), c.get('physics_path'))"
# Bio-GO-SHIP: embed (1g), then scoring (CPU)
e=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5t_pd6_A_s1",TAG=s3,EXTRA="--batch 4 --pool-radii 1 5 --paces visible nophys modis" cluster/biogoship_embed.sbatch)
D="--dependency=afterok:$e,afterany:120742:120747"
ids=$(sbatch --parsable $B $D --export=ALL,TAG=s3,STEPS="paired diagnose" cluster/biogoship_bench.sbatch)
for X in "--windows causal --diag-sst-weight 10" "--windows causal --diag-sst-weight 100" \
         "--windows causal --diag-pace nophys" "--windows causal --diag-sst-weight 100 --diag-pace nophys" "--diag-pace modis"; do
  ids="$ids:$(sbatch --parsable $B $D --export=ALL,TAG=s3,STEPS="diagnose",EXTRA="$X" cluster/biogoship_bench.sbatch)"
done
P=""
for p in "j5t_pd6_A_s1_e1+SST_causal~j5t_A_s1_e1+SST_causal" \
         "j5t_pd6_A_s1_e1_pcs0+SSTw100_causal_w100~j5t_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5t_pd6_A_s1_e1_pcs0+SSTw100_causal_nophys_w100~j5t_A_s1_e1_pcs0+SSTw100_causal_nophys_w100" \
         "j5t_pd6_A_s1_e1+SST_causal_nophys~j5t_A_s1_e1+SST_causal_nophys" \
         "j5t_pd6_A_s1_e1_pcs0+SSTw100_causal_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5t_pd6_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5t_pd6_A_s1_e1_pcs0+SSTw100_causal_nophys_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5t_pd6_A_s1_e1+SST_causal~granite+SST_causal"; do P="$P --pair $p"; done
sbatch $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --dependency=afterany:$ids \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot_s3.csv"
# Florida: embed J5T and S3 together (1g), then probes / robust and G-fair (CPU)
R="j5t_A_s1 j5t_pd6_A_s1"
f=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="$R",TAG=stage2_s3,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --pace visible drop nophys --steps embed" cluster/evaluate.sbatch)
sbatch --account=$A --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$f \
  --export=ALL,RUNS="$R",TAG=stage2_s3,EXTRA="--windows causal retro retro1 retro3 seasonal --steps probes robust --robust rotate bootstrap spatial --with-paces nophys --extra-features data/eval_external/physics_v3.npz --concat j5t_A_s1/e1+physics/all j5t_pd6_A_s1/e1+physics/all" cluster/evaluate.sbatch
sbatch --account=$A --dependency=afterok:$f \
  --export=ALL,EMB=stage2_s3,SUFFIX=_tc,EXTRA="--sets j5t_A_s1/e1 j5t_A_s1/e1:nophys j5t_pd6_A_s1/e1 j5t_pd6_A_s1/e1:nophys --extras temperature --pairs j5t_pd6_A_s1/e1@causal~j5t_A_s1/e1@causal j5t_pd6_A_s1/e1:nophys@causal~j5t_A_s1/e1:nophys@causal j5t_pd6_A_s1/e1:nophys@causal~j5t_A_s1/e1@causal" cluster/granite_fair.sbatch
echo "BGS embed $e  scoring $ids  Florida embed $f"
squeue -u $USER
```
Paste back: the sacct table, the printed physics line (expect `True 2 0.6 .../physics_daily.zarr`), the job ids,
and `tail -30 logs/oefm_train_120587.out` (last losses, effective rank, hours). Bring back the J5bT archive
once 120742, 120747, 120750, 120751 and the bootstrap are done; the S3 archive (bring_back_s3.tgz: same
pattern with eval_s3, eval_stage2_s3, granite_fair_stage2_s3_tc, bgs_boot_s3.csv, logs/oefm_train_120587.out,
data/runs/j5t_pd6_A_s1/train_config.json) when its jobs finish.

## J5bT and T3 (60k) evaluation, plus G-fair for j5b (2026-12-25) ✅ submitted: BGS embed 120741, bench 120742, diagnose 120743-120747, bootstrap 120748; Florida embed 120749, probes / robust 120750, G-fair 120751

J5bT (j5bt_A_s1, 120594) and T3 (j5_A_s1_60k, 120495 / 120496 / 120595) finished; S3 (120587, follow-on 120651)
is training. Same tests as j5b, all in one go: Bio-GO-SHIP embed of j5b, J5bT and T3 (J5bT with its SST,
without it = nophys, and MODIS-only), then the full bench + diagnose (all tiles), the SST-penalty variants
(w 10, w 100; J5bT nophys w 100), 2018+ and MODIS-only, then the cruise bootstrap. Florida: embed J5, j5b,
J5bT, T3 (visible, drop, nophys), probes / robust with J5bT@nophys and physics/all concats, and G-fair (the
Granite protocol) for all four, which also covers the j5b G-fair still open. The embed picks up J5bT's
recorded SST cube (train_config stage2.physics_path) and stops if it is missing.

```bash
git pull
A=191001-366746; B="--account=$A --gres=none"
python -c "import json; c=json.load(open('data/runs/j5bt_A_s1/train_config.json'))['stage2']; print(c.get('physics'), c.get('n_physics_vars'), c.get('physics_path'))"
# Bio-GO-SHIP: embed (1g), then scoring (CPU)
e=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5b_A_s1 j5bt_A_s1 j5_A_s1_60k",TAG=j5bt,EXTRA="--batch 4 --pool-radii 1 5 --paces visible nophys modis" cluster/biogoship_embed.sbatch)
d0=$(sbatch --parsable $B --dependency=afterok:$e --export=ALL,TAG=j5bt,STEPS="paired split extended report diagnose" cluster/biogoship_bench.sbatch)
ids=$d0
for X in "--windows causal --diag-sst-weight 10" "--windows causal --diag-sst-weight 100" \
         "--windows causal --diag-sst-weight 100 --diag-pace nophys" "--diag-years 2018 -" "--diag-pace modis"; do
  ids="$ids:$(sbatch --parsable $B --dependency=afterok:$e --export=ALL,TAG=j5bt,STEPS="diagnose",EXTRA="$X" cluster/biogoship_bench.sbatch)"
done
P=""
for p in "j5bt_A_s1_e1_pcs0+SSTw100_causal_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5bt_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5bt_A_s1_e1r5_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10" \
         "j5bt_A_s1_e1_pcs0+SSTw100_causal_nophys_w100~j5b_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5bt_A_s1_e1+SST_causal~j5b_A_s1_e1+SST_causal" "j5bt_A_s1_e1+SST_causal~granite+SST_causal" \
         "j5bt_A_s1_e1_pcs0_causal~j5b_A_s1_e1_pcs0_causal" \
         "j5_A_s1_60k_e1_pcs0+SSTw100_causal_w100~j5_A_s1_e1_pcs0+SSTw100_causal_w100" \
         "j5_A_s1_60k_e1+SST_causal~j5_A_s1_e1+SST_causal"; do P="$P --pair $p"; done
sbatch $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --dependency=afterok:$ids \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot_j5bt.csv"
# Florida: embed (1g), then probes / robust (CPU) and G-fair (CPU)
f=$(sbatch --parsable --account=$A --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5_A_s1 j5b_A_s1 j5bt_A_s1 j5_A_s1_60k",TAG=stage2_j5bt,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --pace visible drop nophys --steps embed" cluster/evaluate.sbatch)
sbatch --account=$A --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$f \
  --export=ALL,RUNS="j5_A_s1 j5b_A_s1 j5bt_A_s1 j5_A_s1_60k",TAG=stage2_j5bt,EXTRA="--windows causal retro retro1 retro3 seasonal --steps probes robust --robust rotate bootstrap spatial --with-paces nophys --extra-features data/eval_external/physics_v3.npz --concat j5_A_s1/e1+physics/all j5b_A_s1/e1+physics/all j5bt_A_s1/e1+physics/all j5_A_s1_60k/e1+physics/all" cluster/evaluate.sbatch
sbatch --account=$A --dependency=afterok:$f \
  --export=ALL,EMB=stage2_j5bt,SUFFIX=_tc,EXTRA="--sets j5_A_s1/e1 j5b_A_s1/e1 j5bt_A_s1/e1 j5bt_A_s1/e1:nophys j5_A_s1_60k/e1 --extras temperature --pairs j5bt_A_s1/e1@causal~j5b_A_s1/e1@causal j5b_A_s1/e1@causal~j5_A_s1/e1@causal j5_A_s1_60k/e1@causal~j5_A_s1/e1@causal j5bt_A_s1/e1:nophys@causal~j5b_A_s1/e1@causal" cluster/granite_fair.sbatch
echo "BGS embed $e  bench $d0  Florida embed $f"
squeue -u $USER
```
Paste back: the printed physics line (expect `True 2 .../j5t_florida_biogoship_sst/physics_daily.zarr`), the job ids,
and `tail -30` of the J5bT and T3 training logs (120594, 120595: last losses, effective rank, hours). When the
jobs finish, bring back one archive:
```bash
B=data_biogoship/processed/regional/eval/benchmark_export
tar czf bring_back_j5bt.tgz logs/oefm_bgs_bench_<ids>.out logs/oefm_bgs_embed_<e>.out logs/oefm_eval_<ids>.out \
  logs/oefm_bgs_boot_<id>.out logs/oefm_granite_fair_<id>.out logs/oefm_train_120594.out logs/oefm_train_120595.out \
  data_biogoship/runs/eval_j5bt/biogoship_*.csv data_biogoship/runs/eval_j5bt/qc_*.npz data_biogoship/reports/bgs_boot*.csv \
  data/runs/eval_stage2_j5bt/*.csv data/runs/granite_fair_stage2_j5bt_tc/*.csv \
  data/runs/j5bt_A_s1/train_config.json data/runs/j5_A_s1_60k/train_config.json \
  $B/eval_*/per_cruise.csv $B/eval_*/partition.csv
```
(Use the real job ids; `ls logs/*<id>*` shows the exact log names.)

## Fix the training queue deadlock; bootstrap j5b's best vs Granite's best (2026-12-21) ✅ bootstrap 120618

After T3's job 120496 ended at its 48 h limit (saved at step 40,164), J5bT 120594, resumed T3 120595 and S3 120587
all stayed PD. Cause: `singleton`. Slurm lets a singleton job start only when no *earlier-submitted* job with
the same name (oefm_train) is unfinished, pending ones included. S3 (120587) was submitted before J5bT (120594),
so J5bT waits for S3, S3 waits for T3 (120595), and T3 waits for J5bT: a loop. Fix: plain afterany chains, no
singleton (each run finishes inside 48 h, so its own follow-on is cancelled and never overlaps the next run).

```bash
squeue -u $USER -o "%.8i %.10j %.4t %.20r %E"     # check first: reason / dependency of 120594, 120595, 120587
scontrol update job 120594 Dependency=                       # J5bT: start now
scontrol update job 120595 Dependency=afterany:120594        # T3 resumes (from step 40,164) after J5bT
scontrol update job 120587 Dependency=afterany:120595        # S3 after T3
B="--account=191001-366746 --gres=none"
sbatch $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py \
  --pair 'j5b_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10' \
  --pair 'j5b_A_s1_e1r5_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw10_causal_w10' \
  --pair 'j5b_A_s1_e1_pcs0+SSTw10_causal_w10~granite_pcs0+SSTw10_causal_w10' \
  --pair 'j5b_A_s1_e1_pcs0+SSTw100_causal_w100~granite_causal' \
  --out data_biogoship/reports/bgs_boot2.csv"
squeue -u $USER
```
Expect 120594 R within minutes. Paste back: squeue, `cat logs/oefm_bgs_boot_120593.out` (all pairs; the tail
only showed the last) and the new bootstrap log; copy `data_biogoship/reports/bgs_boot*.csv` to `eval_results/biogoship_j5b/`.

## Training order: J5bT first, then T3 (resumed), then S3 (2026-12-20, your decision) ▶️ to run

T3 (j5_A_s1_60k, job 120496) is ~2/3 done; it checkpoints every 120 min and a rerun with the same NAME and
OVERRIDES resumes from data/runs/j5_A_s1_60k/checkpoint.pt, so pausing it costs at most ~2 h of steps.
Cancel the follow-on first (it is queued afterany on 120496 and would start at once), then T3 itself; J5bT
then starts as soon as the GPUs are free; T3 resumes after J5bT, S3 after T3. G-fair for j5b in Florida (CPU)
runs beside them.

```bash
git pull
scancel 120571            # T3's queued follow-on
scancel 120496            # T3 itself (resumes later from its last checkpoint)
scontrol update job 120594 Dependency=singleton      # J5bT: start when no other oefm_train job runs
t3=$(sbatch --parsable --account=191001-366746 --dependency=afterany:120594,singleton \
  --export=ALL,OEFM_CONFIG=config/j5_florida_biogoship.yaml,ARM=A,NAME=j5_A_s1_60k,OVERRIDES="data.tile_store=v3 optim.steps=60000",CHAIN=1 cluster/train.sbatch)
scontrol update job 120587 Dependency=afterany:$t3,singleton                  # S3 after T3
sbatch --account=191001-366746 --export=ALL,EMB=stage2_j5b,SUFFIX=_tc,EXTRA="--sets j5_A_s1/e1 j5b_A_s1/e1 --extras temperature --pairs j5b_A_s1/e1@causal~j5_A_s1/e1@causal" cluster/granite_fair.sbatch
echo "T3 resumed as $t3"
squeue -u $USER
```
Expect: 120594 (J5bT) R within minutes, its follow-on PD; $t3 and 120587 PD (Dependency). The resumed T3 log
should print "resumed from step ...". Paste back the squeue and the G-fair job id; copy
`data/runs/granite_fair_stage2_j5b_tc/*.csv` to `eval_results/granite_fair_j5b/` when it finishes.
Later (after J5bT is evaluated): decide whether T3 / S3 switch to j5b-based runs.

## j5b beats Granite on Bio-GO-SHIP: intervals, j5b with the SST penalty test, J5bT (2026-12-20) ▶️ submitted: w 10 / w 100 120591 / 120592, bootstrap 120593, J5bT 120594

j5b E1 + SST at the protocol's 32 PCs, all tiles causal: 15.14 vs Granite 13.99 / Granite + SST 13.96 (RESULTS.md,
"T2 j5b evaluation"). Before calling it: (B1) the same SST-penalty variants for j5b (Granite's best probe is
pcs 0 + SST w 10, 14.81), then (B2) cruise-bootstrap intervals for the key pairs (scripts/bgs_boot.py, reads
the bundle's per-run predictions). (B3) J5bT: j5b + MUR SST input (J5T's cube already covers every corridor
tile; OEFM_PHYSICS_PATH points j5b's config at it). One full-GPU job at a time: J5bT waits for S3 (120587);
your call whether J5bT should go before S3 instead.

```bash
git pull
B="--account=191001-366746 --gres=none"
w1=$(sbatch --parsable $B --export=ALL,TAG=j5b,STEPS="diagnose",EXTRA="--windows causal --diag-sst-weight 10" cluster/biogoship_bench.sbatch)
w2=$(sbatch --parsable $B --export=ALL,TAG=j5b,STEPS="diagnose",EXTRA="--windows causal --diag-sst-weight 100" cluster/biogoship_bench.sbatch)
P=""
for p in "j5b_A_s1_e1+SST_causal~granite+SST_causal" "j5b_A_s1_e1+SST_causal~granite_causal" \
         "j5b_A_s1_e1+SST_causal~granite_pcs0+SST_causal" "j5b_A_s1_e1+T_causal~granite+T_causal" \
         "j5b_A_s1_e1+SST_retro~granite+SST_retro" "j5b_A_s1_e1+SST_causal~j5_A_s1_e1+SST_causal" \
         "j5b_A_s1_e1+SST_causal~granite_pcs0+SSTw10_causal_w10" \
         "j5b_A_s1_e1_pcs0+SSTw10_causal_w10~granite_pcs0+SSTw10_causal_w10" \
         "j5b_A_s1_e1+SSTw10_causal_w10~granite+SSTw10_causal_w10" \
         "j5b_A_s1_e1_pcs0+SSTw100_causal_w100~granite_pcs0+SSTw100_causal_w100" \
         "j5t_A_s1_e1_pcs0+SSTw100_causal_nophys_w100~granite_pcs0+SSTw10_causal_w10"; do P="$P --pair $p"; done
sbatch $B --partition=gpu-a100-mig7 --cpus-per-task=2 --mem=32G --time=48:00:00 --dependency=afterok:$w1:$w2 \
  --job-name=oefm_bgs_boot --output=logs/%x_%j.out \
  --wrap "source cluster/env.sh && python scripts/bgs_boot.py $P --out data_biogoship/reports/bgs_boot.csv"
# B3. J5bT (full GPU, after S3)
sbatch --account=191001-366746 --dependency=afterany:120587,singleton \
  --export=ALL,OEFM_CONFIG=config/j5b_biogoship_only.yaml,OEFM_PHYSICS_PATH=$PWD/data/processed/global/tiles/v3/physics/j5t_florida_biogoship_sst/physics_daily.zarr,ARM=A,NAME=j5bt_A_s1,OVERRIDES="data.tile_store=v3 stage2.physics=true",CHAIN=1 cluster/train.sbatch
```
Check for B3: the training log header shows `stage2.physics=true`, and data/runs/j5bt_A_s1/train_config.json has
`stage2.n_physics_vars: 2` and a physics_path ending in `j5t_florida_biogoship_sst/physics_daily.zarr`.
Paste back: job ids; later `cat logs/oefm_bgs_boot_<id>.out`, and the diagnose logs to eval_results/logs/,
`data_biogoship/runs/eval_j5b/biogoship_diagnose_w*.csv` to eval_results/biogoship_j5b/, `data_biogoship/reports/bgs_boot.csv`.

## Weekend 2 (2026-12-19): SST penalty test, SST x optics interactions on J5T, J5T with more physics dropout ✅ S1 120581-120585, S2 120586; S3 120587 queued behind T3

Why (RESULTS.md, J5T evaluation second part): with all dimensions J5T reaches 12.71 on all KOs (Granite
13.99) and beats Granite on De, but C stays at 31.31 (Granite 44.16, SST alone 42.08), and adding the SST
spline does not lift it. Lead: the bundle's ridge has one penalty for all columns, so the spline is shrunk
with J5T's many temperature-like directions.

*S1. SST penalty test (CPU, `--diag-sst-weight`).* The + T / + SST runs only, the spline columns multiplied
by w (penalty / w^2): w 100 = practically unpenalised (= the spline by least squares, the embedding by ridge
on what it leaves), w 10 in between. Same treatment for Granite, raw and every embedding; causal only.
Settings: all tiles (visible), 2018+, J5T without its SST (nophys) and MODIS-only.
*S2. SST x optics interactions (diagnose2, CPU).* J5T added to the diagnose2 sets (+ TxPC, + SSTxPC, + SST
field), all tiles, causal.

```bash
git pull
B="--account=191001-366746 --gres=none"
for X in "--diag-sst-weight 100" "--diag-sst-weight 10" "--diag-sst-weight 100 --diag-years 2018 -" \
         "--diag-sst-weight 100 --diag-pace nophys" "--diag-sst-weight 100 --diag-pace modis"; do
  sbatch $B --export=ALL,TAG=j5t,STEPS="diagnose",EXTRA="--windows causal $X" cluster/biogoship_bench.sbatch
done
sbatch $B --export=ALL,TAG=j5t,STEPS="diagnose2",EXTRA="--windows causal" cluster/biogoship_bench.sbatch
```
Paste back the job ids; when done, copy the logs to eval_results/logs/ and
`data_biogoship/runs/eval_j5t/biogoship_diagnose*_w*.csv`, `biogoship_diagnose2.csv` to `eval_results/biogoship_j5t/`.

*S3 (training; your call, it is a second full-GPU job beside T3). J5T-pd0.6: physics dropout 0.6 instead of
0.3*, so the optical part must stand on its own more often while SST still enters when present. Same data,
cube, split and 30,000 steps as J5T:
```bash
sbatch --account=191001-366746 \
  --export=ALL,OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml,ARM=A,NAME=j5t_pd6_A_s1,OVERRIDES="data.tile_store=v3 stage2.physics=true stage2.physics_dropout=0.6",CHAIN=1 cluster/train.sbatch
```

## T2 evaluation: j5b (Bio-GO-SHIP corridors only) vs J5 (2026-12-19) ✅ done: BGS embed 120575, bench 120576, diagnose 120577 / 120578, Florida 120579

T2 j5b_A_s1 finished (120495, 32.55 h, 30,000 steps, effective rank E1 93.4). Same benchmarks as T1:
Bio-GO-SHIP embed (visible + MODIS-only; training imagery is 2018-2025 for every run, so pre-2018
cruises are MODIS / SNPP contexts no run has seen), bench + diagnose on all tiles, 2018+ and MODIS-only; Florida probes / robust as a transfer test
(j5b never saw Florida tiles). Embeds on 1g slices beside T3; scoring on CPU.

```bash
git pull
e=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5_A_s1 j5b_A_s1",TAG=j5b,EXTRA="--batch 4 --pool-radii 1 5 --paces visible modis" cluster/biogoship_embed.sbatch)
sbatch --account=191001-366746 --gres=none --dependency=afterok:$e \
  --export=ALL,TAG=j5b,STEPS="paired split extended report diagnose" cluster/biogoship_bench.sbatch
for X in "--diag-years 2018 -" "--diag-pace modis"; do
  sbatch --account=191001-366746 --gres=none --dependency=afterok:$e \
    --export=ALL,TAG=j5b,STEPS="diagnose",EXTRA="$X" cluster/biogoship_bench.sbatch
done
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5_A_s1 j5b_A_s1",TAG=stage2_j5b,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --steps embed probes robust --robust rotate bootstrap spatial --extra-features data/eval_external/physics_v3.npz --concat j5_A_s1/e1+physics/all j5b_A_s1/e1+physics/all" cluster/evaluate.sbatch
echo "BGS embed $e"
```
Paste back: the job ids; later the full diagnose output (`sed -n '/diagnose/,$p'`) of each bench log. Copy
`data_biogoship/runs/eval_j5b/biogoship_*.csv` to `eval_results/biogoship_j5b/` and
`data/runs/eval_stage2_j5b/*.csv` to `eval_results/stage2_j5b/`.

## Weekend CPU jobs (2026-12-18) ✅ W1 120567 (j5_florida_biogoship), 120568 (pilot)

*W1. Sensor mix of the training sequences (scripts/sensor_mix.py; index only, no tiles; CPU).* For J5 (Florida
+ corridors), J5n uses the same pool with natural weights, and Florida-only (pilot) for reference. Uses the
training loader's selection (split train, retro, length 16, random selection) on 50,000 sampled anchors per
domain. Compare with the evaluation points (RESULTS.md D6: Bio-GO-SHIP by year; Florida points).
```bash
git pull
for C in j5_florida_biogoship pilot; do
  sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --cpus-per-task=4 --mem=160G --time=48:00:00 \
    --job-name=oefm_sensor_mix --output=logs/%x_%j.out \
    --wrap "source cluster/env.sh && OEFM_CONFIG=config/$C.yaml python scripts/sensor_mix.py --out data/reports/sensor_mix_$C"
done
```
Paste back `tail -60 logs/oefm_sensor_mix_<id>.out` for each; copy `data/reports/sensor_mix_*.csv` to
`../eval_results/sensor_mix/`.

## OA pilot: GOMECC-3 / -4 imagery, then embeddings (2026-12-17) ✅ O1 120542 (159.8 GB), O2 120543 (all 1,452 files tiled), O3 120554: 516 of 525 embedded (RESULTS.md, OA pilot)

The GOMECC tiles can also go into a later training run (Gulf coverage outside the pilot regions).

Request from the OA-pilot session (`../OA_pilot_oefm_request.md`): embeddings of the Florida-only model
(v3_A_s1) and J5 (j5_A_s1; both beat Granite in G-fair) at the 525 GOMECC-3 (2017) / GOMECC-4 (2021)
surface samples (`config/oa_pilot_points.csv`). Only 71 lie in the pilot regions, so (your decision) the
whole track first gets imagery, the way the Bio-GO-SHIP corridors did: `config/oa_gomecc.yaml` (generated by
`scripts/make_biogoship_config.py`, see its docstring), data root `data_oa/`, index phase `oa_gomecc`,
2 zones, 48 corridor boxes (98.1-78.8 W, 18.5-30.4 N), windows 31 d before to 15 d after the samples:
2017-06-17 to 09-04 (80 d) and 2021-08-14 to 11-04 (83 d). Six products (PACE excluded: not in orbit;
VIIRS-J1 / OLCI-B / VIIRS-J2 simply return nothing for 2017). Tiles go to the shared v3 store as for
Bio-GO-SHIP; nothing in `data/` changes.

*O1. Set up and dry-run inventory (downloads nothing).* `credentials.sh` sourced:
```bash
git pull
mkdir -p data_oa/raw
ln -s "$PWD/data/raw/gebco" data_oa/raw/gebco
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/oa_gomecc.yaml,OEFM_DATA_ROOT=$PWD/data_oa cluster/inventory.sbatch
```
Paste back `tail -60 logs/oefm_inventory_<id>.out` (files and GB per product). I check the size before
anything downloads (expect well under 1 TB).

*O2. Download-tile-delete (after O1 is checked):*
```bash
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/oa_gomecc.yaml,OEFM_DATA_ROOT=$PWD/data_oa,CHAIN=2,PRODUCTS="modisa_oc viirsn_oc viirsj1_oc viirsj2_oc olcia_efr_oc olcib_efr_oc" cluster/stream.sbatch
```
Paste back `grep -E "index v3|removed|done|failed|verified|tiled" logs/oefm_stream_<id>.out | tail -40`.

*O3. Embed (1g slice, minutes) after O2:*
```bash
sbatch --account=191001-366746 --export=ALL,OEFM_CONFIG=config/oa_gomecc.yaml,OEFM_DATA_ROOT=$PWD/data_oa cluster/oa_embed.sbatch
```
causal (main) and retro, E1 over 3 x 3, 5 x 5 and 11 x 11 cells, per-sample QC (history, observations
per sensor, days to the most recent observation, in-region flag, physics, status with the reason for NaN),
raw reflectance. Paste back `tail -30 logs/oefm_oa_embed_<id>.out`; copy `data_oa/runs/oa_pilot/`
(oa_*.csv, oa_manifest.json) to `../eval_results/oa_pilot/` for the OA-pilot session.

## J5T evaluation, queued behind training 120479 (2026-12-17) ▶️ queued: BGS embed 120533, bench 120534, diagnose 120535-120538; Florida embed 120539, probes / robust 120540, G-fair 120541

All jobs wait for J5T (afterok:120479, so they never start on a failed run) and run on 1g slices or CPU,
beside T2 (full GPU, starts after J5T). Bio-GO-SHIP: J5 and J5T embedded with J5T's SST (visible), without
it (nophys: what the optics part learned) and MODIS only (D6 repeat, J5T with its SST); then the usual
benchmark plus diagnose on each setting (+ in-situ T / + MUR SST downstream for every set), and 2018+.
Florida: embed (visible, drop, nophys), then probes / robust with J5T@nophys beside it, and G-fair with
temperature and direct J5T vs J5 rows. The embed logs now also print observations by sensor at the
evaluation points, and how many samples got SST input (expect ~all for J5T; "none" = tile outside the cube).

```bash
git pull
J=120479
# Bio-GO-SHIP embed (1g), then scoring (CPU)
e=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 --dependency=afterok:$J \
  --export=ALL,RUNS="j5_A_s1 j5t_A_s1",TAG=j5t,EXTRA="--batch 4 --pool-radii 1 5 --paces visible nophys modis" cluster/biogoship_embed.sbatch)
sbatch --account=191001-366746 --gres=none --dependency=afterok:$e \
  --export=ALL,TAG=j5t,STEPS="paired split extended report diagnose" cluster/biogoship_bench.sbatch
for X in "--diag-years 2018 -" "--diag-pace nophys" "--diag-pace modis" "--diag-pace modis --diag-years 2018 -"; do
  sbatch --account=191001-366746 --gres=none --dependency=afterok:$e \
    --export=ALL,TAG=j5t,STEPS="diagnose",EXTRA="$X" cluster/biogoship_bench.sbatch
done
# Florida embed (1g), then probes / robust (CPU) and G-fair (CPU)
f=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 --dependency=afterok:$J \
  --export=ALL,RUNS="j5_A_s1 j5t_A_s1",TAG=stage2_j5t,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --pace visible drop nophys --steps embed" cluster/evaluate.sbatch)
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --dependency=afterok:$f \
  --export=ALL,RUNS="j5_A_s1 j5t_A_s1",TAG=stage2_j5t,EXTRA="--windows causal retro retro1 retro3 seasonal --steps probes robust --robust rotate bootstrap spatial --with-paces nophys --extra-features data/eval_external/physics_v3.npz --concat j5_A_s1/e1+physics/all j5t_A_s1/e1+physics/all" cluster/evaluate.sbatch
sbatch --account=191001-366746 --dependency=afterok:$f \
  --export=ALL,EMB=stage2_j5t,SUFFIX=_tc,EXTRA="--sets j5_A_s1/e1 j5t_A_s1/e1 j5t_A_s1/e1:nophys --extras temperature --pairs j5t_A_s1/e1@causal~j5_A_s1/e1@causal j5t_A_s1/e1:nophys@causal~j5_A_s1/e1@causal" cluster/granite_fair.sbatch
echo "BGS embed $e  Florida embed $f"
squeue -u $USER
```
Paste back: the job ids (all 8 should show PD with Dependency). After they run: the embed log lines
`grep -A3 "span of the observations" logs/oefm_bgs_embed_<e>.out` and the same for the Florida embed log
(physics input and observations by sensor). Copy back:
`data_biogoship/runs/eval_j5t/biogoship_*.csv` to `eval_results/biogoship_j5t/`,
`data/runs/eval_stage2_j5t/*.csv` to `eval_results/stage2_j5t/`,
`data/runs/granite_fair_stage2_j5t_tc/*.csv` to `eval_results/granite_fair_j5t/`.

## T1 evaluation: J5n (natural proportions) vs J5 (2026-12-16) ✅ (E1n 120498 / 120499, E2n 120500; RESULTS.md, T1 evaluation)

T1 j5n_A_s1 finished (120431, 33.3 h). Same two benchmarks as J5 (E1 Bio-GO-SHIP, E2 Florida), plus the
diagnose step so j5n gets + SST and 11 x 11 pooling like j5. Both embeds use the 1g slice (they and D6 queue
for it one after another); scoring is CPU.

```bash
git pull
# E1n. Bio-GO-SHIP: embed (1g slice), then score (CPU): paired / split / extended / report, and diagnose (+ SST, pooling)
e=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="j5_A_s1 j5n_A_s1",TAG=j5n,EXTRA="--batch 4 --pool-radii 1 5" cluster/biogoship_embed.sbatch)
sbatch --account=191001-366746 --gres=none --dependency=afterok:$e \
  --export=ALL,TAG=j5n,STEPS="paired split extended report diagnose" cluster/biogoship_bench.sbatch
# E2n. Florida (1g slice): same settings as E2 (stage2_j5)
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 j5_A_s1 j5n_A_s1",TAG=stage2_j5n,EXTRA="--batch 4 --windows causal retro retro1 retro3 seasonal --steps embed probes robust --robust rotate bootstrap spatial --extra-features data/eval_external/physics_v3.npz --concat v3_A_s1/e1+physics/all j5_A_s1/e1+physics/all j5n_A_s1/e1+physics/all" cluster/evaluate.sbatch
echo "E1n embed $e"
```
Paste back: `tail -60` of the T1 training log (last losses, effective rank), the end of the E1n bench log;
copy `data_biogoship/runs/eval_j5n/biogoship_*.csv` to `eval_results/biogoship_j5n/` and
`data/runs/eval_stage2_j5n/*.csv` to `eval_results/stage2_j5n/`.

## D6: is E1 weak with MODIS / VIIRS-only contexts? (2026-12-16) ✅ embed 120501, diagnose 120502 / 120503: yes, E1's edge over raw disappears with MODIS only (RESULTS.md, D6)

All-tile D3 (120428): raw + SST beats j5 + SST once the 118 tiles from the 2016 cruises are in (12.58 vs
11.82); on 2018+ tiles j5 wins (10.98 vs 8.76). 2016 had no PACE and little OLCI. Test: the same embeddings
with a MODIS-Aqua-only context (`--paces modis`), scored on all tiles and on 2018+ tiles (`--diag-years`).
If j5 with MODIS only drops to raw on 2018+ too, the encoder leans on OLCI / PACE in the open ocean (fix:
sensor dropout / more MODIS-VIIRS-only training contexts); if not, look at the 2016 tiles themselves.

```bash
git pull
e=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=gpu:a100_1g.10gb:1 \
  --export=ALL,RUNS="v3_A_s1 j5_A_s1",TAG=j5pool,EXTRA="--batch 4 --pool-radii 1 2 5 --paces modis" cluster/biogoship_embed.sbatch)
sbatch --account=191001-366746 --gres=none --dependency=afterok:$e \
  --export=ALL,TAG=j5pool,STEPS="diagnose",EXTRA="--diag-pace modis" cluster/biogoship_bench.sbatch
sbatch --account=191001-366746 --gres=none --dependency=afterok:$e \
  --export=ALL,TAG=j5pool,STEPS="diagnose",EXTRA="--diag-pace modis --diag-years 2018 -" cluster/biogoship_bench.sbatch
echo "embed $e"
```
Copy back from `data_biogoship/runs/eval_j5pool/`: `biogoship_diagnose_modis.csv`, `biogoship_diagnose_modis_2018-.csv`
(and the embed log tail: samples with a valid MODIS observation). The visible 2018+ table already exists
(`biogoship_diagnose_2018plus.csv`).

## J5T: J5 + satellite SST in training, ahead of T2 / T3 (2026-12-15) ▶️ MUR 120476 ✅, cube 120478 ✅, J5T 120479 running (from Dec 16 10:14); T2 120495, T3 120496 after it

Your decision (2026-12-15): test optics + temperature in training against Granite (optics + SST in its input)
before T2 / T3 and before a deeper audit; other physics later. J5T = J5 (same tiles, sequences, split,
normalisation statistics, arm A, 30,000 steps) with stage-2 physics on and MUR SST (+ its error field) as
the only physics variables (config/j5t_florida_biogoship_sst.yaml; physics dropout 0.3 as in P). Queue:
T1 (running) -> J5T -> T2 -> T3.

Data: the physics cube for every J5 tile (Florida + corridors) over 2011-06-01 to today (the corridor
windows reach back to the 2011 cruises; each window with the 90-day physics lead), read straight from the
global MUR files (`--raw-products mur_sst`; the regional crops only cover Florida). MUR is on disk from
2017-11-03 plus the 130 sample days; the rest before that is downloaded first: ~700 days, ~470 GB (or
NOLEAD=1: ~250 days, ~170 GB, early anchors in each window then see part of the 90-day history empty).
The pre-2017 extra files can be deleted once the cube is built.

```bash
git pull
scontrol hold 120432 120434                       # T2, T3 wait until J5T is queued
df -h /scratch/ptolemy/users/hmp278               # room for ~470 GB?
# count first (login node, seconds):
OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml /scratch/ptolemy/users/hmp278/envs/oefm/bin/python scripts/mur_days.py \
  --bundle data_biogoship/processed/regional/eval/benchmark_export --have data/raw/mur_sst --out data/raw/mur_sst_extra \
  --before 2017-11-03 --config-windows --dry-run
# 1. download (service), 2. SST cube (CPU, 6 workers: one global field is ~5 GB each), 3. train after T1
m=$(sbatch --parsable --account=191001-366746 --export=ALL,OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml,CONFIG_WINDOWS=1 cluster/mur_days.sbatch)
c=$(sbatch --parsable --account=191001-366746 --gres=none --dependency=afterok:$m \
  --export=ALL,OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml,STEPS=physics,RAW_PRODUCTS=mur_sst,WORKERS=6 cluster/prep.sbatch)
jt=$(sbatch --parsable --account=191001-366746 --dependency=afterok:$c,singleton \
  --export=ALL,OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml,ARM=A,NAME=j5t_A_s1,OVERRIDES="data.tile_store=v3 stage2.physics=true",CHAIN=1 cluster/train.sbatch)
scontrol update job 120432 Dependency=afterany:$jt      # T2 after J5T
scontrol update job 120434 Dependency=afterany:120432   # T3 after T2
scontrol release 120432 120434
echo "MUR $m  cube $c  J5T $jt"
```
Repair (2026-12-16; T2 vanished, T3 stuck on its exclude list): T2 and T3 resubmitted behind J5T, each with
`singleton` too, so a follow-on job can never run beside them:
```bash
scancel 120434
t2=$(sbatch --parsable --account=191001-366746 --dependency=afterany:120479,singleton \
  --export=ALL,OEFM_CONFIG=config/j5b_biogoship_only.yaml,ARM=A,NAME=j5b_A_s1,OVERRIDES="data.tile_store=v3",CHAIN=1 cluster/train.sbatch)
t3=$(sbatch --parsable --account=191001-366746 --dependency=afterany:$t2,singleton \
  --export=ALL,OEFM_CONFIG=config/j5_florida_biogoship.yaml,ARM=A,NAME=j5_A_s1_60k,OVERRIDES="data.tile_store=v3 optim.steps=60000",CHAIN=2 cluster/train.sbatch)
echo "T2 $t2  T3 $t3"
```
Resubmitted 2026-12-16: T2 120495, T3 120496.
Checks: the cube log lists `sst` / `sst_error` with "days with data" near 100 % and "physics: mur_sst from N
raw files"; the J5T training log header shows `overrides data.tile_store=v3 stage2.physics=true`, and its
train_config.json has `stage2.n_physics_vars: 2` and `stage2.physics_path` ending in
`physics/j5t_florida_biogoship_sst/physics_daily.zarr`.
Evaluation (after training): Bio-GO-SHIP embed of j5_A_s1 and j5t_A_s1 with paces visible and nophys
(J5T with and without its SST), then diagnose (+ SST downstream for J5); Florida E2 and G-fair the same.
The embedding now reads the cube the run was trained with (train_config stage2.physics_path) and stops if it
is missing; before this it would have silently embedded J5T without physics under config/biogoship.yaml.

Code check you asked for (2026-12-15): the effective configs of J5 and the Florida-only run differ only in
phase, the two v3 phases and the 0.5 / 0.5 domain share; satellite products, processing and the training
config (train_stage1.yaml) are shared. To confirm on the runs themselves (seconds):
```bash
diff <(python -m json.tool data/runs/v3_A_s1/train_config.json) <(python -m json.tool data/runs/j5_A_s1/train_config.json)
```
Expected differences: run name, data.config, data.stats_dir, the tile phases / domain share. Paste anything else.

## MUR pre-2018 + D5 (interactions, SST field) on Bio-GO-SHIP, and F1 (Florida physics groups) (2026-12-14) ▶️ submitted (120425-120429)

Replaces the earlier MUR-only chain (not submitted). All CPU / service; nothing waits for the GPUs.

**D5 (tracker causes 8, 9), Bio-GO-SHIP, `--steps diagnose2`** on D1's embeddings, at 32 PCs, for Granite, raw,
v3 E1, j5 E1 and j5 E1 over 11 x 11 cells: + T x PC and + SST x PC (spline plus the first 10 PCs x
temperature: optics x temperature interactions, fitted inside each fold), + SSTf (SST spline plus the SST
field over the 12.6 km box: SD and mean gradient magnitude), + SSTf x PC, and the SST field alone.
biogoship_sst.py now also writes the box SD and gradient, so D2 is rerun; together with the MUR files for
2011-2017 (130 days, ~88 GB) both diagnose steps then cover all tiles. D3's 2018+ table is kept first.

```bash
git pull
m=$(sbatch --parsable --account=191001-366746 cluster/mur_days.sbatch)
s=$(sbatch --parsable --account=191001-366746 --dependency=afterok:$m cluster/biogoship_sst.sbatch)
c=$(sbatch --parsable --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --dependency=afterany:120397 \
  --wrap "cp data_biogoship/runs/eval_j5pool/biogoship_diagnose.csv data_biogoship/runs/eval_j5pool/biogoship_diagnose_2018plus.csv")
d=$(sbatch --parsable --account=191001-366746 --gres=none --dependency=afterok:$s:$c \
  --export=ALL,TAG=j5pool,STEPS="diagnose diagnose2" cluster/biogoship_bench.sbatch)
echo "MUR $m  SST $s  copy $c  diagnose $d"
```
Submitted 2026-12-14: MUR 120425 ✅ (130 downloaded, 0 missing), SST 120426 ✅ (1,800 of 1,800), copy 120427, diagnose 120428.
(The SST rerun overwrites biogoship_sst.csv while 120397 may still run; it read the file at its start.)
Paste back: the MUR log's last lines ("done: N downloaded, M missing"), the SST coverage table and its last
line (box SD / gradient medians), the end of the diagnose log (both tables). Copy `biogoship_diagnose.csv`,
`biogoship_diagnose_2018plus.csv`, `biogoship_diagnose2.csv` to `eval_results/biogoship_diag/`.

**F1 (tracker cause 10), Florida: which downstream physics carries the gain?** scripts/physics_groups.py
splits physics_v3.npz into driver groups (phys/sst, mld, wind, ssh, cur, precip, mix = MLD + wind, dyn = every
non-temperature driver, nosst = all but SST); the probes score each alone and joined to v3 E1 (causal,
year rotation and the spatial splits), next to physics/all.

```bash
# login node, seconds:
/scratch/ptolemy/users/hmp278/envs/oefm/bin/python scripts/physics_groups.py data/eval_external/physics_v3.npz data/eval_external/physics_groups_v3.npz
sbatch --account=191001-366746 --partition=gpu-a100-mig7 --gres=none --job-name=oefm_physgroups \
  --export=ALL,RUNS="v3_A_s1",TAG=physgroups,EXTRA="--embeddings-from stage2_j5 --windows causal --steps probes robust --robust rotate spatial --extra-features data/eval_external/physics_v3.npz data/eval_external/physics_groups_v3.npz --concat v3_A_s1/e1+physics/all v3_A_s1/e1+phys/sst v3_A_s1/e1+phys/mld v3_A_s1/e1+phys/wind v3_A_s1/e1+phys/ssh v3_A_s1/e1+phys/cur v3_A_s1/e1+phys/precip v3_A_s1/e1+phys/mix v3_A_s1/e1+phys/dyn v3_A_s1/e1+phys/nosst" cluster/evaluate.sbatch
```
Submitted 2026-12-14: job 120429.

Paste back: the physics_groups output and the log tail. Copy `data/runs/eval_physgroups/*.csv` to
`eval_results/physgroups/`.
If F1 shows the mixing / SSH groups matter, the Bio-GO-SHIP version needs those fields at the corridor
samples: CCMP wind is global on disk (102 GB, pilot years from 2017-11); the CMEMS sea level, currents and
GLORYS MLD downloads are Florida subsets (88-804 MB), so those need a point extraction for the corridors
(all years available from Copernicus Marine). Not built yet.

## G-fair2: temperature and Granite + ours under the Granite protocol (CPU, 2026-12-14) ✅ job 120422 (recorded; eval_results/granite_fair_tc/)

Two questions, Florida eDNA, same protocol and folds as G-fair (causal window only):
1. Temperature: Granite's input has SST, ours does not. Sets: T alone (in-situ CTD temperature from the
   Granite bundle, as a cubic in standardised T), Granite + T, v3 + T, j5 + T. If ours + T gains much more
   than Granite + T, Granite was already carrying temperature (as on Bio-GO-SHIP).
2. Complementarity: Granite + v3 and Granite + j5 concatenated. If that beats ours alone, Granite carries
   something E1 misses (likely SST).
Rows: those with temperature (16S 1,089, 18S 1,070 of the project rows; paired rows a few fewer than G-fair).
compare.csv now has a `ref` column: each set vs Granite, X + T vs Granite + T and vs X, Granite + X vs X.
The inputs file gained the temperature field, so copy it again (same name; G-fair results are unaffected).

```bash
# laptop -> cluster (inputs rebuilt 2026-12-14 with <assay>/temp):
scp ../eval_results/granite_fair/granite_fair_inputs.npz hmp278@ptolemy-login.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data/eval_external/
# cluster:
git pull
sbatch --account=191001-366746 --export=ALL,EMB=stage2_j5,SUFFIX=_tc,EXTRA="--windows causal --extras temperature concat" cluster/granite_fair.sbatch
```
Paste back: the tail of the log (from "Mean over components"). Copy `data/runs/granite_fair_stage2_j5_tc/summary.csv`
and `compare.csv` to `eval_results/granite_fair_tc/`. About an hour on 32 CPUs.

## Granite fair test (G-fair, CPU, 2026-12-14) ✅ job 120394 (recorded; files in eval_results/granite_fair/)

Question: our Florida benchmark scores Granite at ~0.25 R^2, the Granite project at ~0.40. Different
targets, folds, probe, metric and rows (RESULTS.md, Granite benchmark section). This runs Granite and our
E1 (v3_A_s1, j5_A_s1; causal and retro; raw reflectance as a floor) through the Granite project's own test
on the same rows: Hellinger NMF 16S k7 / 18S k8, its event-date / 12.6 km block / cruise folds (3 repeats,
read from its OOF files), CatBoost with its settings, pooled out-of-fold R^2 averaged over components; also
ridge, and a 2024 hold-out (our split) with the same targets. Granite is also scored on all of the
project's rows (should give 16S 0.404 event date / 0.422 block / 0.343 cruise).

```bash
# laptop (done 2026-12-14): python scripts/granite_fair.py prepare --root .. --out ../eval_results/granite_fair/granite_fair_inputs.npz
# laptop -> cluster:
scp ../eval_results/granite_fair/granite_fair_inputs.npz hmp278@ptolemy-login.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data/eval_external/
# cluster (login node, once; the job's partition has no internet):
/scratch/ptolemy/users/hmp278/envs/oefm_gpu/bin/python -c "import catboost" || /scratch/ptolemy/users/hmp278/envs/oefm_gpu/bin/pip install catboost
git pull
sbatch --account=191001-366746 --export=ALL,EMB=stage2_j5 cluster/granite_fair.sbatch
```

Paste back: the tail of the log (the two tables). Copy back `data/runs/granite_fair_stage2_j5/summary.csv`
and `compare.csv` to `eval_results/granite_fair/`. Reading: if our E1 still beats Granite on the project's
own test (catboost rows, every scheme), the Florida lead holds; if Granite wins there, our earlier lead
came from our test design, and the Bio-GO-SHIP result is consistent with it.

## Rules for every step

1. **`git pull` before every `sbatch`.** A queued job runs whatever code is in the repo when it
   *starts*, so pull before it starts.
2. **Pass the account on the command line:** `sbatch --account=191001-366746 ...`. It is not in
   the script headers.
3. **Only one download job at a time.** Run `squeue -u hmp278` first. Several jobs writing the one
   SQLite manifest on GPFS can corrupt it. `scancel` any leftover `CHAIN` follow-on before
   submitting a new download.
4. Work from `/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model`. Never write to `$HOME`.
5. Every job asks for 48 h. Only jobs that need the internet run on `service` (inventory, download,
   stream, targets, smoke_test, setup_env, setup_gpu_env). Offline CPU jobs (prep incl. tiling, qc,
   biogoship_bench) run on `gpu-a100-mig7` without a GPU request (2026-11-24: 2 nodes x 128 CPUs,
   1 TB; the default partition). Training uses `gpu-a100`. If a CPU-only job is refused there, add
   `--gres=gpu:a100_1g.10gb:1` (one 10 GB MIG slice).
6. Logs: `logs/<job name>_<job id>.out` and `.err` (e.g. `logs/oefm_download_116018.out`).
7. Progress at any time, on a login node:
   `source cluster/env.sh && python -m oefm status`
8. `credentials.sh` holds the Earthdata and Copernicus Marine logins. Never commit it, and never
   paste it into a chat.

**If something stops part-way:** every step is resumable. Downloads restart unfinished files from
their `.part` files. Files left in status `downloading` by a crashed job are retried on the next
run. Verified files are never fetched again. Resubmit the same command.

---

## Phase 1: pilot data acquisition

| # | Step | Status |
|---|---|---|
| 1.0 | Build the Python environment on scratch | ✅ |
| 1.1 | Smoke test: one day of every product | ✅ 23/23 verified |
| 1.2 | Inventory: search the archives, fill the manifest | ✅ (first run stopped before PACE; re-run fixed it) |
| 1.3 | Download MODIS, VIIRS, OLCI (2018–2026) | ✅ 1.79 TB, 0 failed |
| 1.4 | Download PACE, MUR, CCMP, IMERG, Copernicus Marine, GEBCO | ✅ except 8 MUR files (md5 mismatch), see 1.7 |
| 1.4b | Satellite windows around the Florida eDNA cruises: inventory, then download (+487 satellite days, ~0.45 TB) | ✅ 21 windows loaded, all files verified |
| 1.5 | QC, observation index, matchups, HISATZEN diagnostic, report | ✅ |
| 1.6 | Paste back the QC results for review | ✅ reviewed 2026-11-12 (see the HISATZEN decision) |
| 1.7 | Re-fetch the 8 MUR files that failed md5 verification | ✅ (all 3,290 MUR days cropped in prep) |

### 1.0 Environment ✅
```bash
sbatch --account=191001-366746 cluster/setup_env.sbatch
```
Re-run only if `requirements.txt` changes (the notes for that step will say so).

### 1.1 Smoke test ✅
```bash
sbatch --account=191001-366746 cluster/smoke_test.sbatch
```
Writes to `data_smoke/` (a test copy). You can delete `data_smoke/` once 1.5 has run on the real data.

### 1.2 Inventory ✅
```bash
sbatch --account=191001-366746 cluster/inventory.sbatch
# only some products:
sbatch --account=191001-366746 --export=ALL,PRODUCTS="pace_oci_aop mur_sst" cluster/inventory.sbatch
```
Downloads nothing; it can be re-run safely and keeps all download state. **Check:**
`python -m oefm status` lists all 15 products (MODIS, 3 VIIRS, 2 OLCI, PACE AOP and SFREFL, MUR,
CCMP, IMERG Final and Late, 2 Copernicus Marine, GEBCO) with TOTAL ≈ 5,960 GB expected.

### 1.3 Satellite downloads ✅
Done with `START=2024-01-01` and then without it. Nothing to re-run.

### 1.4 Remaining downloads ✅
```bash
git pull
squeue -u hmp278                      # nothing else downloading?
sbatch --account=191001-366746 --export=ALL,CHAIN=2 cluster/download.sbatch
```
- No `START`/`END`, so it fetches every file not yet verified.
- Expect roughly 6 h at the ~200 MB/s measured last time. MUR (2.2 TB) and PACE SFREFL (1.35 TB)
  are most of it.
- `CHAIN=2` re-queues the job up to twice if it reaches 48 h. A follow-on that finds nothing left
  ends within minutes.
- If many files fail with HTTP 429/503 (throttling), resubmit with `CONNECTIONS=4`.

**Done when** `python -m oefm status` shows every product with `verified` = `files` and
`failed` = 0, about 5.96 TB on disk.

### 1.4b eDNA cruise windows ✅ (approved 2026-11-12)
Adds a window from 30 days before to 3 days after every SEUS MBON surface sampling day in the pilot
regions, 2018 to January 2024 (`config/edna_cruise_windows.yaml`, 21 cruises). This gives all 915
surface samples from 2018 on their full 30-day satellite context.
Wait until the 1.4 job has finished (`squeue -u hmp278` shows no `oefm_download`), then:
```bash
git pull
sbatch --account=191001-366746 cluster/inventory.sbatch
# when it has finished:
sbatch --account=191001-366746 --export=ALL,CHAIN=1 cluster/download.sbatch
```
- The inventory only adds the new files; download state is kept. Expect roughly +0.45 TB of
  MODIS/VIIRS/OLCI (estimated from ~0.9 GB per historical day) and a few GB of physical files for
  13 extra days. PACE starts in 2024, so it is barely affected.
- **Check:** `python -m oefm windows | grep -o 'edna_[0-9]*' | sort -u | wc -l` prints 21, and `status` shows the higher
  file counts with 0 failed after the download.
- Regenerate the windows only if the eDNA metadata changes (see `scripts/make_edna_windows.py`;
  the eDNA tables are not on Ptolemy, so this is done on the laptop and committed).

### 1.5 QC ✅
```bash
git pull
sbatch --account=191001-366746 cluster/qc.sbatch
```
Runs, in order: verify physical files → inspect sample files and make maps → observation index →
sensor matchups → HISATZEN/zenith diagnostic → report. No internet needed. Re-running only
processes new files.

Outputs, under `data/`:
- `reports/pilot_acquisition_report.md`, the Phase 1 report
- `reports/inspect/`: per-product structure JSON and maps
- `index/observations.csv`, `counts_by_sensor_region_month.csv`, `multisensor_coincidences.csv`
- `reports/overlap/`: sensor matchup plots
- `reports/zenith/`: HISATZEN diagnostic CSVs and figures

### 1.6 Paste back ✅
See [What to paste back](#what-to-paste-back), row 1.5. Reviewed 2026-11-12: the HISATZEN rule is
applied per sensor (decision log); the QC tables, maps and observation counts raise no blockers.

### 1.7 Re-fetch 8 MUR files ✅ (all 3,290 MUR days cropped in prep v2)
The report lists 8 `mur_sst` files as `failed` with `verify: md5 mismatch` (5.9 GB). Every other
file of all 15 products is verified. A failed file is deleted and fetched cleanly on the next run:
```bash
git pull
squeue -u hmp278                      # nothing else downloading?
sbatch --account=191001-366746 --export=ALL,CHAIN=0 cluster/download.sbatch
```
**Done when** `python -m oefm status` shows `mur_sst` with 3,290 verified and 0 failed.
If the same 8 fail again, the checksum in the manifest is probably stale (PO.DAAC republished the
files after our inventory). Refresh it, then download again:
```bash
sbatch --account=191001-366746 --export=ALL,PRODUCTS="mur_sst" cluster/inventory.sbatch
# when it has finished:
sbatch --account=191001-366746 --export=ALL,CHAIN=0 cluster/download.sbatch
```
and paste `sqlite3 data/manifest/manifest.sqlite "SELECT filename,last_error FROM granules WHERE product='mur_sst' AND status!='verified'"`.
This does not block Phase 2 work (MUR is cropped in 2.2; 8 missing days would only be gaps).

---

## Phase 2: preprocessing and pilot experiments (2.0–2.4 built; the rest 🛠)

Briefs: `docs/phase2_instructions.md` holds the original brief, its storage revision, and the
physics/nutrient revision with your three adjustments (Florida metabarcoding replaces Bio-GO-SHIP;
nutrient supervision kept; Florida SaWS for Sargassum). Below is the planned order. Each step gets
exact commands once it is built and tested locally. 1.5 has run and been reviewed (2026-11-12), so Phase 2 can start.

### Running 2.0–2.5a on Ptolemy

**P.0, once (new dependency `zarr`; rerun before 2.10 because `scikit-learn` was added for the probes):**
```bash
git pull
sbatch --account=191001-366746 cluster/setup_env.sbatch
```
**Copy the private evaluation points once** (video MaxN locations are kept out of the public repo):
```bash
# on your laptop, from multimodal_seusmbol/ocean_ecology_foundation_model
scp config/eval_points_private.csv hmp278@ptolemy-login-2.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/config/
```
Without it, 2.4b still runs on eDNA, SFER and CRCP.
**Then a short trial** (first 40 files of crop and of tiles, ~10 min), to check speed and output before the full run:
```bash
sbatch --account=191001-366746 --export=ALL,LIMIT=40 cluster/prep.sbatch
```
Paste back: `tail -40 logs/oefm_prep_<id>.out` (and `.err` if it failed).
Trial ✅ (job 116101: 36 tiled, 4 empty, 0.6 s per granule on 12 workers).
**Then the full run** (the trial's outputs are reused; it continues where the trial stopped):
```bash
git pull
sbatch --account=191001-366746 cluster/prep.sbatch
```
Runs layout → grid → crop → tiles → examples → evalcover → physics → sequences. 24,335 granules at
0.6 s on 12 workers ≈ 4 h; crops and physics are minutes to an hour. Resumable: resubmit the same
command after a crash or the 48 h limit. Only `data/processed/` is written. Expected size:
~200 GB of tiles (OLCI ~31 MB per granule dominates), ~15 GB of physical crops, ~3 GB of physics.
If you already started a full run before pulling 2.5, add the new steps afterwards with
`sbatch --account=191001-366746 --export=ALL,STEPS="evalcover physics sequences" cluster/prep.sbatch`.
Run 1.7 (MUR re-fetch) first if you can; otherwise the 8 missing MUR days are cropped on a later re-run.

Outputs, under `data/processed/regional/`:
- `processing.sqlite`: every output with its raw sources (sha256), git commit, parameters, transformations
- `physical/<product>/<year>/*.nc`: cropped physical files, values and encoding unchanged
- `tiles/v2/grid/`: `tiles.csv` (272 tiles, fixed IDs like `X+05Y-07`), `static.zarr.zip` (lon/lat/GEBCO depth per cell), `grid.json`
- `tiles/v2/<product>/<year>/<granule>.zarr.zip`: one per overpass (layout in `oefm/tiling.py`)
- `tiles/v2/index/tile_observations.parquet` (the loader's entry point), `summary_by_product.csv`,
  `eval_coverage.csv` and `eval_coverage_summary.csv` (2.4b), `sequence_summary.csv` (2.5)
- `tiles/v2/physics/physics_daily.zarr`: daily physical fields on an 8 × 8 coarse grid (14.4 km) spanning 3 × 3 tiles around each tile (2.5a)
- `tiles/v2/examples/*.png` with `*_panels.csv` (2.4)

### After prep.sbatch: 2.6 nutrient targets and 2.7 evaluation sets ▶️ (step A of "What to run now")

Run these once the full `prep.sbatch` has finished (it writes the tile index and `eval_coverage.csv`).

**1. Copy the evaluation targets from the laptop** (built 2026-11-12 with
`python scripts/make_eval_targets.py --root ..`; they hold labels, so they stay out of the repo):
```bash
# on your laptop, from multimodal_seusmbol/
ssh hmp278@ptolemy-login-2.arc.msstate.edu mkdir -p /scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data/processed/regional/eval
scp eval_targets/* hmp278@ptolemy-login-2.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data/processed/regional/eval/
```
What is in them (all fitted on training labels only; label split per `training.partitions.labels`):

| File | Samples (train / test) | Targets |
|---|---|---|
| `edna_16S.csv.gz` | 913 (730 / 183) | NMF k = 5, 10, 15, 20 (refitted on 2018–2023 only; 5,152 ASVs pass the ≥ 2% training-prevalence filter); 10 Hellinger PCs; 20 dominant genera. Covariates, not targets (since 2026-11-20): `seq_element_frac`, `seq_log10_input_reads` (used by the probes), `seq_n_replicates`, `seq_log10_table_reads`, `seq_platform`, `seq_runs` |
| `edna_18S.csv.gz` | 913 (730 / 183) | same; 7,148 ASVs kept |
| `sfer.csv.gz` | 3,174 (2,709 / 465) | PO₄, NO₃, Si, fluorometric Chl |
| `fish_crcp.csv.gz` | 3,018 (1,961 / 1,057) | presence and log1p count of the 20 most prevalent training species |
| `fish_maxn.csv.gz` | 3,805 (3,189 / 616) | MaxN of the 10 Granite species (month-precision dates) |

Plus `*_nmf_k*_components.csv.gz` (ASV loadings) and `fit_info.json` (settings, kept ASVs, genera, species).

**2. Nutrient targets and the evaluation join** (a download job: nothing else may be downloading, including 1.7):
```bash
git pull
squeue -u hmp278
sbatch --account=191001-366746 cluster/targets.sbatch
```
Runs: inventory of `pisces_nutrients` (daily surface PO₄/NO₃/Si, reanalysis 202406 to 2026-08-31,
then the forecast product 202311) → download (monthly domain subsets, a few GB) → `oefm targets`
(per tile and day, log + z-score from the training partition) → `oefm evalsets`.
Outputs: `tiles/v2/targets/pisces_daily.zarr`; `processed/regional/eval/matched/*.csv.gz` and
`matched/summary.csv` (per dataset × label split: samples, with usable optical data, with ≥ 1 and ≥ 2
usable PACE observations, years).
Paste back: `tail -40 logs/oefm_targets_<id>.out` (includes the summary table).

**3. Then Stage 1 (2.8+):** see "Running Stage 1 on Ptolemy" below.

### 2-I Data preparation

| # | Step | Needs | Runs on | Status |
|---|---|---|---|---|
| P.0 | Rebuild the Python environment (adds `zarr`) | – | service | ✅ |
| 2.0 | `data/processed/regional/` and `data/processed/global/` (global stays empty), plus a processing manifest (source files, code version, subset, transformations) | – | service | ✅ prep v2 (116124) |
| 2.1 | Final QC policy: hard rejects per sensor, HISATZEN as a tag (not for MODIS), 665 nm angle weights from 45°, a strict subset for spectral evaluation, SFREFL rules kept separate | 1.5 reviewed ✅ | – | ✅ in `config/pilot.yaml` (`processing.qc`), applied by 2.3 |
| 2.2 | Regional crops of MUR and the other physical fields, with a context margin (raw global files kept) | 1.4 | service | ✅ prep v2 (116124) |
| 2.3 | Tile grid (38.4 km tiles, 32×32 at 1.2 km, OLCI 128×128 at 300 m, local equal-area projection, fixed tile IDs) and per-overpass gridding to Zarr | 2.1 | service | ✅ prep v2 (116124) |
| 2.4 | Visual check: a few multisensor tile examples | 2.3 | service | ✅ prep v2 (116124) |
| 2.4b | Which evaluation samples have usable PACE (and OLCI/MODIS/VIIRS) pixels, per dataset and year | 2.3 | service | ✅ prep v2 (116124) |
| 2.5a | Physics cube: daily SST, SST error, wind u/v/speed, precipitation, ADT, SLA, geostrophic u/v, surface current u/v on a coarse grid around every tile; GEBCO depth static | 2.2 | service | ✅ prep v2 (116124) |
| 2.5 | Loader (`oefm/loader.py`): causal 30 d / retro ±15 d, physics lookback 90 d, lengths 8/16/24, five masking types; temporal, geographic and label partitions, sensor set and PACE visibility all configurable without rebuilding (config `training`) | 2.3 | service | ✅ built and tested; `sequences` reports what each split contains |
| 2.6 | PISCES nutrient targets (PO₄, NO₃, Si), regridded to the tiles **as targets only**, never encoder inputs: download (config `targets.pisces_nutrients`), then `oefm targets` | 2.3 | service | ✅ (116167) |
| 2.7 | Evaluation datasets, each matched to tiles and times, with grouped splits fixed before training (see [docs/evaluation_inventory.md](docs/evaluation_inventory.md)): Florida 16S/18S on the shelf and Keys (NMF components, dominant taxa, composition), SFER nutrients and fluorometric Chl, reef fish (CRCP, video MaxN). Label splits from `training.partitions.labels`; **target preprocessing (Hellinger, NMF, feature selection) refitted on training labels only** (the existing NMF exports used all samples, so they are not reused for the test). Sargassum and HPLC are optional and must not delay Stage 1. Targets built on the laptop (`scripts/make_eval_targets.py`), joined on Ptolemy (`oefm evalsets`) | 2.3 | laptop + service | ✅ (116167) |

### 2-II Stage 1: choose the optical objective (optical inputs only, matched data and capacity)

| # | Step | Runs on | Status |
|---|---|---|---|
| 2.8a | Frozen training statistics: reflectance transform curves and the PACE heritage ridge (`oefm normstats`, last step of `prep.sbatch`) | service | ✅ prep v2 (116124) |
| 2.8b | GPU environment (`setup_gpu_env.sbatch`), then `gpu_check.sbatch` | service, gpu-a100 | ✅ |
| 2.8c | Benchmarks: arms × sequence length 8/16/24 × per-GPU batch (`benchmark.sbatch`) | gpu-a100 | ✅ L16, batch 32 |
| 2.9 | Train **A** masked reconstruction, **B** JEPA + SIGReg, **C** B + PACE spectral residual (`train.sbatch`, same steps for each) | gpu-a100 | ✅ all three at step 30,000 |
| 2.10 | Compare: collapse checks and effective rank, PACE spectral retention (frozen encoder + identical decoder, error by wavelength), frozen-embedding probes on 2.7, training behaviour | gpu-a100 | ✅ 116376 (SFER probes rerun: F2 ✅) |
| 2.10b | Robustness: test-year rotation, bootstrap intervals, PACE-era visible vs dropped, input retention, amplitude test on trained weights (`--steps robust amplitude`, `oefm/model/robust.py`) | gpu-a100 | ✅ G 116439: B/C fail amplitude |
| 2.10c | Focused tests (`--steps focused`, `oefm/model/focused.py`): PACE-era phytoplankton groups vs NASA MOANA (`oefm/moana.py`), ±1/±3 d windows; fish added value over habitat (Poisson ridge, 90-day seasonal window) | gpu-a100 (+ `moana` on service) | ✅ G0, G (causal/retro); all windows in I |
| 2.9b | **Stage 1.5, arm D** (design document fork 2, hybrid JEPA + light reconstruction): arm C + arm A's band decoder at ν = 0.1 and 0.3, + amplitude term κ = 0.1 | gpu-a100 | ▶️ H, then evaluate all five (I) |
| 2.11 | **Pick the Stage 1 winner** (reconstruction is kept if it beats JEPA). You decide; recorded in the decision log | – | ⏳ after G–I (A leads so far) |

### Running Stage 1 on Ptolemy (2.8–2.9)

Model: `oefm/model/` (design document v1: "Ocean Foundation Model Design Decisions.md"); settings
`config/train_stage1.yaml`. ~41 M parameters per arm (A 40.1 M, B 41.4 M, C 41.8 M; D = C + A's
decoder and its own query embeddings). Tested locally on
CPU with the smoke tiles (all three arms train, resume and benchmark); not yet run on GPUs.

**0a. ✅ Done (116106 → 116124). If prep stopped with "database or disk is full" (job 116106):** check quotas with errors visible,
free the superseded data, compact the manifest, resubmit:
```bash
git pull
mmlsquota -u hmp278 --block-size auto; mmlsquota -g ngi --block-size auto     # paste these
rm -rf data/processed/regional/tiles/v1 data_smoke                             # superseded (v1) and the step-1.1 test copy
source cluster/env.sh && python -m oefm processed --prune-version v1           # removes v1 records, VACUUM
sbatch --account=191001-366746 cluster/prep.sbatch                             # continues where it stopped
```

**0. ✅ Done (job 116124). Re-run the data preparation (tiles are now v2, see the decision log):**
```bash
git pull
squeue -u hmp278                                   # cancel a still-running prep job first: scancel <id>
sbatch --account=191001-366746 cluster/prep.sbatch
```
The physical crops are reused; tiles, grid, index, coverage, physics, sequences and the new
`normstats` step (2.8a) are rebuilt under `data/processed/regional/tiles/v2/` (~4–5 h). When it has
finished, the old `tiles/v1/` can be deleted (`rm -rf data/processed/regional/tiles/v1`). Then rerun
`targets.sbatch` with `STEPS="build evalsets"` if it already ran (the PISCES download is reused).

**1. GPU environment, once** (Python 3.12 + PyTorch 2.6 / CUDA 12.4 + all of `requirements.txt`, so
the same environment also extracts embeddings and runs the probes; the Python 3.14 environment stays
for the data pipeline):
```bash
sbatch --account=191001-366746 cluster/setup_gpu_env.sbatch
# when it has finished:
sbatch --account=191001-366746 cluster/gpu_check.sbatch     # a few minutes on 4 A100s
```
Paste back `tail -30 logs/oefm_gpucheck_<id>.out`: driver, bf16 attention, NCCL all-reduce (expect 10),
one tiny benchmark per arm.

**2. Benchmarks** (design document "Required benchmarks"; 27 configurations × 200 steps, several hours):
```bash
sbatch --account=191001-366746 cluster/benchmark.sbatch
```
Paste back the summary table at the end of `logs/oefm_bench_<id>.out` (throughput, peak memory,
loader wait, projected hours per arm). I then set `per_gpu_batch`, `length` and `steps` (equal for
all arms) in `config/train_stage1.yaml`.

**3. Training, one job chain per arm** (after the benchmark values are committed):
```bash
git pull
sbatch --account=191001-366746 --export=ALL,ARM=A,CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=B,CHAIN=1 cluster/train.sbatch
sbatch --account=191001-366746 --export=ALL,ARM=C,CHAIN=1 cluster/train.sbatch
```
(4 GPUs each; the QOS allows 4 A100s per user, so they queue one after another.) Each job saves before
48 h and the chain resumes from `data/runs/stage1_<ARM>/checkpoint.pt`. Paste back
`tail -5 data/runs/stage1_<ARM>/log.jsonl` now and then (losses per modality, SIGReg, effective rank).

### 2-III Stage 2: environmental information (starting from the winner)

| # | Step | Runs on | Status |
|---|---|---|---|
| 2.12 | **Physics**: physical fields as inputs, with modality dropout so the model can be evaluated with and without them | gpu-a100 | 🛠 |
| 2.13 | **Nutrient targets**: optical inputs plus a small auxiliary head predicting PISCES PO₄/NO₃/Si (configurable loss weight) | gpu-a100 | 🛠 |
| 2.14 | **Physics + nutrient targets** | gpu-a100 | 🛠 |

### 2-IV Evaluations (frozen embeddings, all six configurations, the same fixed splits)

| # | Evaluation | Status |
|---|---|---|
| 2.15 | **Florida metabarcoding:** per NMF component (16S and 18S), dominant taxa, overall composition. Splits grouped by station and by cruise/time. Baselines: metadata only, direct physical variables, Granite. Per-component gains, so it is visible which components benefit from physics vs nutrient supervision. Measured SFER nutrients as an independent target | 🛠 |
| 2.16 | **Sargassum (optional, blocked on data):** the 7-day forecast first (inputs end before the target week), against persistence, seasonal climatology and current-driven transport; same-period detection second. A separate Sargassum evaluation region if needed; SaWS never enters pretraining | ❌ needs numerical SaWS grids from USF |
| 2.17 | **Fish (CRCP Keys, video MaxN shelf/Keys) and pigments:** optical-only vs physical-only vs combined. SFER fluorometric Chl is the main phytoplankton target; HPLC only if SeaBASS adds enough | 🛠 |
| 2.18 | OLCI 300 m branch proof of concept vs upsampled 1.2 km | 🛠 |
| 2.19 | Consolidated report on the six configurations: failure cases, negative results, recommendation, questions for Andre | 🛠 |
| 3.1 | **Bio-GO-SHIP corridors:** `config/biogoship.yaml` (50 zones, 377 boxes, ~13,400 tiles), zoned grids and tiling (`oefm/grid.py`, `oefm/tiling.py`) | ✅ built; J1–J3 ▶️ |
| 3.4 | **Bio-GO-SHIP metagenome benchmark** vs Granite (`oefm/model/biogoship.py`): reproduction check, paired benchmark on the 1,215 tiles with Granite rerun on the same tiles, PACE-era subset, extended set (1,977 samples, HiSeq as a third platform level), per-KO and per-cruise comparison | ✅ built; J4 after J3 |
| 3.5 | Retrain the 2.11 winner on Florida + corridors, rerun 3.4 | 🛠 after 2.11 |

Storage rule (Phase 2 storage revision): `data/raw/` is the immutable archive shared by every
dataset. Regional and global processed data live in separate directories, and each records the raw
files, code version, subset and transformations it was built from, so it can be regenerated
without re-downloading.

---

## Decision log

### J5: Florida + Bio-GO-SHIP corridors, first run's choices (2026-12-08, may change)
**Your decision:** train arm A on Florida + the corridors now (not after stage 2), optical only like
v3_A_s1; see how this works first. Choices made for the first run (j5_A_s1), each open to change:
- **Sampling 50 / 50 by domain** (`training.domain_share`; `scripts/make_j5_config.py --share-biogoship`).
  Natural proportions would give the corridors ~98 % (12,251 vs 293 tiles).
- **Geographic hold-out on the corridors too** (blocks drawn per domain; Florida's identical to v3_A_s1):
  7,666 train / 2,534 geo_test / 2,051 buffer corridor tiles, i.e. 37 % of corridor imagery unused.
  Benchmark samples: 1,188 on training tiles, 389 held out, 349 buffer. Kept for this run to separate
  learning the open ocean from memorising places. **Your note: the full global training will use all
  tiles and hold out none.**
- **Training years 2018-2025 as for Florida**: the five pre-2018 cruises (389 samples) are seen only
  through the 2024-2025 seasonal windows (a second seen / unseen contrast).
- **No speed benchmark first**; the training log's loader wait is the check (v3_A_s1: 22.8 %).
- **Physics on the corridors waits (your decision 2026-12-09):** a simpler physics set may come out of
  the Florida P results; build the corridor physics cube after that.

### Stage 2 on A: P / N / PN (decided 2026-12-03, before any stage-2 result)
**Your decisions.** Stage 2 builds on arm A (masked reconstruction). The design's stage-2 arms D / E / F are
renamed **P** (physics input), **N** (nutrient decoder), **PN** (both): "D" is the stage-1.5 hybrid.
- **Dropped (JEPA-only):** SIGReg, the predictor, E2, the PACE residual guard. A reconstructs PACE directly.
  No sensor-invariance term (the MODIS-only transfer test: shift cost 0.01-0.03 on eDNA).
- **N, nutrient decoder:** an auxiliary LINEAR head (one hidden layer only as a fallback) predicting PISCES
  phosphate and nitrate (log, z-scored from the training partition) from E1 at the target date, E1 pooled
  over each coarse cell's footprint (8 x 8 fine cells of the 4 x 4 PISCES grid per tile). Never an input.
  Two weights, "small" and "moderate" (nominal 0.1 and 0.3), scaled by the measured starting ratio of
  nutrient loss to reconstruction loss so they mean that relative to reconstruction.
- **P, physics input only (never reconstructed):** SST, sea level and currents, winds, precipitation and
  mixed-layer depth (tagged as modeled; the 30-day maximum MLD was the most consistent signal in R24-R27).
  Modality dropout, so P is scored with and without physics.
- **Order:** v3 loader -> A on v3 with two seeds (in parallel if the GPUs allow; the seed spread is the
  noise floor) -> P, N, PN. MUR and PISCES tiling into catalog_v1 and the P / N / PN code are built while
  the A baselines train.
- **Evaluation standard:** held-out stations (siteout) and held-out 0.5 degree blocks (blockout) are the
  primary test, causal windows, against the location-and-season baselines; plus >= 75 % of held-out cruises.
- **Decision rule (fixed now):** an arm is kept only if its gain over baseline A on siteout and blockout
  exceeds the seed-to-seed spread of the two A baselines, holds in >= 75 % of held-out cruises, and beats
  the location-and-season baselines. Control = baseline A plus seed variance; a shuffled-target training
  run only if a gain is marginal.
- **P control, physics added downstream (your decision 2026-12-03):** `scripts/physics_features.py` reads
  each physics variable at the sample (sample day, 30-day mean, 30-day maximum MLD) from the v3 cube. P is
  compared with `<A>/e1+physics/all` (and `physics/all` alone is the design's "direct physical variables"
  baseline). If A + downstream physics matches P, pretraining with physics adds nothing a user could not
  add at the end; if physics fields matter a lot either way, they are still offered to users, and building
  them in from the start may be simpler to ship (your note) - decided on the results.
- **Embeddings are per sample, not per tile:** E1 is averaged over the 3 x 3 cells (~3.6 km) around the
  sample's own 1.2 km cell, from a context spanning the 38.4 km tile; physics tokens are per 9.6 km coarse
  cell. Samples in one tile on one day share an embedding only when within a few km. Final tile sizing is
  still open (your note).
- **Your note (2026-12-04): modeled nutrients ~ measured in the open ocean, often poor at the coast.**
  Consequences for N: the PISCES targets are least trustworthy on the shelf and in the Keys, where most
  eDNA and SFER stations are, so N may teach E1 the model's coastal errors. Checks to run with L5:
  (a) PISCES vs measured SFER PO4 / NO3 at the SFER samples by depth class (scripts/pisces_features.py
  gives PISCES at each sample; no training needed), (b) the residual-phosphate test and the N gains split
  into shelf vs offshore. If PISCES is poor on the shelf, options are down-weighting the nutrient loss by
  depth / distance to coast, or training N on offshore cells only.
- **N is never scored against PISCES** (circular). Its readouts: measured SFER nutrients, eDNA, and the
  residual-phosphate test (does adding PISCES phosphate to E1 still improve the eDNA / SFER probes? It
  should help less if N worked): the cleanest readout of whether the decoder put nutrient information in E1.
- **Your decision (2026-12-08), after N1 and the coastal check:** the N decision stays open until the
  queued runs finish (N3, P, A seed 2, the residual-phosphate test, the J4 rescore). **No further N runs and
  no PN until these findings are reassessed.** Evidence so far: PISCES does not track measured SFER PO4 / NO3
  at any shelf depth (Spearman 0.03 / -0.16); N1 gains on eDNA are small (+0.007 / +0.004); on Bio-GO-SHIP
  N1 raises C but lowers the prokaryote targets (your earlier Bio-GO-SHIP study: PO4 / NO3 helped
  urea / phosphatase genes, hurt other taxa and genes). Your preference for the next environmental
  information is **more physics rather than nutrients**: temperature, flow (currents, waves), ocean depth.
  P already has SST, currents (geostrophic and total), winds, sea level, precipitation, MLD and GEBCO depth;
  not yet in: waves (e.g. CMEMS GLOBAL_MULTIYEAR_WAV_001_032 significant wave height / period), subsurface or
  bottom temperature and salinity (GLORYS). Temperature should be in every model whatever N shows
  (Bio-GO-SHIP: in-situ temperature alone explains 11.2 % of all KOs; E1 has none). For J4 / J5, P needs
  the physics cube on the Bio-GO-SHIP corridors (only pilot_florida_gulf is built).
- **Your decision (2026-12-09): N is dropped.** P/N nutrients look like a dead end and PISCES is not
  trusted to be accurate enough to put into the model, so no further N runs (no N1 / N3 repeats) and no
  PN. N3 is still evaluated (L5d, already submitted) to close the record. **Seed-repeat runs (the two-seed
  spread) only for finished products**, not for intermediate arms: v3_A_s2 is not needed now.
- **Later (documentation for users):** figures of the MODIS-only transfer result, and more tests once the
  model is further along.

### Tiling v3: download, tile, delete; fixed global catalog (2026-11-24, agreed, being built)
**Your decision.** Raw granules are deleted once their tiles are verified, so tiles keep everything
that would otherwise need a redownload; design choices (flag policy, transform, normalisation,
windows, sampling) move to the loader.
- **Coverage:** every tile a downloaded granule touches (full swath), full resolution. Tiles under
  1 % valid cells store no arrays; every overpass is still recorded (an overpass index separate from
  the stored-tile index, so the loader never reads the large one). If storage runs short, delete
  whole tiles, never resolution.
- **catalog_v1 (fixed, versioned, definition stored with the tiles):** 15° latitude bands split
  into ~1,700 km zones, each its own LAEA (< 0.5 % distortion), ~180 zones plus polar caps; tile ID
  `<zone>:X…Y…` is permanent. Border tiles belong to both zones; a point (and every label matchup)
  uses the tile of its own zone, chosen from its lat/lon. The Gulf crosses 30° N, so the pilot
  exercises borders.
- **Per cell:** Rrs (all bands) = mean over pixels with valid Rrs, no flag mask, re-quantised to the
  granule's own int16 scale/offset (≤ half a source step; float sources stay float); l2_flags OR plus
  the share of pixels with each of the 32 bits; a clean mean (each product's current training mask)
  only in mixed cells; sun zenith/azimuth (computed), sensor zenith/azimuth (reconstructed); time;
  pixel count; FLH, chlor_a, Kd_490 where present; PACE SFREFL rhos; PACE_OCI_L2_BGC chlorophyll and
  carbon/pigment fields (product to add). OLCI at 300 m only (1.2 km built in the loader).
- **Gridded products:** MUR (and other gridded fields) tiled into catalog_v1, global daily files
  then deleted.
- **First check:** `scripts/flag_fill_check.py`: which flag bits co-occur with fill Rrs in standard
  L2 files (if HISATZEN / STRAYLIGHT / COCCOLITH pixels are filled, those policy choices cannot be
  applied from these files).
- **Order:** build + test; re-tile Florida raw into v3; keep the v2 tiles until stage 1, 1.5 and
  2.11 are done; delete Florida raw only after v3 is verified; Bio-GO-SHIP and later regions via
  download-tile-delete (tiles only). Before stage 2, retrain the stage-1.5 winner on v3 as the
  stage-2 baseline (no mixing of v2 and v3 tiles).
- **Flag/fill check (2026-11-24, 2 Florida granules per product, every 4th scan line).** Rrs is
  fill in every band for 100 % of pixels with ATMFAIL, CLDICE, LAND, HILT, NAVFAIL (OLCI),
  BOWTIEDEL (VIIRS), SEAICE, and 99.7 % with HISOLZEN (VIIRS-J1): these are baked in by NASA's
  processing, and all are hard-mask flags already. Pixels with HISATZEN (4–12 % valid), STRAYLIGHT
  (15–81 % valid), HIGLINT/MODGLINT (9–50 % valid), COASTZ, HIPOL, ATMWARN, LOWLW, MAXAERITER, CHLFAIL
  and COCCOLITH (≥ 99.8 % valid) keep Rrs values, so those parts of the policy can be deferred (the
  co-occurrence with fill reflects coincident clouds/land, not filling: none reaches 100 %). Pixels with
  no bit set are never fill. Data types: every Rrs (incl. PACE) is int16, scale 2e-6, offset 0.05;
  Kd_490, nflh, aot, angstrom, pic, poc, par int16; chlor_a and PACE avw float32; PACE Rrs_unc int16.
  PACE AOP has nflh, aot, angstrom, avw, Rrs_unc but no chlor_a / Kd_490 (BGC product). PACE SFREFL
  rhos is float32 and kept nearly everywhere (fill only with HILT 70 %; CLDICE 3 %): cloudy cells do
  not compress away, so full-swath SFREFL tiles are about raw size unless quantised or cloud-masked.
  Tables: data/reports/flag_fill_check*.csv.
- Blocked meanwhile: the /scratch data pool returns ENOSPC for large writes (2026-11-24; reads work).
- **K1 trial (job 116488, 2026-11-24, 3 Florida granules per product, raw kept).** All 24 done,
  0 failed, 16.1 s per granule wall with 12 workers (all of Florida, 24,335 granules: ~109 h); SFREFL clipped 1,142 cell-band values to the int16 range (rhos outside -0.055..1.255;
  about 2e-6 of the stored values). Stored tiles / overpasses (tiles under 1 % valid not stored):

  | product | stored tiles | overpasses | MB per granule (tiles) | MB per granule (raw) | tiles / raw | KB per tile | Florida extrapolated |
  |---|---|---|---|---|---|---|---|
  | modisa_oc | 3,410 | 10,428 | 34 | 34 | 1.00 | 30 | 140 GB (4,166 granules) |
  | olcia_efr_oc | 1,932 | 3,573 | 207 | 243 | 0.85 | 321 | 460 GB (2,221) |
  | olcib_efr_oc | 2,200 | 3,567 | 244 | 249 | 0.98 | 333 | 520 GB (2,129) |
  | pace_oci_aop | 4,126 | 12,235 | 465 | 215 | 2.17 | 338 | 826 GB (1,776) |
  | pace_oci_sfrefl | 4,671 | 12,235 | 167 | 760 | 0.22 | 107 | 296 GB (1,776) |
  | viirsj1_oc | 8,103 | 15,827 | 66 | 88 | 0.75 | 24 | 326 GB (4,930) |
  | viirsj2_oc | 7,943 | 15,841 | 63 | 76 | 0.83 | 24 | 155 GB (2,451) |
  | viirsn_oc | 8,268 | 15,914 | 67 | 84 | 0.80 | 24 | 326 GB (4,886) |
  | **total** | | | | | | | **~3.0 TB (raw ~4.0 TB)** |

  Trial total 3.7 GB. Granule counts are the v2 tiling counts (done + empty); raw MB per granule
  comes from the Florida inventory; 3 granules per product, so expect roughly ±30 %. The earlier
  estimate (1.1–1.7 TB) was about 2x too low. Except for SFREFL, tiles take about the raw size,
  so download-tile-delete saves ~25 % overall. The same ratios applied to Bio-GO-SHIP (~10.2 TB raw
  without SFREFL, 7.6 TB SFREFL) give ~12–14 TB of tiles. Next: per-array breakdown
  (`scripts/v3_size_breakdown.py`, step K1b) before K2.
- **Size cuts (2026-11-24, your decision: they lose nothing the model or the evaluations use).**
  1. Single-layer fields: only `processing.v3_store.extras`, i.e. nflh, chlor_a and Kd_490 (baselines;
     PACE AOP has only nflh), and for PACE BGC chlor_a, carbon_phyto and poc. Check this list against
     the BGC file at K3. Every other field the file had is named in the store attrs
     (`fields_not_stored`).
  2. flag_share (already uint8 x 255) only for the 15 bits a policy can use
     (`processing.v3_store.flag_share_bits`: HISATZEN, STRAYLIGHT, HIGLINT, MODGLINT, HIPOL, COASTZ,
     ATMWARN, MAXAERITER, LOWLW, ABSAER, COCCOLITH, TURBIDW, OPSHAL, CLDICE, LAND); bits that always
     come with fill Rrs (ATMFAIL, HILT, NAVFAIL, BOWTIEDEL, SEAICE, HISOLZEN) and unused ones are dropped.
     flags_or keeps the full 32-bit word (uint32). Read with `tiling3.flag_share_of(group, name)`.
  3. Storage: zstd level 9, per array the better of byte shuffle and bit shuffle, chunks of whole
     tiles up to ~1 MB uncompressed. Lossless.
  4. Sun zenith/azimuth not stored; the loader computes them from tile_time + dt and the cell centres
     (`tiling3.cell_solar_angles`). Sensor angles stay int16 in 0.01°.
  Synthetic tiles: the prediction from old stores (45 % of the old size) matched the new stores.
- **SFREFL keeps cloud pixels (2026-11-24, your decision).** Cloud-flagged pixels are kept, and the
  loader decides from the CLDICE flag share, as for Rrs: dense Sargassum can trip the cloud mask, and
  SFREFL is there mainly for floating seaweed. Dropping them at tiling would be irreversible once raw
  is deleted. Land pixels stay dropped. The int16 range widens to scale 4e-5, offset 1.2
  (-0.11..2.51; half a step 2e-5, well below the sensor noise), so bright cloud is not clipped. If
  storage becomes a concern, decide then.
- **K1b, size rules + SFREFL clouds kept (job 116510, 2026-11-24, same 3 granules per product).**

  | product | MB per granule K1 → K1b | x | tiles / raw | Florida | largest fields (share of bytes) |
  |---|---|---|---|---|---|
  | modisa_oc | 34 → 17.0 | 0.50 | 0.51 | 71 GB | refl 0.49, chlor_a 0.12, refl_clean 0.08 |
  | olcia_efr_oc | 207 → 134.4 | 0.65 | 0.55 | 299 GB | refl 0.61, chlor_a 0.13, refl_clean 0.10 |
  | olcib_efr_oc | 244 → 163.0 | 0.67 | 0.66 | 347 GB | refl 0.63, chlor_a 0.13, refl_clean 0.08 |
  | pace_oci_aop | 465 → 369.8 | 0.80 | 1.72 | 657 GB | Rrs_unc 0.47, refl 0.46, refl_clean 0.05 |
  | pace_oci_sfrefl | 167 → 309.2 (clouds now kept) | 1.85 | 0.41 | 549 GB | refl 0.97 |
  | viirsj1/j2/n | 66/63/67 → 30.0/29.4/30.1 | 0.45–0.47 | 0.34–0.39 | 148/72/147 GB | refl 0.39–0.40, chlor_a 0.18–0.19, flag_share 0.06–0.08 |
  | **total** | | | | **~2.3 TB (K1 3.0 TB; raw 4.0 TB)** | |

  SFREFL stored tiles doubled (4,671 → 9,292) because cloudy tiles now pass the 1 % rule.
  Bio-GO-SHIP at these ratios: ~6.8 TB without SFREFL + ~3.1 TB SFREFL ≈ 10 TB.
  Timing 59.5 s per granule wall (K1 16.1 s), from zstd level 9: level now a setting
  (`processing.v3_store.zstd_level`), chosen from `scripts/v3_codec_bench.py` (K1d). Compression
  now runs single-threaded inside each worker (blosc threads off).
- **Further cuts (2026-11-24, your proposals).**
  - Cloud/land tile rule: a tile observation is not stored when cloud-or-land pixels exceed 75 % of
    its covered pixel weight (`processing.v3_store.cloud_land_rule`, basis `tile`); basis `water`
    (cloud over the non-land weight) is the alternative for coastal tiles (mostly land, with clear
    water near reefs). Every overpass still goes in the index, now with cloud_land_fraction,
    cloud_of_water_fraction and drop_reason. Threshold and basis to confirm from `v3_whatif.py`.
  - PACE Rrs_unc compact: uint8 per band on a log10 scale 1e-6..1e-1 (≤ 2.3 % relative error; 255 =
    fill; `tiling3.decode_unc`), not relative to Rrs (unc / Rrs blows up where Rrs ~ 0; it can be
    computed at load). Kept per band, so it can weight the loss for noisy bands.
  - Swath edge (cells beyond ~60° sensor zenith): not applied; decide from `v3_whatif.py`
    (`max_senz_deg`). It partly reverses keeping HISATZEN pixels.
- **K1d: zstd level and what-if, measured on the K1b stores (2026-11-24).**
  zstd, size relative to level 9 / seconds per granule single-threaded (level 3 → 7 → 9):
  MODIS 1.137/2.5 → 1.062/9.5 → 1.000/71.0; OLCI-A 1.132/4.1 → 1.060/19.2 → 1.000/242.0;
  OLCI-B 1.108/4.1 → 1.051/22.4 → 1.000/242.6; PACE AOP 1.095/10.4 → 1.051/51.6 → 1.000/588.2;
  SFREFL 1.209/3.7 → 1.051/18.1 → 1.000/218.6; VIIRS-J1 1.120/2.4 → 1.048/11.5 → 1.000/120.3;
  VIIRS-J2 1.080/1.1 → 1.028/7.0 → 1.000/58.1; VIIRS-N 1.122/2.0 → 1.055/9.7 → 1.000/118.0.
  **Chosen: level 7** (3-6 % larger than 9, ~1/10 of its time; ~+12 s CPU per granule over level 3,
  ~+1 s wall with 12 workers). chlor_a as int16 log10 (step 1e-4) would be 0.42-0.50 x its float32
  size: MODIS 2.3 → 1.2, OLCI-A 19.6 → 9.6, OLCI-B 28.5 → 13.6, VIIRS 6.6-8.1 → 3.1-3.4 MB per
  granule (~100 GB for Florida): not applied, yours to decide.
  What-if (share of stored tiles / of bytes dropped; tile basis = cloud-or-land of covered weight):

  | product | tile > 0.75 | water > 0.75 | edge senz > 60: cells / bytes / tiles left < 1 % | Rrs_unc |
  |---|---|---|---|---|
  | modisa_oc | 0.311 / 0.089 | 0.293 / 0.082 | 0.107 / 0.092 / 0.097 | |
  | olcia_efr_oc | 0.285 / 0.067 | 0.255 / 0.058 | 0 / 0 / 0 | |
  | olcib_efr_oc | 0.215 / 0.048 | 0.205 / 0.044 | 0 / 0 / 0 | |
  | pace_oci_aop | 0.266 / 0.060 | 0.254 / 0.055 | 0.161 / 0.156 / 0.190 | 0.473 of bytes; uint8 log 0.11 x int16 (max rel. error 0.023, median 0.011) |
  | pace_oci_sfrefl | 0.638 / 0.509 | 0.630 / 0.505 | 0.321 / 0.319 / 0.289 | |
  | viirsj1_oc | 0.175 / 0.041 | 0.164 / 0.036 | 0.193 / 0.206 / 0.218 | |
  | viirsj2_oc | 0.057 / 0.010 | 0.032 / 0.004 | 0.202 / 0.219 / 0.209 | |
  | viirsn_oc | 0.171 / 0.040 | 0.159 / 0.035 | 0.230 / 0.238 / 0.243 | |

  Edge at 55° / 65°: PACE 0.259 / 0.076 of cells, SFREFL 0.424 / 0.194, VIIRS 0.27-0.34 / 0.10-0.12,
  MODIS 0.204 / 0.010. Florida (all manifest granules, at level 9): 2,289 GB now; tile > 0.75 saves
  374 GB; compact Rrs_unc 260 GB → 1,655 GB; edge > 60° ~366 GB more (overlaps the cloud rule).
- **Tile rule (2026-11-24, your decision, replaces the tile/water basis):** drop a tile observation
  when cloud > 75 % of its covered pixel weight, or when it has cloud (≥ 5 %, `min_cloud_for_clear`)
  and clear water (neither cloud nor land) < 25 %. Clear water next to land is kept; land cells hold
  fill Rrs and compress to almost nothing. `processing.v3_store.tile_rule`; overpasses record
  cloud_fraction, land_fraction, clear_fraction, drop_reason. Expected saving close to the tile
  > 0.75 column (most of it SFREFL: ~half its bytes). Florida with this rule, compact Rrs_unc and
  level 7: ~1.7 TB.
- **2026-11-24, your decisions:** no swath-edge cut (`max_senz_deg: null`); chlor_a stored as
  int16 round(log10(v) / 1e-4) (0.023 % relative, range 5.3e-4..1,890 mg m-3; `tiling3.read_extra`
  decodes every extra); ~100 GB less for Florida → ~1.6 TB. Offline jobs (tiling) off `service`.
- **K1e, final settings (job 116522, 2026-11-24, same 3 granules per product):** tile rule
  (cloud > 0.75, or cloud ≥ 0.05 and clear < 0.25), compact Rrs_unc, chlor_a log10 int16, zstd 7, no
  edge cut. 9.4 s per granule wall (28 workers).

  | product | stored tiles (K1b → K1e) | MB per granule (K1 → K1b → K1e) | tiles / raw | Florida |
  |---|---|---|---|---|
  | modisa_oc | 3,410 → 2,454 | 34 → 17.0 → 14.8 | 0.44 | 62 GB |
  | olcia_efr_oc | 1,932 → 1,457 | 207 → 134.4 → 122.3 | 0.50 | 272 GB |
  | olcib_efr_oc | 2,200 → 1,803 | 244 → 163.0 → 151.7 | 0.61 | 323 GB |
  | pace_oci_aop | 4,126 → 3,126 | 465 → 369.8 → 225.2 | 1.05 | 400 GB |
  | pace_oci_sfrefl | 9,292 → 5,371 | 167 → 309.2 → 160.9 | 0.21 | 286 GB |
  | viirsj1_oc | 8,103 → 6,869 | 66 → 30.0 → 27.1 | 0.31 | 134 GB |
  | viirsj2_oc | 7,943 → 7,778 | 63 → 29.4 → 27.8 | 0.37 | 68 GB |
  | viirsn_oc | 8,268 → 7,023 | 67 → 30.1 → 27.2 | 0.32 | 133 GB |
  | **total** | | | **0.42** | **~1.7 TB (K1 3.0 TB; raw 4.0 TB)** |

  Largest fields now: Rrs 42–67 % (PACE 76 %, SFREFL 96 %); PACE Rrs_unc 12.7 % (was 47 %);
  refl_clean 5–11 %; chlor_a 6–10 % (was 12–19 %). Bio-GO-SHIP at these ratios: ~7.3 TB.

### Bio-GO-SHIP as a global downstream benchmark (2026-11-23)
**Your request.** Use the Bio-GO-SHIP metagenome data (instructions from the Granite project
agent, `multimodal_seusmbol/instructions_agent_biogoship.md`) as a robust downstream test, with
Granite as the baseline, the same protocol as the Granite work, and training tiles in the same
general regions.
**Your choices (2026-11-23).** Imagery: each cruise's own window plus two 45-day windows per
corridor in other seasons (estimated 8–10 TB raw). Order: H trains on Florida as planned (2.11
compares arms on the same data); the corridors download in parallel; the 2.11 winner is then
retrained on Florida + corridors.
**Built.**
- Zones: `config.zones` (LAEA centre each), `Region.zone`, per-region `windows`, `extends`
  (inherit pilot.yaml: products, processing, training). `TileGrid(cfg, zone)`, tile IDs
  `<zone>:X+03Y-12`, longitudes wrapped across ±180 (P02-2022, HLY2202-2022 cross the
  antimeridian; HLY2202 reaches the pole). Inventory searches each box only over its own windows.
  Tiling writes one store per granule and zone. The loader looks a point up in every zone.
  Florida is unchanged (same IDs, same geographic blocks; tests).
- Zones are ≤ 1,500 km from their centre (LAEA scale error < 1 %); boxes ≤ 300 km and ≤ 7 days of
  samples, margin 0.3°, never across the antimeridian. Boxes poleward of 85° span all longitudes.
- Imagery at the sample dates enters pretraining (as for Florida: the hold-out is for labels, never
  imagery). The benchmark's leave-one-cruise-out applies to the read-out.
- Tile rule vs Granite (to report with results): Granite = one OLCI 42 × 42-pixel (12.6 km) scene,
  closest clear overpass (median 0.59 d), clear window moved up to 20 km. Here = the 3 × 3 cells
  (3.6 km) at the sample in a 38.4 km tile, up to 16 observations from all sensors within the
  causal 30 d (or ±15 d) window; no relocation. One feature vector per benchmark tile = the mean
  of its samples' embeddings.
- Extended set: samples grouped by the model's input (same cruise, 1.2 km cell, UTC day,
  platform); HiSeq 4000 is a third platform level (pre-2016 cruises and some 2016 samples).
**Not available yet.** P04E-2026 (279 samples, PACE-only cruise): needs the KO pipeline first (ask).
The module-predictability figure (`granite/ko_ceiling.csv`) is not recomputed yet.

### Stage 1.5 results (job 116711, 2026-11-26): D3 meets the 2.11 reopening test; A still leads on eDNA overall

*Moved to RESULTS.md (2026-12-04), verbatim.*

### A vs D3 on eDNA (scripts/a_vs_d3.py on eval_stage1_5/robust_rotate.csv, 2026-11-28)

*Moved to RESULTS.md (2026-12-04), verbatim.*

### Pressure tests (job eval_pressure6, 2026-12-01): the year rotation partly measures site recognition

*Moved to RESULTS.md (2026-12-04), verbatim.*

### D7 (ν 0.7) check (eval_stage1_7, 2026-12-03): D7 = D5; A stays the stage-2 model

*Moved to RESULTS.md (2026-12-04), verbatim.*

### Sensor identity (eval_stage1_7 sensor step, 2026-12-03): E1 tells the sensor apart; A amplifies the gap

*Moved to RESULTS.md (2026-12-04), verbatim.*

### MODIS-only transfer (eval_transfer7, 2026-12-03): the encoder harmonises sensors; A's eDNA lead survives

*Moved to RESULTS.md (2026-12-04), verbatim.*

### Granite benchmark (jobs 116743 tile / 116744 strict, 2026-11-28): Granite does not beat our runs

*Moved to RESULTS.md (2026-12-04), verbatim.*

### G results (job 116439, 2026-11-23): B/C lose amplitude; arm D gets an amplitude term

*Moved to RESULTS.md (2026-12-04), verbatim.*

### Second review: what PACE can see, fish over habitat, two reconstruction weights (2026-11-23)
Built after a second pasted review (steps G0, G, H, I). Code: `oefm/model/focused.py`
(`--steps focused`), `oefm/moana.py` (`targets.sbatch STEPS=moana`), the `WINDOWS` registry in
`oefm/model/evaluate.py`, `phyto_*`/`hab_*` columns in `scripts/make_eval_targets.py`.

- **Phytoplankton targets, not whole-community NMF.** CLR of group read sums (all ASVs, 0.5-read
  pseudocount, one 'other' part). Mean read share over all 913 samples:

| Marker | Group (taxonomy) | Mean share |
|---|---|---|
| 18S | Dinophyceae (Syndiniales parasites are 'other') | 13.4% |
| 18S | Diatoms (Bacillariophyceae, Mediophyceae, Coscinodiscophyceae) | 7.2% |
| 18S | Prasinophytes (Mamiello-, Chloropico-, Pyramimonado-phyceae, Prasino-Clades) | 4.8% |
| 18S | Other Chlorophyta (mostly Trebouxiophyceae, e.g. *Picochlorum*) | 3.3% |
| 18S | Haptophytes | 1.5% |
| 16S | Synechococcus (Cyanobiaceae other than Prochlorococcus, incl. Cyanobium) | 19.7% |
| 16S | Plastid 16S (o__Chloroplast) | 9.6% |
| 16S | Prochlorococcus | 3.5% |

  Metazoa are ~40% of 18S reads, which is why NMF k5 mixes in signal optics can reach only
  indirectly. The phyto family also enters the ordinary probes (2018–2023 → 2024).
- **Sample size for the PACE test.** The review's 459 does not match the data. Per marker there
  are 138 PACE-era eDNA samples (all 2024), 100 with usable PACE in the 3 × 3 cells (±15 d), from
  3 cruises; tighter windows and the MOANA requirement reduce this further. Leave-one-cruise-out
  has 3 folds, so the intervals will be wide. Kept small as advised: 5 (18S) or 3 (16S) targets,
  ridge.
- **Tight matchups.** New windows `retro1` and `retro3` (±1 and ±3 d; eDNA and SFER). The eDNA set
  is surface samples only (as built in 2.7). Caveat found while building this: every window uses at
  most 16 observations nearest the sample (the training length), and the pilot area has several
  products per day, so the nominal ±15 d window may already cover only a few days. The embeddings
  now record the span actually covered (`span_days`), and I prints its median.
- **MOANA baseline.** PACE_OCI_L4M_MOANA v3.2 (OB_CLOUD; the only version in CMR on 2026-11-23),
  daily 4 km files: Prochlorococcus, Synechococcus and picoeukaryote cells/mL (Lange et al.
  2020), domain 85 W–25 E. 3 × 3-pixel median per sample and day, log10(1 + cells) averaged over
  the days in ±1 / ±3 d. Every feature set is scored on the samples that also have a MOANA value.
  Bootstrap within cruises of E1 visible − dropped and E1 visible − MOANA.
- **Fish over habitat.** Habitat covariates enter every model unpenalised:
  - CRCP: survey depth (log10) and habitat type (8 types ≥ 2% of training units; reef type ×
    vertical relief);
  - MaxN: GEBCO depth and distance to shore from the Granite manifest.

  No distance-to-reef layer exists in the repo. CRCP underwater visibility is left out (an in-situ
  optical measurement). The baseline is habitat alone; each feature set adds a penalised block.
- **Count models.** Poisson ridge GLM (Newton; checked against sklearn) on counts. CRCP counts per
  survey unit = expm1 of the log1p targets; MaxN as counts. Features standardised and reduced to
  ≤ 50 PCs fitted on the training labels, the same for every feature set. Metrics:
  - D² (deviance explained vs the test mean; penalises a year-level shift, like R²);
  - D² after rescaling the predictions to the test total (`d2_level_free`: separates CRCP's
    level shift from ranking skill; uses one number from the test labels, so it is a diagnostic);
  - Spearman.

  Official split with bootstrap intervals of the difference to habitat, plus test-year rotation.
- **Longer windows for fish.** `seasonal` = the mean of three causal 30 d windows ending at the
  survey, 30 d and 60 d before it (0–90 d). This keeps the encoder within the time offsets it was
  trained on (±15 d); a single 90 d window would use offsets never seen in training.
- **Optically shallow reefs.** Bottom reflectance contaminates Rrs at CRCP sites. This is printed
  as a caveat, and MaxN (deeper, 10–100 m) is the cleaner fish test. **Fish eDNA (12S):** none in
  `eDNA_data_sources/` (only 16S and 18S), so that suggestion needs new data.
- **Stage 1.5 at two weights.** ν = 0.1 (`stage1_D`) and ν = 0.3 (`stage1_D3`,
  `OVERRIDES="loss.nu=0.3"`, `NAME=stage1_D3`); same steps and data as stage 1.
- **Order:** the amplitude test on trained B/C (G) is read before H is submitted, so that a failure
  can be fixed in the hybrid first. Effective rank is fine for every arm (above).

### Stage 1.5 and robustness checks before 2.11 (2026-11-23)
**Proposed.** A review of the Stage 1 results (pasted 2026-11-23) proposed two things before the
2.11 decision:
- run fork 2 (hybrid JEPA + light reconstruction) as a stage 1.5;
- add uncertainty to the comparisons.

**Built**, with all tests passing (43):
- Arm D, as described in G–I of "What to run now".
- `--steps robust amplitude`.

The review's points, and what the data already say:

- **A keeps optical detail; B/C keep coarse community structure.**
  - B/C beat A on Si (0.40–0.41 vs 0.38–0.39) and NMF k5 (16S C/e1 0.745 vs 0.711; 18S C/e2 0.578
    vs 0.489).
  - The Si margins are 0.02–0.03, on 464 samples from 6 cruises.
  - G's bootstrap and test-year rotation show which of these gaps exceed the noise.
- **B/C below raw reflectance on Chl** (0.56–0.65 vs raw 0.74–0.77).
  - **Collapse:** effective rank at the evaluation samples is not lower for B/C (E1: A 115.9, B
    103.2, C 127.1; E2 about 244). That doesn't rule out a loss of *amplitude* (rank can't see it).
  - **Amplitude test:** the design-document test ran only at initialisation, where it passed. The
    "after training" check was never implemented. It now runs on trained weights (`amplitude`),
    at the token and the E1 level. The E1-level probe also reports the log blue/green ratio.
  - **Information loss:** `retention` measures whether E1/E2/E3 still linearly hold what the raw
    input had. It covers each MODIS band, brightness and the OC3M blue/green ratio, on about
    10,000 evaluation samples with no labels.
- **Judge PACE sensitivity on E1, not E2:** agreed. E2 is a MODIS-band query by design. B/C E1
  barely move either:
  - SFER Chl Δ +0.003 / +0.002 (causal);
  - eDNA PACE-usable subset |Δ| ≤ 0.014.
- **PACE value should show in phytoplankton composition (18S), not Chl.** The existing probes can't
  test this. Every eDNA training sample is from 2018–2023, and all 138 PACE-era samples are in the
  2024 test year (100 with usable PACE, from 3 cruises: WS24139, HG24062, WS24205). A probe trained
  without PACE can't use PACE-specific directions. For the record, the PACE-usable subset (n = 100)
  in `probes.csv` gives dropped → visible:

| 18S family | Window | raw | A/e1 | B/e1 | C/e1 |
|---|---|---|---|---|---|
| NMF k5 | causal | 0.334 → 0.352 | 0.557 → 0.561 | 0.462 → 0.457 | 0.522 → 0.525 |
| NMF k10 | causal | 0.091 → 0.118 | 0.392 → 0.395 | 0.180 → 0.180 | 0.172 → 0.171 |
| PCs | causal | 0.028 → −0.033 | 0.271 → 0.297 | 0.072 → 0.072 | 0.089 → 0.089 |
| NMF k5 | retro | 0.355 → 0.286 | 0.567 → 0.557 | 0.466 → 0.452 | 0.536 → 0.525 |

  Maximum |Δ| over all 16S/18S families and both windows: raw 0.07, A/e1 0.036, B/e1 0.014,
  C/e1 0.011. `pace_era` is the informative version. It trains and scores only on samples with
  PACE, PACE visible vs dropped in both, using leave-one-cruise-out for eDNA (3 cruises, so a
  small test) and 2024 → 2025 for SFER. It includes paired bootstrap intervals for the difference.
- **Uncertainty.**
  - The bootstrap resamples within cruises: the 2024 eDNA test year has only 4 cruises, so
    resampling whole cruises would be degenerate.
  - Rotating the test year covers year-to-year variation: eDNA 2020–2024, SFER 2018–2025, MaxN
    2018–2024, CRCP 2018/2021/2022/2024. Pretraining used no labels, so any label year can be the
    test year.
  - Caveats: training years after the test year are used, and the eDNA NMF/PCA bases were fitted
    on 2018–2023 labels. Both are shared by every feature set.

**Arm D design choices:**
- C (not B) is the JEPA base, because C ≥ B on most probes.
- The decoder has its own mask-token embeddings, so the predictor and E2 are built exactly as in
  arm C.
- ν = 0.1 (design-document default). The loss scales differ (embedding MSE vs MSE of transformed
  reflectance), so the logged `recon` against `pred` will show the actual balance.

**What reopens 2.11:** D (at ν = 0.1 or 0.3) matches A on Chl and PACE retention while keeping
B/C's NMF k5 and Si, and is not behind A on the focused tests: PACE-era phytoplankton groups (E1
visible vs dropped, vs MOANA) and fish added value over habitat. If both D runs trail A on those, A stands.

### Stage 1 results (job 116376, 2026-11-22): arm A (masked reconstruction) leads on every measure

*Moved to RESULTS.md (2026-12-04), verbatim.*

### Stage 1 model: design document v1, with your adjustments (2026-11-12)
**Source.** "Ocean Foundation Model Design Decisions.md" (repo root), "Implementation specification
(v1)", edited on 2026-11-12 to the settled pilot decisions. "Follow fork 1": read as *build the v1
specification* (fork #1 in the table, released embedding E2 or E3 instead of E1, is inference-only
and evaluated in the pilot anyway: E1, E2 and E3 are all implemented). Other forks stay available.
**Built as specified:** SRF-integrated spectral tokenizer; 6 spatial + 4 temporal blocks at D = 512;
predictor 2 + 2 blocks at 384; targets = spatial-stage outputs of hidden observations encoded alone,
no EMA, gradients through targets; SIGReg on targets only; masking modes 40/30/20/10; spectral dropout
20–100% of PACE bands; arm A band-query decoder; arm C ridge-residual decoder; AdamW / cosine / bf16 /
effective batch 128.
**SIGReg** follows the official LeJEPA library code (galilai-group/lejepa, fetched 2026-11-12): 17
points on [0, 5] with doubled trapezoid weights (= [−5, 5]), window exp(−t²/2), × N × world size,
cos/sin means all-reduced separately, slice seed from a step counter synchronised across GPUs,
1,024 slices, λ = 0.05. (The paper's text, its listing and the README differ slightly; the library
code was used.) Unit test: isotropic Gaussian ≈ 1, collapsed > 600.
**Your adjustments (2026-11-12).** You edited the design document in parallel (it arrived as
"Ocean Foundation Model Design Decisions 2.md", a sync-conflict copy); where your text and my
first pass differed, your version was adopted and the code changed to match. The merged document
is the main file; the "2" copy is left untouched and uncommitted.
1. Wavelength generator 340–2300 nm for every view (SFREFL SWIR to ~2258 nm), conditioned on the
   product type (Rrs or rhos); separate normalisation curves per view.
2. Modality balancing: per view group (MODIS Rrs, VIIRS Rrs over all platforms, OLCI Rrs, PACE Rrs,
   PACE rhos; stage 2 adds nutrients and physics), prediction MSE averaged within each group, then
   equal-weight mean over groups; **SIGReg per view group** (groups under 256 tokens pooled), equal-weight
   mean; whole-view masking draws uniformly over the groups present; per-group losses logged. To do:
   inverse-frequency / temperature-scaled weights. Multi-GPU per-group SIGReg uses global sums over a
   fixed group list (exactly the reference statistic when GPUs hold equal token counts; avoids
   mismatched collective calls).
3. Amplitude: **no LayerNorm on the token** (it divided out amplitude: spectrum vs ×2 gave cosine
   0.99995); two amplitude features (mean transformed value, asinh of mean raw reflectance) through
   a small MLP. Unit test at initialisation: 0.5× / 2× copies distinguishable, Rrs vs rhos
   distinguishable, linear probe recovers log amplitude with R² ≥ 0.95 (passes).
4. Quality channels: 9 (HISATZEN plus the eight soft flags).
5. E2: reference = MODIS-Aqua ocean bands; in 10% of sequences a hidden PACE or OLCI observation is
   also a synthetic target SRF-convolved onto those bands (encoded alone at its own Δt); native hidden
   MODIS observations count too. E3 = 1,024 dimensions.
6. PACE ridge from 2024–2025 only (the training split; never 2026).
**Deviations from the v1 text, with reasons:** Δt is added at the temporal stage, not in the
tokenizer (a target token must not depend on t0); SRFs are Gaussian at nominal FWHM (the files carry
no band widths; measured response tables are an easy later swap); the monitoring probe uses SFER
chlorophyll (no matched HPLC; for now fitted at checkpoints, not online); the transform's noise scale s(λ) is the robust spread of
neighbouring-cell differences in training data, fitted smoothly in λ.
**GPU environment:** Python 3.12 + PyTorch (your call: whatever works best). Everything after training
(embedding extraction, probes) also runs in that environment, so the 3.14 environment is not needed
for testing; checkpoints are plain PyTorch state dicts.
**Open:** headline NMF k (all of 5/10/15/20 are built); you mentioned possibly switching the eDNA
target to taxonomy prediction (dominant genera are already built as targets).

### Flag policy v2: soft flags become inputs, not masks (2026-11-12)
The design document's v1 flag policy keeps ATMWARN, MAXAERITER, LOWLW, ABSAER, COCCOLITH, TURBIDW,
COASTZ and OPSHAL as per-cell **quality channels** (model inputs) and does not mask CHLFAIL/CHLWARN;
the tiles built so far (v1) used NASA's L3 mask minus HISATZEN, which removes several of those pixels
(blooms, coccolithophores, low water-leaving radiance). Masks are applied while gridding, so this
needs a re-tile: `processing.version: v2`, hard masks LAND, CLDICE, SEAICE, ATMFAIL, NAVFAIL, HILT,
HIGLINT, HISOLZEN, BOWTIEDEL, STRAYLIGHT (+ HISATZEN for MODIS only); SFREFL: LAND and NAVFAIL only
(floating mats can trip cloud and high-radiance flags; all flags stay stored). The strict
spectral-evaluation subset is unchanged (NASA L3 default). Physics coarse grid set to the document's
4 × 4 per tile (the 3 × 3-tile context is a config fork). Cost: one ~4 h re-run of `prep.sbatch`.

### PACE era vs the 2024 hold-out year. *Approved (2026-11-12) with your adjustments; implemented in 2.5.*
**The constraint (your note).** PACE data start 2024-03-05. Counting every evaluation sample in the
pilot regions from 2018 on (`config/eval_points.csv`, from `scripts/make_eval_points.py`) by date:

| Dataset | Samples 2018+ | In PACE era (≥ 2024-03-05) | With a full 30-day PACE history | PACE-era years | PACE-era cruises / survey blocks |
|---|---|---|---|---|---|
| eDNA 16S (18S identical) | 913 | **115** (13%) | **92** | 2024 only (Mar–Jul) | 3 (Mar 5–9, May 18–24, Jul 23–30, 2024); the March cruise has almost no PACE history |
| SFER nutrients / Chl (≤ 5 m) | 3,174 | 860 | 797 | 2024 (395), 2025 (465) | 11 (5 in 2024, 6 in 2025) |
| Fish, CRCP visual census | 3,018 | 1,057 | 1,057 | 2024 only | 6 |
| Fish, video MaxN | 3,805 | 616 | 616 | 2024 only | 5 (dates are the 15th of each month: month precision only) |

These are dates only. How many of them have a **usable** (cloud-free, valid) PACE pixel at the
sample is counted by step 2.4b on Ptolemy (`eval_coverage_summary.csv`); expect well under half.

**What this means.** If 2024 is the eDNA test year, *every* PACE-era eDNA sample is a test sample:
the eDNA probes are trained without any PACE-era sample, and a 2024 PACE hold-out from pretraining
would remove 31% of all PACE observations (2024: 2,480 of 8,093 PACE region-observations; 2025: 3,211; 2026: 2,402).

**Decision (your approval, with adjustments).** Config `training.partitions`; enforced by `oefm/loader.py`.
1. **Imagery vs labels.** Self-supervised pretraining uses unlabeled imagery from 2018–2025,
   including all 2024 and 2025 PACE. The 2024 hold-out applies to downstream biological *labels*,
   not to self-supervised imagery: no label, and no target derived from labels, enters pretraining.
2. **PACE spectral retention.** Train March 2024 – December 2025; validate January – February 2026;
   March 2026 is a separation period used by nothing; test April – October 2026. Every split is
   formed by first keeping only its own observations and then building windows, so no sequence
   (causal or retrospective) can contain an observation from another split: a training window near
   2026-01-01 simply ends at the last 2025 observation. The same holds for all sensors, so heritage
   observations from the test months are not seen in pretraining either.
   **Independent geographic test:** tiles grouped in 4 × 4-tile blocks (153.6 km); 20% of blocks
   (seeded) are held out of pretraining at all times, with a 1-tile buffer used by nothing:
   193 train tiles (71%), 43 geo-test tiles (16%), 36 buffer tiles (13%). Evaluated on the training
   period, so it is purely spatial. (3 × 3 blocks would have cost 41% of tiles with the buffer.)
3. **eDNA.** All 2024 labels held out; probes trained on 2018–2023. Target preprocessing
   (Hellinger, NMF, feature selection) is refitted without the 2024 samples (step 2.7). PACE-visible
   vs PACE-hidden embeddings are compared on the identical 2024 test samples
   (`TileSequences(pace="visible"|"hidden")`); the PACE-specific difference is exploratory.
4. **PACE coverage reporting.** No complete 30-day PACE history is required. Step 2.4b reports per
   dataset and year, from actual pixel validity (valid weight in the sample's cell or 3 × 3
   neighbourhood under the training mask): ≥ 1 valid PACE observation, ≥ 2, whole window inside the
   PACE era, and whole window plus ≥ 1 valid; same-day PACE; and ≥ 1 for VIIRS, MODIS, OLCI.
5. **SFER is the primary biological PACE-on/off comparison:** probes trained on labels before 2025
   (including 2024), tested on 2025 (465 samples, 6 cruises), identical samples and identical heads
   for PACE visible and hidden.
6. **Fish:** 2024 labels held out; PACE-specific comparisons exploratory. **Video MaxN dates are
   month precision only** (checked: all 5,112 events are dated the 15th at 00:00 UTC; the Granite
   matches were 0.3–3.7 days from that date). They are flagged `time_precision: month`: coverage
   uses the calendar month, and no exact-date histories are built unless exact survey dates are found
   in the original GF records.
7. **Objective comparison (Stage 1):** reconstruction, JEPA and JEPA + PACE guard use the same
   splits, samples, grouping and preprocessing; ecological prediction and PACE spectral retention are
   reported separately.

### Florida eDNA cruise windows: added (2026-11-12, approved)
Only 119 of 731 surface samples from 2018–2023 had their full 30-day satellite context, because
the cruises (mostly January, March, May, July/August, October and December) fall outside the
seasonal windows. You approved adding a window from 30 days before to 3 days after each surface
sampling day in the pilot regions. Generated by `scripts/make_edna_windows.py` into
`config/edna_cruise_windows.yaml` (21 cruises, 2018 – January 2024; the January 2024 cruise needed
context from December 2023). Result: **all 915 surface samples from 2018 on are covered**. Cost:
+487 satellite days (2,006 → 2,493) and +13 physical days. Downloaded in step 1.4b.

**Data note.** In `eDNA_data_sources/seusmbon_16S_metadata.tsv` and `..._18S_metadata.tsv`, the
`decimalLatitude` and `decimalLongitude` columns are swapped (latitude holds ~−82). The script
detects and corrects this; other analyses using those files should too.

### Evaluation inventory and scope (2026-11-12)
Full table: [docs/evaluation_inventory.md](docs/evaluation_inventory.md). In short:
- **Ready:** Florida 16S/18S (915 matched samples, shelf and Keys only), measured nutrients (553
  at eDNA samples; ~2,550 SFER samples overall), SFER fluorometric Chl (2,139), reef fish (CRCP
  Keys 2,606 events; video MaxN 1,517).
- **Microbial evaluation is restricted to the shelf and Keys** (your instruction). The offshore
  Gulf box has no eDNA, SFER or fish data; it stays in pretraining and serves other benchmarks.
- **Do not delay Stage 1** for Sargassum or HPLC; both are optional.

### Evaluation targets: Florida metabarcoding replaces Bio-GO-SHIP (2026-11-12)
Your adjustment 1. The microbial evaluation uses the SEUS MBON 16S/18S tables. Inputs: the
replicate-averaged, prevalence-filtered tables in `eDNA_data_sources/processed/`, the existing
Hellinger NMF exports (k = 5–40; the k to use is still to choose, probably the one used in the
CatBoost runs), dominant taxa, and overall composition (e.g. Bray–Curtis / Hellinger PCA).
Splits are grouped by station and by cruise/time, because replicates and repeat visits share
conditions. The Bio-GO-SHIP gene panel (414 genes, pho/pst) is not used in this phase. Its
phosphate question carries over as: do NMF components linked to phosphate gain more from nutrient
supervision, checked against measured SFER PO₄?

### eDNA: sequencing platform and depth are covariates in every downstream model (2026-11-20)
Your instruction: platform and sequencing depth influence the eDNA results a lot, so they go into
the downstream models. Both are in the SEUS MBON metadata (`platform`, `input_read_count`,
`seq_run_id`) for every replicate of all 913 evaluation samples; none is missing.

Platform is almost entirely confounded with time, and the test set is all on one platform:

| Collection year | Illumina | Element AVITI | Both (replicates split) |
|---|---|---|---|
| 2018 | 0 | 5 | 0 |
| 2020 | 82 | 0 | 0 |
| 2021 | 127 | 0 | 30 |
| 2022 | 215 | 0 | 10 |
| 2023 | 0 | 261 | 0 |
| 2024 (test) | 0 | 183 | 0 |

Training labels: 424 Illumina, 266 Element, 40 mixed. Depth follows platform. The median of the
input reads summed over replicates is:

| Marker | Element | Illumina | Ratio |
|---|---|---|---|
| 16S | 715k | 41k | ~18× |
| 18S | 1.10M | 34k | ~32× |

The 2024 test samples were sequenced in two 2025 runs that also hold 22 and 81 training replicates
(same numbers for 18S).

Implementation:
- `make_eval_targets.py` adds per-sample `seq_*` columns, computed over the sample's replicates.
- `evaluate.py` gives every eDNA probe two **unpenalised** covariates: Element share and
  log10(1 + mean input reads per replicate). They are partialled out of features and targets, the
  ridge is fitted on the residuals, and then least squares is fitted on [1, covariates], so the
  ridge penalty cannot shrink them away.
- An extra baseline `seq` uses the covariates only.
- Probes are reported both with and without the covariates.
- `seq_*` columns are never targets.
- The run ID is kept for reference but is not a covariate: within training it is mostly year, so a
  run offset would absorb interannual change.

Choice of covariates, by grouped CV over 20 cruises on the **training labels only**, with the meta
features (lat, lon, season). Mean CV R² per target family:

| | none | all 4 seq numbers | Element share + input depth |
|---|---|---|---|
| 16S NMF k5 | 0.152 | 0.208 | 0.239 |
| 16S NMF k10 | 0.038 | 0.088 | 0.111 |
| 16S NMF k20 | −0.059 | −0.065 | −0.038 |
| 16S PCs | 0.038 | 0.112 | 0.130 |
| 16S genera | −0.003 | 0.018 | 0.032 |
| 18S NMF k5 | 0.163 | 0.182 | 0.196 |
| 18S NMF k10 | 0.084 | 0.084 | 0.110 |
| 18S NMF k20 | −0.016 | −0.070 | −0.034 |
| 18S PCs | 0.072 | 0.089 | 0.102 |
| 18S genera | −0.022 | −0.052 | −0.026 |

Single covariates were similar: platform alone 16S k5 0.235, depth alone 0.245. Covariates alone
score below zero (e.g. 16S k5 −0.085), because platform is constant within a cruise and the CV
holds out whole cruises.

Caveats:
- The targets themselves (Hellinger NMF, PCA) were fitted across both platforms. A
  platform-driven component would therefore be a target to explain, not noise. In the test year
  (all Element) the covariates only shift the intercept.
- The replicate-mean count tables average Illumina and Element replicates for the 40 mixed
  samples; Element dominates these by depth.
- If platform effects turn out to be large in the targets, the options are platform-specific
  normalisation, refitting NMF on Element only, or rarefying. That is your call with the
  taxonomy/NMF decision.

### Nutrient supervision: PISCES as targets only (2026-11-12)
Revision Stage 2 plus your adjustment 2. PO₄, NO₃ and Si from a documented PISCES product are
auxiliary *targets*; they never enter the encoder. Candidate: Copernicus Marine
`GLOBAL_MULTIYEAR_BGC_001_029` (PISCES-based reanalysis). A monthly 0.25° Florida/Gulf subset of it
(`cmems_mod_glo_bgc_my_0.25deg_P1M-m`, 2016–2025) is already in
`physiochem_data_sources/copernicus_grided_products/`. Still to settle: version, daily vs monthly
(a daily product exists), and the NRT product (`GLOBAL_ANALYSISFORECAST_BGC_001_028`) for dates
after the reanalysis ends. At 0.25° (~25 km), a 38.4 km tile holds only one or two PISCES cells,
so the target is a tile-level value, not per-pixel. Measured SFER nutrients are the independent check.

### Sargassum benchmark: blocked on numerical data (2026-11-12)
**Finding.** SaWS's weekly `FA_UNET_DENSITY` is public only as colour-mapped PNGs (georeferenced
by world files, 1 km, scale 0–0.4). The files sit under a `subscription` path with no download
listing, and there are no public numerical grids. Alternatives checked:
- NOAA AOML ERDDAP serves USF **AFAI** grids (1/3/7-day, 0.015°, 2016 – now). That is the
  floating-algae *index*, not classified Sargassum.
- NCEI 0190272 has gridded density only for 2001–2010 at 0.5°.
- The USF biomass dataset is monthly sub-region totals (its only Gulf sub-region is the NW Gulf).

**Decision (per your instructions).** No labels from PNGs, and no approximate labels from AFAI.
The positive-count check by region, month and year waits for real data.
**Next action:** request numerical weekly `FA_UNET_DENSITY` (or daily classified maps) for the Gulf
and Florida Straits, 2018–2026, from the USF Optical Oceanography Lab (Chuanmin Hu).
If the pilot boxes see too few mats, add a separate Sargassum evaluation region; don't enlarge the
offshore control box. The forecast has priority over same-period detection: inputs end before the
target week, with persistence, seasonal-climatology and current-advection baselines.

### HPLC pigments: too sparse so far; SFER Chl is the main target (2026-11-12)
BCO-DMO 851250 has 18 surface casts (May 2017 and May 2018, central-eastern Gulf; 11 in the
offshore box), all outside our satellite windows. SeaBASS Gulf HPLC found so far: `LAMONT_GOM`
(2016, 2019) and Lohrenz 2017 (northern Gulf); nothing on the Florida shelf or Keys. SeaBASS has no
search API; the remaining check is a manual SeaBASS file search (instructions in the evaluation
inventory). HPLC stays optional. SFER fluorometric Chl is a separate, main target.

### HISATZEN (high sensor-zenith flag): tag, don't mask, except MODIS. *Settled on the full QC run (2026-11-12).*

**Result of the full QC run (1.5, reviewed in 1.6).** 40 granules per product for the decode
check; same-day matchups against a reference sensor viewing at < 45°. Numbers are
`ratio vs < 45°`, median over reference sensors (range in brackets). Source:
`data/reports/zenith/decode_check.csv`, `angle_effect_by_target.csv`, report section 4.

| Sensor | Decode: flag edge (granules), agreement median (min) | Valid share, L3 → without HISATZEN (shelf / Keys / offshore) | 412–555 nm at 60–90° (pairs) | 665 nm at 45–60° / 60–90° | Rule | Policy |
|---|---|---|---|---|---|---|
| PACE OCI AOP | 59.86° (34), 0.997 (0.981) | 0.30→0.33 / 0.23→0.26 / 0.23→0.26 | 1.03, 1.02, 1.02, 1.08 (31) | 1.20 / 1.47 | ✅ pass | tag; 665 nm weighted from 45° |
| PACE OCI SFREFL | 59.83° (32), 0.997 (0.980) | 0.47→0.51 / 0.42→0.47 / 0.24→0.29 | not tested (matchups use Rrs) | – | decode ✅ | tag; its own rules (2.1) |
| VIIRS SNPP | 60.15° (28), 0.996 (0.988) | 0.19→0.28 / 0.14→0.23 / 0.14→0.16 | 0.97, 0.98, 0.97, 0.94 (45) | 0.78 / 0.64 | ✅ pass | tag; 665 nm weighted from 45° |
| VIIRS NOAA-20 | 60.17° (25), 0.996 (0.990) | 0.16→0.20 / 0.14→0.18 / 0.15→0.16 | 0.99, 0.99, 0.97, 0.95 (39) | 0.95 / 0.86 | ✅ pass | tag; 665 nm weighted from 60° |
| VIIRS NOAA-21 | 60.15° (23), 0.997 (0.982) | 0.20→0.26 / 0.18→0.24 / 0.09→0.11 | 1.02, 1.00, 0.99, 0.91 (42) | 0.81 / 0.70 | ✅ pass (555 nm at the limit) | tag; 665 nm weighted from 45° |
| MODIS Aqua | 59.91° (29), 0.999 (0.981) | 0.30→0.31 / 0.26→0.27 / 0.18→0.19 | **1.11** (0.90–1.31), 0.99, 0.95, 0.91 (37) | 0.92 / 0.95 (0.37–1.48) | ❌ 412 nm just outside ±10% | **HISATZEN stays a hard mask** |
| OLCI S3A / S3B | never flagged (max zenith 54.3° / 56.9°) | unchanged | no 60–90° class | S3A 0.87, S3B 0.73 at 45–60° | n/a | nothing to decide |

Maps (`*_example_zenith.png`, `*_example_Rrs*.png`, `*_reflectance_vs_zenith.png`): no stripes or
discontinuities at the swath edge. Reflectance is continuous across the 60° contour in the PACE,
VIIRS and SFREFL examples. SNPP 665 nm falls toward zero above 60° in the zenith-bin plot (the
lower quartile goes negative), the same signal the matchups show.

**Why MODIS goes back to the hard mask.** It fails the stated rule only narrowly (412 nm 1.11 at
60–65°, one reference as high as 1.31), and relaxing the flag recovers only 1–7% more pixels
(relaxed/L3 = 1.01–1.07), against 9–56% for VIIRS and 10–20% for PACE. Little to gain, so we follow
the rule. MODIS never exceeds 65.4° here.

**Red band.** 665 nm is angle-dependent from about 45° in four sensors (SNPP 0.78, NOAA-21 0.81,
OLCI-B 0.73, PACE 1.20), not only above 60°. It also disagrees between sensors at low angles. So
the red band gets an angle-dependent uncertainty/weight starting at 45° (NOAA-20: 60°), set in 2.1
from these ratios, and is never dropped. The sign differs (PACE high, VIIRS low), so it is a
per-sensor term, not one shared curve.

**OLCI-B at 45–57°** also shows 412 nm 0.91 and 555 nm 0.86, but only from 13 pairs against 3
references. Not a HISATZEN question; recheck with more pairs once tiles exist (2.3).

**Applied in 2.1:** the training mask is `l3_no_hisatzen` for PACE and the three VIIRS, and
`l3_default` (HISATZEN included) for MODIS. The strict spectral-evaluation subset uses
`l3_default` for every sensor. The zenith angle and the flag stay with every observation.

The text below is the reasoning from before the full run, kept for the record.

**Decision so far (2026-11-12, confirmed by the Phase 2 brief):** HISATZEN is removed from the
hard mask for the pilot. The flag and the sensor zenith angle are kept with every observation, so
high-angle pixels can be tagged as lower confidence, left out of the strict spectral-evaluation
subset, or down-weighted in training. No new angle threshold is chosen yet.

**Still a hard mask, whatever happens to HISATZEN:** ATMFAIL (failed atmospheric correction),
NAVFAIL, HILT (saturation), missing reflectance, land and cloud. The pilot mask is
`l3_no_hisatzen`: NASA's standard Level-3 flag set minus HISATZEN.

**Why the question came up.** On the smoke-test day, HISATZEN removed 99–100% of PACE and NOAA-21
pixels over the Keys and the shelf, because those regions fell near the swath edge. Under NASA's
default Level-3 mask, PACE on the shelf had 0% valid pixels.

**Why relaxing it is defensible.**
- NASA treats HISATZEN as a Level-3 exclusion, not a Level-2 failure. Every file records l2gen's
  `satzen = 60` and `masksatzen = 0`: the pixel is flagged, but its values are processed normally.
- We are learning representations from Level-2 reflectance, not reproducing NASA's Level-3 quality
  standard.

**Known risks at high angles:** longer atmospheric path (atmospheric-correction uncertainty),
larger and distorted pixel footprints at the swath edge, and possible sensor-specific spectral
biases. PACE's two-day global coverage is specified only up to 60°.

**How it is being tested** (`python -m oefm zenith`, run by `qc.sbatch`). Sensor zenith is not
stored in the L2 files, so it is reconstructed for every pixel from the file's geolocation and the
orbit altitude. PACE's ±20° tilt is included; for OLCI, nadir is the column with the smallest
pixel spacing. Five checks, all per sensor:

| Check | What it shows | Smoke-test day (2025-06-10) |
|---|---|---|
| Decode check | Whether the HISATZEN bit and our angle agree | Bit 32 in every product. The flag edge falls at 59.4–60.2°, and flag and angle agree for 99.3–99.8% of pixels. Decoding and geometry are both right. |
| Coverage with/without the flag | How much data relaxing it recovers | PACE shelf 0% → 34% valid, SNPP shelf 3% → 35%, NOAA-20 offshore 8% → 21%. MODIS and OLCI never exceed 60° here (OLCI's maximum is ~54°), so nothing changes for them. |
| Zenith and reflectance maps | Spatial artefacts at the swath edge | No obvious artefacts on the one day. The flag edge lies on the 60° line. |
| Reflectance by zenith bin | Implausible values, negatives | Blue-green bands look normal. SNPP 665 nm is negative in 23% of pixels at 55–60° and 52% at 65–75°. Caveat: high angles fell over different water (the shelf) than low angles, so geography is mixed in. |
| Same-day matchups vs a sensor viewing at < 45° | Angle-dependent spectral bias, with sensor offsets divided out | NOAA-20 at > 60° vs < 45°: 412–555 nm within 5% (0.95–1.00); 665 nm 0.70. NOAA-21 at 45–60°: all bands within 3%. Based on 1–4 pairs, so not yet evidence. |

**Reading so far:** high-angle blue-green reflectance looks usable, and the red band (665 nm)
degrades at high angles. The red band already disagreed between sensors at every angle (median
ratios of 0.4–0.7 vs PACE), so it needs harmonisation or uncertainty weighting regardless.

**Proposed acceptance rule, to confirm on the full QC run (1.5).** For each sensor, keep high-angle
pixels as tagged training data if:
1. the decode check holds (flag edge within 60 ± 1°, ≥ 99% agreement);
2. the maps show no swath-edge stripes or discontinuities;
3. in the matchups, 412–555 nm stay within about ±10% of the same sensor's low-angle ratio at
   60–90°, with at least ~20 pairs behind the number.

Bands that fail (likely 665 nm and the red/NIR) stay in the data but get an angle-dependent
uncertainty or weight instead of being removed. The **strict subset** for independent spectral
evaluation uses NASA's full Level-3 mask (HISATZEN included).

**What would reopen it:** a sensor failing the decode check (a bug), stripes at the swath edge,
or blue-green bias beyond ~10% at high angles in the full matchups. For such a sensor, HISATZEN
goes back into the hard mask.

### MUR SST: keep the global archive, crop for the pilot (2026-11-12)
Keep all ~2.2 TB of global daily files in `data/raw/mur_sst/`, so global training needs no
re-download. The Phase 2 revision confirms this and overrides Objective 1's "do not store". The
pilot uses regional crops with a context margin (step 2.2) in `processed/regional/`, keeping the
original timestamps, units, metadata and provenance. The same rule applies to every product:
reusable originals in `raw/`, separate regional and global processed sets.

### OLCI: stop at April 2026 (2026-11-12)
NASA's OB.DAAC OLCI record ends 2026-04-14 (Sentinel-3A) and ~2026-03 (Sentinel-3B). We do not
backfill from EUMETSAT/CDSE. That would bring a different atmospheric correction and need a
cross-calibration, which isn't worth it for the pilot. Reopen if global training needs OLCI after
April 2026.

### One download job at a time (2026-11-11)
The manifest is a single SQLite file on GPFS, which does not lock reliably across nodes. Concurrent
jobs had already overlapped once without harm (they found nothing to do), but they are a corruption
risk. A crash in job 116018 (threads sharing one database connection) is fixed in `01d3ed4`.

### Physical products as monthly subsets (Copernicus Marine), originals for NASA (2026-11-11)
Copernicus Marine serves cloud-native datasets with no "original files", so we store monthly
subsets of the pilot domain with all variables. NASA products are stored as the original granules.

### Earlier facts worth remembering
- IMERG Final ends 2025-09-30; IMERG Late fills later days and is kept as a separate source.
- MODIS Aqua ends 2026-05-31.
- Processing versions differ across sensors (R2022.0, 2025.0, PACE 3.1/3.2). Harmonisation keys on
  (sensor, version).
- The red band (665 nm) disagrees between sensors even at low angles.

---

## What to paste back

Paste the text output (not the data files). If a file is long, the listed `tail`/`sed` is enough.

| After step | Paste this | So that I can check |
|---|---|---|
| any failed job | `tail -40 logs/<name>_<id>.err` and `tail -20 logs/<name>_<id>.out` | the error, and whether it is safe to resubmit |
| 1.2 inventory | `source cluster/env.sh && python -m oefm status` | all 15 products present, TOTAL ≈ 5,960 GB expected |
| 1.4 downloads | `source cluster/env.sh && python -m oefm status` | every product verified, 0 failed, the measured rate |
| 1.4b inventory | `python -m oefm status` and `python -m oefm windows \| grep -o 'edna_[0-9]*' \| sort -u \| wc -l` | the new files are in and 21 eDNA windows are loaded |
| P.0 env | `tail -5 logs/oefm_env_<id>.out` | zarr installed |
| 2.8b GPU env + check | `tail -10 logs/oefm_gpuenv_<id>.out`; `tail -30 logs/oefm_gpucheck_<id>.out` | torch/CUDA versions, all-reduce = 10, each arm runs |
| 2.8c benchmark | the summary table at the end of `logs/oefm_bench_<id>.out` | batch, length and steps to set for the runs |
| 2.9 training | `tail -5 data/runs/stage1_<ARM>/log.jsonl` | losses per modality, SIGReg, effective rank, no collapse |
| G0 targets + MOANA | `tail -20 logs/oefm_targets_<id>.out`; the `phyto_`/`hab_` column counts (5, 9) | MOANA files found, samples with a matchup, new columns joined |
| 2.10 / 2.10b / 2.10c evaluation, robustness, focused | `tail -250 logs/oefm_eval_<id>.out` (I: `tail -400`); copy `data/runs/eval_<TAG>/*.csv` to `multimodal_seusmbol/eval_results/<TAG>/` | probe tables, intervals, rotation, PACE-era test, retention, amplitude, phytoplankton vs MOANA, fish over habitat, window spans |
| 2.9b arm D (ν 0.1, 0.3) | first lines of `logs/oefm_train_<id>.out` and `tail -3 data/runs/<run>/log.jsonl` (`stage1_D`, `stage1_D3`) | `recon` next to `pred`/`sigreg`/`pace_residual`, ν, memory, speed |
| 2.6–2.7 targets | `tail -40 logs/oefm_targets_<id>.out` | PISCES days per source, tile coverage, the matched-evaluation summary |
| 2.0–2.4b trial (`LIMIT=40`) | `tail -40 logs/oefm_prep_<id>.out` | speed per granule, no failures |
| 2.0–2.5a full | `tail -80 logs/oefm_prep_<id>.out` (includes the sequence summary and physics coverage); `cat data/processed/regional/tiles/v2/index/summary_by_product.csv data/processed/regional/tiles/v2/index/eval_coverage_summary.csv`; copy back `data/processed/regional/tiles/v2/examples/` | tile counts, the PACE-usable evaluation counts, the visual check |
| 1.7 MUR re-fetch | `python -m oefm status` (and the sqlite query in 1.7 if they fail again) | mur_sst 3,290 verified, 0 failed |
| 1.4, if failures | `sqlite3 data/manifest/manifest.sqlite "SELECT product,status,filename,last_error FROM granules WHERE status!='verified' LIMIT 30"` | why those files fail |
| 1.5 QC | Sections 4–6 of `data/reports/pilot_acquisition_report.md`: `sed -n '/^## 4\./,$p' data/reports/pilot_acquisition_report.md` | mask scenarios, matchups, HISATZEN tables, coverage counts |
| 1.5 QC | `cat data/reports/zenith/decode_check.csv data/reports/zenith/angle_effect_by_target.csv` | the HISATZEN acceptance rule, per sensor |
| 1.5 QC, figures | Copy back (`scp`) or attach: `data/reports/zenith/*_example_zenith.png`, `*_reflectance_vs_zenith.png`, `*_overlap_angle_effect.png` | swath-edge artefacts, which only show up visually |
| 1.5 QC, sizes | `du -sh data/raw/* data/index data/reports` | storage matches the inventory |
| Phase 2 steps | Listed here as each step is built | – |

To copy figures to your laptop:
```bash
scp -r hmp278@ptolemy-login-2.arc.msstate.edu:/scratch/ptolemy/users/hmp278/ocean_ecology_foundation_model/data/reports/zenith ./zenith_figs
```
(adjust the login host if you use a different one)

---

## Job history

Newest first. Add a line when something notable happens.

| Date | Job | What happened |
|---|---|---|
| 2027-01-01 | 121149-121155 | Submitted: pre-registered bootstraps R 121149 / J5p 121150 / T 121151, SST diagnostic 121152, smoke 121153, RP 121154 (after T), RH 121155 (after RP). Next: physics downloads (sea level, MLD, CCMP 2011-2017; scripts/physics_fetch.py) and the J5M cube (config/j5m_florida_biogoship_phys.yaml) |
| 2027-01-01 | 121128-121148 | J5p evaluation (121128-121137) and T evaluation (121138-121148, after 121122) submitted. Next: extra bootstraps (R / T E1-alone probe), smoke, RP j5pr_A_s1 (R recipe on J5p data) after T, RH j5brh_A_s1 (R + SST history targets, new phys_recon_summaries) after RP; bring-back tar commands for J5p / T |
| 2027-01-01 | 121079-121089 ✅ | R evaluation analysed: Florida eDNA 0.330 (= S3, best), Bio-GO-SHIP best 15.13 (E1 alone; J5bT 15.10, Granite 14.81, j5b 16.49); R w100 - j5b -3.09 [-4.74, -1.19]. R E1-alone bootstrap added to the J5p / T block. J5p 120980 ✅ 45.12 h, rank 101.37 |
| 2027-01-01 | 120980 ✅, 121122 | J5p finished; T resubmitted on the cache as 121122 (running). J5p evaluation (tag j5p) to run now; T evaluation (tag j5btg) queued afterok:121122 |
| 2026-12-31 | (to run) | Cache cleanup: delete OLCI .bin files (~66 GB, never read; a missing .bin now counts as not cached). T 120970 cancelled and resubmitted with OEFM_TILE_CACHE after J5p (identical samples, less data wait). R eval: 121081-121084, 121087, 121089 done; 121078/80/85/88 running, 121086 PD |
| 2026-12-30 | 121079-121090 | R evaluation submitted (BGS embed 121079 ✅, bench 121080, Florida embed 121087); physics line True True 2 .../j5t_florida_biogoship_sst/physics_daily.zarr. BGS embed effective rank E1 causal visible / nophys: j5b 93.3 / 93.3, J5bT 80.3 / 77.1, R 137.9 / 136.8. L1 ✅ (4 loaders x 8 workers, 1 thread, J5p training on the file system): cache on 14.7 / 14.6 / 14.0 / 14.3 seq/s, off 5.8 / 5.8 / 5.7 / 5.8 -> cache 2.5x, ~57 seq/s total vs ~23 |
| 2026-12-30 | 121070 / 120967 | Loader diagnosis D ✅ but invalid for the cache: TrainData reads OLCI at 300 m (include_300m=True) and the cache skipped every product then -> C2 / D throughputs were store reads; fixed (only OLCI from stores). Store-read numbers: single process 0.541 / 0.450 s/seq; one loader 2.0 / 3.8 / 7.3 / 9.9 / 15.4 seq/s at 1 / 2 / 4 / 8 / 16 workers; no-transfer 11.8 at 8; 1 thread 11.5 (8) / 16.7 (16); 4 loaders x 8 workers, 1 thread 8.1 / 7.8 / 8.2 / 7.5. R ✅ 30,000 steps, 31.73 h, 33.69 seq/s, wait 8.8 %, mem 26.84 GB, last loss 0.8473 (recon 0.8452, phys_rec 0.0092), effective rank E1 139.75; follow-on 120971 cancelled itself. R evaluation + loader rerun L1 added |
| 2026-12-29 | 120994 / 121069 | Tile cache C1 ✅ 64 shards, 7,250,344 observations, 451.9 GB (du 422G), 7.6-9.1 min per shard; C2 ✅ 1,995 observations bit-identical (0 mismatches), read 1.22 ms (cache) vs 72.64 ms (stores); 4 loaders x 8 workers: cache on 8.2 / 8.7 / 8.8 / 8.5, off 8.3 / 8.9 / 8.6 / 8.8 seq/s -> reads are not the cap; diagnosis D added (single process, worker scaling, no-transfer, 1 thread per process) |
| 2026-12-29 | 120979 / 120980 | P1 ✅: J5p corridor domain 3,382,294 observations in 6,533 tiles, 0 outside biogoship_global, all shared with j5b (j5b-only 27,493); sampling weight top 1 % / 10 % of tiles 2.4 % / 20.7 % (j5b 2.4 / 20.6); Florida 868,906 obs on 161 tiles; smoke: 3,378,987 + 868,897 anchors, share 0.5 / 0.5, step 3 recon 13.37, SMOKE OK. J5p 120980 after R. Loader fix (tile cache, oefm/tilecache.py) added for a CPU test (C1 build, C2 check + throughput) |
| 2026-12-28 | 120974 / 120975 | Index audit ✅: J5 corridor domain 5,110,964 obs, 1,728,670 (33.8 %) not in biogoship_global, on 904 Gulf / Caribbean / W-Atlantic tiles (Z+15_05 935,727), 47.2 % of corridor sampling weight; top 10 % tiles 53.2 % (j5b 20.6 %); shared with j5b 3,382,294, only j5b 27,493. Florida 868,906 obs on 161 tiles. J5 "50/50" was ~50 % Florida + ~24 % Gulf pilot + ~26 % corridors -> L 120968 and N 120969 cancelled, replaced by J5p (training.domain_phases; Florida + j5b corridor obs, j5b stats) after R; T after J5p. Loader step 3 ✅ (96 CPUs): 8.1-8.3 seq/s per loader at 8 workers, 7.3-7.9 at 16 = same cap as 32 CPUs -> file system |
| 2026-12-28 | 120972 / 120974 | Loader step 2 ✅ (32 CPUs, R training alongside): per loader 8.4-8.9 seq/s at 8 workers, 7.4-8.2 at 12, 7.8-7.9 at 16 -> total capped at ~32-34 seq/s = training demand; more workers do not help. Step 3 (96 CPUs) added to separate CPU from file system. Index audit rerun 120974 |
| 2026-12-28 | 120973 / 120967 | Index audit 120973 failed: ModuleNotFoundError torch (default env oefm; TrainData imports torch) -> command now sets OEFM_ENV=oefm_gpu. R 120967 running: "physics reconstruction weight calibrated over 800 micro-batches: reconstruction 3.5945, physics 4.6986 -> scale 0.7650, weight 0.3 x scale = 0.2295" |
| 2026-12-28 | 120964 / 120966 / 120972 | A1 ✅: Florida share of summed squared error 0.38-0.71 at 50/50, 0.07-0.29 at 14.5 % (not dominant; L premise weak); FVU Florida <= corridors in every run; j5b corridor FVU not lower than J5 (PACE 0.73 vs 0.55). Caveat: runs saw different observation subsets (TileSequences rng not reset; fixed). S2 smoke ✅ (phys weight calibrated: scale 1.94, weight 0.58; phys_rec logged) -> R 120967 starts. Loader step 2 submitted 120972. Index audit added (J5 corridors 5.11 M obs vs j5b 3.41 M on ~same tiles) |
| 2026-12-28 | 120957-120959 / 120964-120970 | Loader profiles ✅: ~15.6 granule-store opens per sequence (no cache hits); time is file-system waiting (zip directory ~22 %, array metadata ~23 %, group / attrs ~17 %, chunks + decode ~23 %); single process 0.28-0.88 s / sequence, cold ~2x warm; 32-worker throughput was inflated (fixed). Week plan submitted: A1 120964, S1 120965 ✅ (j5_domain_balanced: 214 observations per (domain, product); PACE ridge hold-out 0.956), S2 120966, R 120967, L 120968, N 120969, T 120970. Loader step 2 (4 concurrent loaders, 8 / 12 / 16 workers) added |
| 2026-12-28 | N1 / 120957-120959 | N1 ✅: j5b statistics spread inputs x1.21-1.40 vs j5 (green 1.38-1.40), the same factor for Bio-GO-SHIP and Florida (a smooth per-band rescale; s and m within ~5 %). Florida / Bio-GO-SHIP spread ratio 4.4-4.8 at 531-555 nm under every statistics file -> favours L over N; decide on N after A1. Loader profiles 120957 (S3), 120958 (J5bT), 120959 (J5) submitted |
| 2026-12-28 | (to run) | Week plan built: stage2.phys_recon (SST masked + reconstructed; physics_input=false = target only), loss.balance=modality_domain, normstats domain balance (config j5nb), scripts/loss_by_domain.py, tests/test_phys_recon.py (4 tests pass, existing stage-2 tests pass). Queue: A1 loss audit, S1 N statistics, S2 smoke -> R j5br -> L j5l -> N j5nb -> T j5btg |
| 2026-12-28 | (to run) | J6 on hold. CPU step 1: N1 = D4 rerun with j5b statistics (input_zscores.py now also prints spread ratios and the statistics; j5n shares j5 statistics) and L1 = scripts/loader_profile.py (new) for S3 / J5bT / T3 configs in a chain |
| 2026-12-28 | 120741-120773 | Analysed. Bio-GO-SHIP best probe (all KOs): j5b 16.49, J5bT 15.10, Granite 14.81, T3 14.52, J5 13.67, J5T 13.10, S3 12.88. J5bT - j5b -1.39 [-2.10, -0.63]; J5bT - Granite +0.29 [-1.03, +1.50]; T3 - J5 +0.85 [-0.05, +2.19]; S3 - J5T protocol +1.64 (C 37.52 vs 25.87), best -0.22. Florida eDNA: J5bT - j5b +0.020 to +0.029, J5bT - J5 -0.012 to +0.008, T3 - J5 +0.005 to +0.017, S3 - J5T +0.003 to +0.011, S3 - J5 +0.016 to +0.029 (S3 best in Florida). j5b extended retro 4.29 reproduced. Next training run: your call |
| 2026-12-28 | 120741-120773 | All J5bT / T3 and S3 evaluation jobs done; bring-back section with both archives (bring_back_j5bt.tgz, bring_back_s3.tgz) and real job ids |
| 2026-12-26 | 120763-120773 | S3 (43.36 h, rank 106.5 vs J5T 97.9; physics True 2 dropout 0.6) evaluation submitted: BGS embed 120763, scoring 120764-120769, bootstrap 120770; Florida embed 120771, probes 120772, G-fair 120773. J5bT bootstrap 120748 was pending, not dropped |
| 2026-12-26 | 120587 | S3 (j5t_pd6_A_s1) finished, follow-on 120651 cancelled; evaluation section added (BGS TAG s3, Florida stage2_s3 with J5T, G-fair, bootstrap vs J5T / j5b / Granite). J5bT eval: 120741/43-46/49 done, 120742/47/50/51 running; bootstrap 120748 left the queue early: sacct check + resubmit afterany |
| 2026-12-25 | 120741-120751 | J5bT (33.95 h, rank 76.9; SST cube confirmed) and T3 60k (~68.7 h, rank 127.6) evaluation submitted: BGS embed 120741, bench 120742, diagnose 120743-120747, bootstrap 120748; Florida embed 120749, probes 120750, G-fair 120751. S3 120587 at 1 d 15.7 h |
| 2026-12-25 | 120594 / 120595 | J5bT and T3 (j5_A_s1_60k) finished; S3 120587 training (follow-on 120651). Evaluation section added: BGS embed + bench + diagnose (w 10, w 100, nophys w 100, 2018+, MODIS) + bootstrap; Florida embed + probes / robust + G-fair (j5, j5b, J5bT, T3; covers the open j5b G-fair) |
| 2026-12-21 | 120618 / 120594 | Best vs best: j5b pcs 0 + SST w 100 - Granite pcs 0 + SST w 10 +1.68 [-0.02, +3.27]; 11 x 11 +1.81 [+0.06, +3.42], 10/13 cruises. Queue fixed: J5bT 120594 running (follow-on 120617), T3 resume 120595, S3 120587 PD |
| 2026-12-21 | 120593 / 120618 | Cruise bootstrap: j5b pcs 0 + SST w 100 - Granite pcs 0 + SST w 100 +2.51 [+0.80, +4.24] (10/13 cruises), - protocol Granite +2.50 [+0.77, +4.24]; at the protocol (32 PCs + SST) +1.18 [-1.98, +3.71]; vs Granite's best probe (w 10) +0.91 [-2.78, +3.92]; j5b - J5 (+ SST) +3.32 [+1.79, +5.43] |
| 2026-12-21 | 120496 / 120591-120595 | T3 120496 hit 48 h (saved step 40,164; you let it finish). J5bT / T3 resume / S3 all PD: singleton loop (S3 submitted before J5bT); fix = plain afterany chain. j5b w 100 pcs 0 + SST 16.49 / C 46.16 (11 x 11 16.62), w 10 15.72 / 48.14 vs Granite best 14.81; bootstrap 120593 (J5T nophys best - Granite best -0.90 [-2.55, +0.98]); extra bootstrap for j5b best vs Granite best |
| 2026-12-20 | 120591-120594 | Submitted: j5b w 10 / w 100 (120591 / 120592), bootstrap 120593, J5bT 120594. Your decision: J5bT before T3 and S3; order-swap commands added (pause T3, resume after J5bT) plus G-fair for j5b in Florida |
| 2026-12-20 | files back (S1, S2, T2) | j5b E1 + SST, 32 PCs, all tiles causal 15.14 / C 46.24 vs Granite 13.99 / 44.16 (Granite + SST 13.96, best Granite probe pcs 0 + SST w 10 14.81); 2018+ 13.72 vs 12.77; retro 15.48 vs 14.56; MODIS-only 9.33 vs 13.50. With equal SST-penalty treatment Granite still leads J5T (14.81 vs 13.93). j5b in Florida -0.02 to -0.03 vs J5. Next: j5b w10 / w100, cruise bootstrap (scripts/bgs_boot.py), J5bT |
| 2026-12-20 | 120534 / 120576-120586 | S1: unpenalised SST spline (w 100) fixes C: J5T pcs 0 + SST 13.10 / C 41.25 (w 1 12.69 / 31.34); J5T@nophys pcs 0 + SST w 100 13.91 / 42.44 / De 21.42 (Granite w 1 13.99 / 44.16). S2: interactions do not help. T2 j5b: paired causal E1 10.67 vs J5 9.51; 2018+ 11 x 11 + SST 13.38 / 42.73 (Granite 12.77); retro j5b E1 4.29 (collapse?). Full logs / CSVs / per-cruise files to bring back |
| 2026-12-19 | (laptop) | Built `--diag-sst-weight` (diagnose: spline x w, penalty / w^2; run folders now carry the pace / years / weight suffix, so parallel diagnose jobs no longer overwrite each other's per_cruise.csv) and J5T in diagnose2; weekend 2 section (S1-S3). W1 correction: sensor_mix sampled anchors uniformly; with the sampler's PACE-era share 0.3 the BGS training mix is ~MODIS 14.6 %, PACE 4.4 % (samples 20.7 / 0.9 %) |
| 2026-12-19 | 120534 (diagnose part) / 120536-120538 / 120541 / W1 | Full logs read: earlier tails were retro rows. All-tile causal: J5T@nophys 32 PCs + SST 11.67 / C 38.45 vs J5T 10.30 / 25.87, so the SST input causes the break; J5T pcs 0 12.71 (Granite 13.99, J5 + SST 11.82), gap mostly C 31.31 vs 44.16. G-fair: J5T + T > Granite + T everywhere. W1: training imagery is 2018-2025 only (BGS pool 64 % 2024-2025). T2 evaluation submitted: BGS embed 120575, bench 120576, diagnose 120577 / 120578, Florida 120579 |
| 2026-12-19 | 120495 / 120536-120538 / 120541 / 120567-120568 | T2 j5b done (32.55 h, rank 93.4); evaluation section added. J5T diagnose: nophys (120536) 32 PCs + SST no longer breaks (e1r5 + SST all KOs 12.90, C 40.38), so the break comes from the SST input; MODIS-only (120537 / 120538) still breaks. G-fair 120541: last block of the tail: J5T + T beats Granite + T on three schemes (+0.117 to +0.169, 4th scheme interval crosses 0), J5T - J5 (+T) +0.042 / -0.018 / +0.014; full summary to read. W1: BGS training pool MODIS 12.2 %, PACE 9.4 % vs evaluation points 20.7 % / 0.9 %; no Florida sequence is MODIS-only |
| 2026-12-18 | (laptop) | BGS sensor mix by year from the J5T QC: pre-2018 contexts are MODIS + VIIRS-SNPP only (2016: 55 / 39 / OLCI-A 6 %), and Florida training starts 2018-02. W1 built: scripts/sensor_mix.py (training-sequence sensor mix by domain x year, index only) |
| 2026-12-18 | (laptop) | J5T BGS QC: the 49 samples without SST input also have no optical observation (P02-2022 35, I07N-2018 7, others 1-3), so they are not embedded or scored; every embedded sample has 90 of 90 SST days. The 32-PC J5T + SST drop has another cause: next, per-cruise predictions from bench 120534 and the nophys diagnose 120536 |
| 2026-12-18 | 120535 / 120540 / 120554 | J5T Florida (120540): J5T - J5 eDNA siteout +0.026 [+0.011, +0.042], blockout +0.013 [+0.002, +0.026]; its SST +0.014 to +0.018; SFER siteout -0.039. BGS 2018+ diagnose (120535): J5T E1 pcs 0 10.10 (J5 8.97, Granite 12.77; De 20.60 > Granite 19.45), but at 32 PCs J5T + SST 7.63 vs J5 + SST 10.98 (C 21.37 vs SST alone 40.40): to check the 49 samples without SST input. OA embed 120554 ✅: 516 of 525 (7 cloud, 2 outside tiles); 120565 stray stream follow-on to cancel |
| 2026-12-18 | 120533 / 120539 / 120543 | Sensor mix at the evaluation points (causal): Bio-GO-SHIP VIIRS-SNPP 29.4 %, MODIS 20.7, VIIRS-J1 19.0, OLCI-A 13.6, OLCI-B 10.0, VIIRS-J2 6.4, PACE 0.9; Florida VIIRS-J1 24.3, VIIRS-SNPP 23.4, MODIS 14.7, OLCI-B 13.5, OLCI-A 13.0, VIIRS-J2 7.8, PACE 3.3; Florida physics input 10,725 of 10,725. OA stream 120543 ✅: first batch 5 ok / 195 failed (retried), then 7 batches of 200 + 47, all 1,452 files ok (5 + 1,447); index v3 oa_gomecc 1,658,423 tile observations, 5,202,017 overpasses. 120544 (follow-on) to cancel; O3 next |
| 2026-12-18 | 120479 / 120533 / 120539 / 120542-120544 | J5T training ✅ (Dec 17 21:12): 30,000 steps in 34.92 h, 30.6 seq/s, loader wait 5 %, 26.5 GB; last loss 0.57 (MODIS 0.27, VIIRS 0.33, OLCI 1.00, PACE 0.68); effective rank E1 97.9 (J5 112.2, J5n 101.2). BGS embed 120533 ✅: J5T E1 rank 97.6 (J5 109.6), E3 246.1 (291.6), e1r5 89.3 (98.7); physics input 1,751 of 1,800 samples (49 none: tile outside the cube or no data), median 90 of 90 days. Florida embed 120539 ✅ (seasonal/nophys: J5T E1 rank 73.8 vs J5 87.9; sensors at the Florida points VIIRS-J1 26.3 %, VIIRS-SNPP 24.1, MODIS 15.2, OLCI-A 12.1, OLCI-B 11.7, VIIRS-J2 7.5, PACE 3.2). OA O1 inventory 120542 ✅: 159.8 GB (MODIS 12.5, OLCI-A 59.7, OLCI-B 28.6, VIIRS-J1 20.0, VIIRS-SNPP 39.0; no VIIRS-J2 in 2017 / 2021). O2 stream 120543 finished one pass; follow-on 120544 PD (QOSMaxCpuPerUserLimit on service) |
| 2026-12-17 | (laptop) | OA pilot: full GOMECC track first (your decision): config/oa_gomecc.yaml (make_biogoship_config.py now takes --time-col / --phase / --data-root / --no-seasons / --exclude-products; biogoship.yaml regenerates byte-identical), 2 zones, 48 boxes, 2017 and 2021 windows, six products; steps O1 inventory, O2 stream, O3 embed |
| 2026-12-17 | 120533-120541 / (laptop) | J5T evaluation queued (afterok:120479): BGS embed 120533, bench 120534, diagnose 120535-120538; Florida embed 120539, probes / robust 120540, G-fair 120541. OA pilot Tier 1 built: scripts/oa_embed.py + cluster/oa_embed.sbatch (v3_A_s1 + j5_A_s1 at the 525 GOMECC samples, causal / retro, QC per sample); embed now also writes qc_<window>_<pace>.npz (days to the most recent observation, observations by sensor, physics days) |
| 2026-12-17 | (laptop) | J5T evaluation written to queue behind 120479 (afterok): Bio-GO-SHIP embed visible / nophys / modis + bench + 4 diagnose jobs; Florida embed, probes / robust, G-fair with temperature. Embed logs now print observations by sensor and how many samples got physics input; granite_fair.py takes '<run>/e1:<pace>' sets and --pairs 'a~b'. RESULTS.md D6: why Granite / raw change between columns, MODIS data volume, plan |
| 2026-12-17 | 120499 / 120500 / 120502 / 120503 | All ✅, CSVs in eval_results/biogoship_j5n, stage2_j5n, biogoship_diag. T1: j5n ~ j5 on Bio-GO-SHIP (paired all KOs causal 8.15 vs 7.82, + T 12.30 vs 11.66, Granite 13.99; extended 9.48 vs 9.51); Florida j5n - j5 16S -0.008 to -0.020, 18S +0.006, fish MaxN -0.022. D6: MODIS-only E1 + SST 9.73 vs visible 11.82 (all tiles), 7.78 vs 10.98 (2018+); raw + SST 12.33 / 7.62 barely moves, so E1's edge over raw comes from OLCI / VIIRS contexts. causal/modis span median 26.0 d, p90 29.2: oldest of the observations used, near the window start because MODIS-only contexts are thinner (16-observation cap), not a date error |
| 2026-12-16 | 120498 / 120501 | E1n embed ✅ (11:02): retro/drop 1,627 of 1,800 samples with a valid 3x3 observation; effective rank E1 j5n 99.5 vs j5 109.1 (e1r5 92.8 vs 97.4, e3 261.0 vs 290.9). D6 MODIS-only embed ✅ (10:52): retro/modis 1,549 of 1,800 valid (visible 1,627), span of observations used median 13.1 d, 90th pct 14.7 d from the window end (visible: 5.1 / 12.7), to look at with the causal line; E1 ranks as visible (j5 109.6, v3 111.3). Scoring 120499 / 120502 / 120503 running |
| 2026-12-16 | 120497 / 120501-120503 | Queue clear (no stray T2 120433). 120497 = J5T's CHAIN follow-on (cancels itself when J5T completes). D6 submitted: MODIS-only embed 120501 (1g slice), diagnose all tiles 120502 and 2018+ 120503 (after it). Running beside J5T: E1n embed 120498 (-> bench 120499), E2n 120500 |
| 2026-12-16 | 120431 / 120498-120500 | T1 j5n_A_s1 log: 30,000 steps in 33.29 h, 32.1 seq/s (J5 24.8), loader wait 33.8 %, 26.3 GB; last losses 0.37-0.86 (OLCI 0.62-1.99, VIIRS 0.18-0.66, MODIS 0.17-0.68, PACE 0.05-1.14); effective rank E1 101-111 (last 101.2; J5 112.2). E1n embed 120498, bench 120499 (after it), E2n 120500 submitted. To check: the original T2 submit (probably 120433) must not still be queued beside 120495 |
| 2026-12-16 | 120431 / 120479 | T1 j5n_A_s1 ✅ completed in 33.3 h (Dec 14 17:27 to Dec 16 ~02:50; peak RSS 95 GB). J5T j5t_A_s1 (120479) started Dec 16 10:14 on gpu-a100. T1 evaluation commands added (E1n / E2n). Cube 120478 peak RSS 176 GB of 256 GB (6 workers) |
| 2026-12-16 | 120428 | D3 + D5 on all tiles ✅ (1,162 tiles): j5 E1 11 x 11 + SST 12.19 vs Granite 13.99; raw + SST 12.58 beats j5 + SST 11.82 once the 2016 tiles are in (2018+: j5 ahead); SST field and T x PC interactions do not help E1. Built D6 (MODIS-only context, `--diag-pace`, `--diag-years`). RESULTS.md: J5 tracker |
| 2026-12-16 | 120478 | J5T SST cube ✅ (Dec 15 14:51-20:08, 6 workers): mur_sst from 4,117 raw files (3,290 archive + 130 sample days + 697 corridor-window days); 12,544 tiles (Florida + corridors; T2's corridor set alone is 12,328) x 5,677 days (2011-06-01 to 2026-12-15) x 2 variables; sst / sst_error days with data 72.5 % each (the gaps between the 2011-2017 cruise windows have no files, as planned). J5T 120479 clear to start |
| 2026-12-16 | 120495 / 120496 | T2 j5b_A_s1 resubmitted as 120495 (afterany J5T 120479 + singleton), T3 j5_A_s1_60k as 120496 (afterany T2 + singleton); 120434 cancelled. Cube 120478 finished Dec 15 20:08; its physics lines to check before J5T starts |
| 2026-12-16 | 120432 / 120434 / 120478 / 120479 | Queue repair. 120432 vanished without a log. Correction (from the T1 log, 2026-12-16): 120432 was T1's own CHAIN follow-on (T1 started at once and queued it before the T2 submit), cancelled by T1 at completion ("Training complete: cancelled follow-on job 120432"); the original T2 submit got a different ID (likely 120433), to check. T3 120434 then lost its dependency (null) and is stuck on its old exclude list (gpu-0[2-4]; gpu-01 drained); clearing the list would have started it at once beside T1, so it is cancelled. Cube 120478 already gone from the queue and J5T 120479 waits only on singleton (T1): the cube ended OK (afterok met); check its log before J5T starts. T2 / T3 resubmitted behind J5T with afterany + singleton, no exclude |
| 2026-12-16 | 120476 | MUR for the J5T windows ✅: 697 days downloaded, 0 missing (data/raw/mur_sst_extra). 120479 (J5T) and 120434 (T3) pending, reason Dependency + ReqNodeNotAvail: the dependency part is expected (cube 120478, singleton behind T1; T3 behind T2); ReqNodeNotAvail to check (exclude list or a reservation) |
| 2026-12-15 | 120476 / 120478 / 120479 | J5T chain submitted: MUR download for the corridor windows 120476 (service), SST cube 120478 (after it), J5T training j5t_A_s1 120479 (after the cube, singleton behind T1). T2 120432 to follow J5T, T3 120434 to follow T2. Code check ✅: train_config.json of v3_A_s1 vs j5_A_s1 differs only in what J5 recorded and v3 predates (data.stats_dir, data.config, data.domain_share, the stage2 block with physics false / nutrients false = the defaults v3 trained with); model, optim, loss, data settings identical |
| 2026-12-15 | (laptop) | J5T built (your decision: SST in training before T2 / T3): config/j5t_florida_biogoship_sst.yaml (SST + SST error as the only physics), physics build `--raw-products` (global MUR, both mur_sst folders) and a day span that includes the corridor windows (2011-06-01 on; pilot span unchanged), mur_days.py `--config-windows` / `--no-lead` / `--dry-run`, prep.sbatch RAW_PRODUCTS, train_config records stage2.physics_path, evaluation uses it and stops if missing. Tested locally: raw global MUR -> tile coarse cells within 0.03 K of the field (5 tiles incl. date line); J5 / stage-2 tests pass |
| 2026-12-15 | (laptop) | D3 2018+ (120397) and F1 (120429) recorded in RESULTS.md. D3: j5 E1 7.48 -> + SST 10.98 -> 11 x 11 + SST 11.43 vs Granite 12.77 (all KOs, 1,050 tiles); SST = in-situ T; pcs 0 does not combine with T. F1: SST +0.010-0.017, wind +0.005-0.008, sea level +0.009 (spatial), MLD ~0 added to E1. Pinned: physics (T and more) during training, decide after T1-T3. 120427 ran (wrap jobs log to slurm-<id>.out). Waiting: 120428 (all tiles, + diagnose2) |
| 2026-12-15 | 120397 / 120427 / 120428 / 120429 | D3 120397 ✅ (finished 05:55, 2018+ tiles). 120427 (copy to biogoship_diagnose_2018plus.csv) ran: a --wrap job logs to slurm-120427.out in the repo, not logs/; 120428 started, which needs it to have succeeded. 120428 (diagnose + diagnose2, all tiles) running. F1 120429 ✅ (finished 22:45 Dec 14): files to copy back. T1 120431 running; T2 120432 and T3 120434 pending |
| 2026-12-14 | 120434 | T3 j5_A_s1_60k submitted (60,000 steps, CHAIN=2, singleton: runs after T1 / T2) |
| 2026-12-14 | 120422 | G-fair2 ✅ (finished 17:33). First look (18S ridge, paired rows with temperature): + T adds ~+0.02 to both Granite (block 0.391 -> 0.411) and ours (v3 0.489 -> 0.510), so ours + T still beats Granite + T by +0.10 / +0.16 / +0.17 (block / cruise / event date). Full tables in RESULTS.md (Granite benchmark, G-fair2): T adds +0.01 to +0.04 to both; ours + T beats Granite + T by +0.08 to +0.23; Granite adds to ours only on blocks (+0.005 to +0.029) |
| 2026-12-14 | 120431 / 120432 | T1 j5n_A_s1 resubmitted as 120431, running (GPUs free again). T2 j5b_A_s1 resubmitted as 120432 (afterok prep, afterany 120431, CHAIN=1). T3 submitted as 120434. Check that 120376 / 120378 are gone (no duplicate T1 / T2) |
| 2026-12-14 | 120425-120429 | MUR pre-2018 120425 ✅: 130 days downloaded, 0 missing (archive now 3,420 days, 2011-09-29 to 2026-11-11). SST rerun 120426 ✅: SST for 1,800 of 1,800 points (every year), -1.8 to 31.5 C; tile-box SD median 0.059 C, gradient median 0.0183 C/km. 120427 copy of D3's 2018+ table, 120428 diagnose + diagnose2 on all tiles, 120429 F1 Florida physics groups (CPU) |
| 2026-12-14 | (login node) | D4 ✅ input z-scores: Bio-GO-SHIP inputs sit in the centre of the range (|z| > 3 for <= 1.1 %) but with a narrow spread (SD 0.28-0.5 at 488-678 nm vs Florida 1.2-1.9); Florida eDNA samples sit high in the green, 38-45 % beyond 3 SD under j5's statistics (14-22 % under v3). RESULTS.md, J5 tracker. Built: diagnose2 (D5: T x PC / SST x PC interactions, SST field SD + gradient), biogoship_sst.py field columns, scripts/physics_groups.py (F1). Physics on disk: CCMP global (102G), CMEMS sea level / currents / GLORYS MLD Florida subsets |
| 2026-12-14 | 120422 | G-fair2 submitted (EMB=stage2_j5, SUFFIX=_tc, causal, --extras temperature concat). D4 does not depend on D3 (it reads the J5 embeddings from 120283 and the normstats files); run it on the login node any time |
| 2026-12-14 | (laptop) | G-fair2 built: granite_fair.py `--extras temperature concat` (T as a cubic in standardised T: the 8-knot uniform spline made ridge blow up on rare cold samples, T-alone event-date R^2 -1.8 / -4.8 vs 0.13 / 0.10), compare.csv `ref` column, granite_fair.sbatch SUFFIX; inputs rebuilt with in-situ temperature. RESULTS.md: tracker "Why is Bio-GO-SHIP so much worse than Florida?" (7 candidate causes, tests, status) |
| 2026-12-14 | (laptop) | T3 (j5_A_s1_60k, 60,000 steps, singleton behind T2) added to the queue instructions; figure of G-fair (CatBoost, causal, paired): scripts/plot_granite_fair.py -> eval_results/granite_fair/granite_fair_bars.png (J5 labelled "Short global pilot") |
| 2026-12-14 | (laptop) | MUR pre-2018 fetch built: scripts/mur_days.py + cluster/mur_days.sbatch (service; the 130 sample days 2011-2017 not in the archive, ~88 GB into data/raw/mur_sst_extra; not via the manifest). biogoship_sst.py now takes several --mur-dir; biogoship_sst.sbatch adds mur_sst_extra when present. |
| 2026-12-14 | 120394 | G-fair ✅ (EMB=stage2_j5). 18S, Granite project's protocol: every E1 set beats Granite in every scheme, intervals excluding 0 (CatBoost v3 causal block 0.520 vs 0.375, cruise 0.489 vs 0.299, event date 0.553 vs 0.361); raw below Granite; v3 > j5 by 0.01-0.03. 16S: same, Granite all rows reproduces the project exactly (CatBoost 0.422 / 0.343 / 0.404); v3 causal 0.582 / 0.562 / 0.626 / 0.633 vs Granite 0.408 / 0.328 / 0.400 / 0.361 (paired). All 64 E1-vs-Granite intervals exclude 0. Files in eval_results/granite_fair/. RESULTS.md, Granite benchmark section. |
| 2026-12-14 | 120395 / 120396 / 120397 | D1 ✅ embed (v3_A_s1, j5_A_s1; causal 1,665 of 1,800 samples with a valid 3x3 observation, retro 1,627; E1 effective rank falls with pooling: j5 causal e1 108.7, e1r2 104.0, e1r5 96.3; v3 106.3 / 101.9 / 94.8). D2 ✅ MUR SST for 1,411 of 1,800 points (all 2018-2025 points; none for 2011-2017, 389 points: archive starts 2017-11-03), SST -1.8 to 31.1 C. So the D3 table is on SST-covered (2018+) tiles only. D3 diagnose (120397) running. |
| 2026-12-14 | (laptop) | Bio-GO-SHIP diagnosis built from your review: `--steps diagnose` (pcs 0 for E1 and Granite, + in-situ T, + MUR SST, wider E1 pooling e1r2 / e1r5 via `--pool-radii`), scripts/biogoship_sst.py + cluster/biogoship_sst.sbatch, scripts/input_zscores.py. Diagnose tested locally on the real bundle with fake embeddings |
| 2026-12-14 | (laptop) | G-fair built: scripts/granite_fair.py + cluster/granite_fair.sbatch; inputs file made (16S 1,118 rows, 913 in our evaluation set; 18S 1,099, 897). To run on CPU while the GPUs are blocked |
| 2026-12-14 | 120283 / 120284 / 120285 | E1 + E2 ✅ (J5 evaluation). Bio-GO-SHIP: checks reproduce Granite 16.86 / temperature 11.17 / Granite+T 16.60. Causal all KOs / C: j5 7.82 / 27.15 vs v3 5.13 / 11.63, Granite 13.99 / 44.16, temperature 8.06 / 39.07; j5+T 11.66 / 39.56 vs raw+T 12.34 / 39.39. Held-out blocks: j5 9.55 vs v3 5.47 (C 35.73 vs 16.48). Florida j5 - v3 eDNA causal -0.003 to -0.013 (18S -0.013 to -0.021), retro3 -0.021 to -0.025, SFER ties. CSVs in eval_results/biogoship_j5, stage2_j5; RESULTS headline 13. Pinned: Granite Florida R^2 0.25 here vs ~0.40 in the Granite project (different targets / split / metric); like-for-like rerun to build |
| 2026-12-14 | 120371 / 120373 → 120375 → … → 120378 / 120376 | T2 prep 120371 ✅. T2 120373 started on gpu-02 after the prep, found busy GPUs and resubmitted itself (120375, …); now 120378 (j5b, excluding gpu-[02-04]). T1 resubmitted as 120376 (j5n, excluding gpu-0[2-4]). Both pending with ReqNodeNotAvail: gpu-a100 has 4 nodes; gpu-01 is drained (NHC: /local not mounted) and Slurm lists gpu-02/03/04 as idle although tah568's VLLM workers fill all their GPUs, i.e. they run outside Slurm. Nothing can train until the admins fix this. 120378 to wait on 120376 (one full-GPU job at a time) |
| 2026-12-14 | 120368 → 120369 → 120370 → 120372 | T1 (submitted without --exclude) hit busy GPUs on gpu-02, gpu-03, gpu-04, then gpu-03 again; the check worked and stopped after 3 retries. All held by user tah568's VLLM workers (~77–80 GB per GPU, running 5–7 days). Retry 3 lost gpu-03 from the exclusion because --export split EXCLUDE=a,b at the comma; fixed (EXCLUDE passed through the environment). T2 prep 120371 running on gpu-06; T2 120373 pending (afterok:120371, afterany:120368). T1 to resubmit with --exclude=ptolemy-gpu-0[2-4] and 120373 re-pointed to it |
| 2026-12-13 | 120293 | T1 ❌ again on ptolemy-gpu-03 (17:07): nvidia-smi before start showed all 4 GPUs at 80.8 of 81.9 GB already in use, then CUDA out of memory at set_device. Same as gpu-02: GPUs handed out while something else holds them (two nodes; for the admins). train.sbatch now checks the GPUs first: if any has > 2 GB in use it logs the holding processes, resubmits itself excluding that node (up to 3 times, GPU_RETRY) and exits before queueing a follow-on. T2 120288 to be held and released by hand once T1 runs |
| 2026-12-13 | 120290 / 120293 | T1 resubmitted off gpu-02: the first try (120290, a garbled paste) ended at once; 120293 = j5n_A_s1 running on ptolemy-gpu-03 (--exclude and EXCLUDE=ptolemy-gpu-02). 120288 (T2) re-pointed to afterok:120287 + afterany:T1, excluding gpu-02 |
| 2026-12-13 | 120286 / 120289 | T1 j5n_A_s1 ❌ on ptolemy-gpu-02, 7 s after start: `CUDA error: out of memory` at torch.cuda.set_device on ranks 1-3, i.e. the node's GPUs were already occupied (not our code; 119159 failed the same way there). Follow-on 120289 no longer in the queue. Fix: resubmit T1 with --exclude=ptolemy-gpu-02 and EXCLUDE=ptolemy-gpu-02 (train.sbatch now passes it to its follow-ons and logs GPU memory in use at start); point 120288 at the new T1 and exclude gpu-02. Worth reporting gpu-02 to the admins |
| 2026-12-13 | 120283-120288 | J5 round 2 submitted: 120283 E1 embed (v3_A_s1 + j5_A_s1 on Bio-GO-SHIP, 1g slice), 120284 E1 bench (paired split extended report, after 120283), 120285 E2 Florida eval stage2_j5 (1g slice), 120286 T1 train j5n_A_s1 (natural share), 120287 T2 prep (j5_biogoship_only sequences + normstats), 120288 T2 train j5b_A_s1 (after 120287 ok and 120286) |
| 2026-12-13 | 119161 / 119159 | J5b train j5_A_s1 ✅ 30,000 steps in 43.07 h (ended 03:40 CST Dec 13; follow-on 120048 cancelled itself): 24.8 seq/s, loader wait 11.95 % (start 44 %, settled), 26.3 GB; last 8 recon 0.41-0.69 (OLCI 0.85-1.24, PACE 0.15-1.04, MODIS 0.11-0.46, VIIRS 0.26-0.50); effective rank E1 112.2. 119159 = the leftover follow-on of the cancelled v3_A_s2 (118787): started 03:40:41 on gpu-02, failed 8 s later (rank 2 exit 1, during setup); not needed (seeds only for finished products), nothing else queued for it. Next: J5 round 2 (E1 / E2 = J5c with temperature and split, T1 = J5n natural share, T2 = corridors only) |
| 2026-12-12 | 120053 / 120054 (L5e) | eval stage2_p ✅ (P nophys embed, then A + P with physics, --with-paces nophys, + physics/all). eDNA causal P - A: rotate -0.005, siteout +0.000 [-0.008, +0.007], blockout +0.006 [-0.000, +0.012]; P - (A + physics/all) -0.022 to -0.032 (retro3 tie +0.002 to +0.010); P - A grows with the window (retro3 +0.024 to +0.029); SFER P - A siteout -0.087, blockout -0.099 (P@nophys -0.012 / -0.034); P@nophys ~ A on eDNA (-0.015 to +0.013); P + phys - P +0.005 to +0.018. P fails the rule; RESULTS.md "P evaluation", headline 12 |
| 2026-12-11 | 119161 (J5b head) | j5_A_s1 started 08:33 CST Dec 11: 5,974,806 anchors; biogoship 5,105,909 in 6,525 tiles, florida 868,897 in 161 tiles (v3_A_s1 had 858,365 on the same tiles: likely extra observations from the biogoship_global index phase on Florida tiles), shares 0.500 / 0.500. Step 80: 22.6 seq/s, loader wait 44 % (A_s1 run average 22.8 %), 25.8 GB; at this speed ~47 h, so the follow-on 120048 may be needed |
| 2026-12-11 | 118884 / 119161 | train v3_P stopped at the 48 h limit at step 29,519 of 30,000 (46.97 h, 22.4 seq/s, loader wait 27.9 %, 26.9 GB; ended 08:33 CST Dec 11); lr at the cosine floor (~1.35e-6), so the checkpoint is P's final weights: evaluate it (L5e) and cancel follow-on 119360. Last 8 records (steps 29,360-29,500): recon 0.44-0.66, OLCI 0.87-1.16, PACE 0.21-0.76, MODIS 0.17-0.58, VIIRS 0.26-0.51; effective rank E1 93.8 (A 122.9). 'Mean of empty slice' warnings (data.py raw_mean over all-invalid cells) are harmless. Slurm started J5b 119161 (pending since Dec 9, dependency met) before P's follow-on 119360 (just submitted): priority, not a fault. J5b started 08:33 CST Dec 11, follow-on 120048 queued (CHAIN=0) |
| 2026-12-10 | 119163 / 119164 (L5d) | eval stage2_n3 + stage2_n3_resid ✅ (A, N1, N3 re-embedded; A and N1 reproduce stage2_n1 exactly). CSVs in eval_results/stage2_n3_reside/ (+ residual/). eDNA causal N3 - A: rotate -0.006 [-0.008, -0.002], siteout +0.007 [+0.000, +0.014], blockout -0.009 [-0.019, +0.001]; N3 - N1 blockout -0.013 [-0.021, -0.005]; retro3 N3 - A -0.037 to -0.056 on every split. Residual: N3 gain from PISCES PO4 not smaller than A's (eDNA siteout -0.0000). N closed; RESULTS.md "N3 evaluation", headline 10 amended |
| 2026-12-09 | 119162 (J4 extended rerun) | ✅ extended + report on the R71 bundle (1,628 causal / 1,595 retro tiles); CSVs in eval_results/biogoship_v3_n1_r71/. Paired, causal: all KOs A 5.13, N1 5.19, raw 5.19, Granite (same 1,162 tiles) 13.99; C A 11.63 (pre-R71 23.27: halved, now below raw 15.26), N1 24.50, Granite 44.16; N1 lowers A 3.41 -> 1.68, Dp 3.26 -> 0.96. Extended causal all KOs A 7.71, N1 6.32, raw 3.58. Gap to Granite unchanged; N1's C advantage real and larger (+12.9). Headline 11 updated |
| 2026-12-09 | 119160 | J5a ✅ sequences + normstats for j5_florida_biogoship (09:02-09:09 CST Dec 9 for normstats). normstats rrs 2,996 obs, 183 bands, s(443) 1.20e-4 (Florida 1.32e-4); surface 3,000 obs, 122 bands, s(443) 1.24e-3 (Florida 1.33e-3); PACE ridge 348,018 spectra, 36 heritage bands, alpha 1e-4, hold-out variance explained 0.949 (Florida 0.971: open-ocean PACE spectra less predictable from heritage bands, or more varied) -> train_stats/j5_florida_biogoship/. Sequences (retro, all): train 5,974,806 anchors on 6,686 tiles (PACE 526,275), i.e. Florida 858,365 on 161 tiles (as v3_A_s1) + corridors ~5,116,441 on ~6,525 tiles (natural Florida share 14.4 %); per year 2018-2025 402,205 / 146,033 / 396,906 / 355,133 / 406,497 / 667,206 / 2,253,091 / 1,347,735 (2024-25 = the seasonal windows). val 116,187 (998 tiles), test_temporal 242,685 (1,024), test_geo 1,877,397 (2,194). With 50 / 50 sampling over 30,000 x 128 = 3.84 M sequences: each Florida anchor is drawn ~2.2 times (v3_A_s1 ~4.5), each corridor anchor ~0.38 times. The sequence summary has no per-domain column (domain counts are printed in the training log) |
| 2026-12-09 | – | Decision (user): N dropped (no N repeats, no PN; PISCES not trusted as a model input/target); seed repeats only for finished products, so v3_A_s2 can be cancelled if still pending. Jobs: 118787 = v3_A_s2 (running since 23:51 CST Dec 8; cancelled by you per this decision), 118884 = v3_P (pending, next), 119161 = J5b j5_A_s1 (pending, after P) |
| 2026-12-09 | 119154 | L5c residual-phosphate test ✅ (stage2_n1_resid; 8,406 samples with PISCES): adding PISCES PO4 to E1 gains <= 0.006 R^2 for A and N1 alike (eDNA siteout A +0.0049, N1 +0.0044, difference -0.0005 [-0.0020, +0.0008]; blockout +0.0035 / +0.0050); no sign N1 put phosphate into E1, little was missing. RESULTS.md "Residual-phosphate test" |
| 2026-12-09 | 118786 | train v3_N3 ✅ 30,000 steps in 45.1 h (ended 23:51 CST Dec 8; follow-on 118862 cancelled itself): 23.7 seq/s, loader wait 15.1 %, 26.7 GB; last 8 recon 0.39-0.63 (OLCI 0.78-1.49, PACE 0.13-1.07, MODIS 0.16-0.26, VIIRS 0.21-0.52), nut 0.061-0.221 at weight 0.4349; effective rank E1 221.9. v3_A_s2 started next (ahead of P). Next: L5d (evaluate N3) |
| 2026-12-09 | 119157 | J4 rescore v3_n1 with the R71 bundle: Granite check 16.86 / 51.87 / 13.18 / 13.01 / 15.57 / 10.68 / 20.01 (= R71); paired and pace written (pace still degenerate, ~ -1e30); extended ❌ ValueError NaN in SplineTransformer: 2 HiSeq I09N-2016 samples (I9N2016_014, _015) have no read pairs. Fixed (left out; the bundle has them in no tile); Granite expected values now follow the bundle version. j5_A_s1 submitted (J5a / J5b). J5 choices written to the decision log |
| 2026-12-08 | – | J5 built (your decision: now, optical only): config/j5_florida_biogoship.yaml (scripts/make_j5_config.py), regions with a training domain, geographic blocks per domain (Florida blocks unchanged), domain_share 0.5 / 0.5, runs record their normalisation statistics and evaluation embeds each run with its own. Next J5a (sequences, normstats), J5b (train j5_A_s1) |
| 2026-12-08 | – | Decision (user): N open until N3 / P / A seed 2 / residual test / J4 rescore are in; no further N and no PN before reassessing; next environmental inputs = more physics (temperature, currents / waves, depth), temperature in every model. Decision log "Stage 2 on A" |
| 2026-12-08 | bgs embed / bench v3_n1 | J4 on v3_A_s1, v3_N1 ✅ but with the pre-R71 bundle (Granite check 17.60 / 53.80 = old values): all KOs A 5.15, N1 5.07, Granite (same 1,162 tiles) 14.42, raw 5.10; C A 23.27, N1 30.58, Granite 46.02. PACE subset step degenerate (~ -1e30). Extended step now uses read pairs as the depth covariate. Coastal check: PISCES vs measured SFER Spearman PO4 0.03, NO3 -0.16 at every depth class. Next: replace the bundle and rescore |
| 2026-12-08 | 118954 | L5b eval stage2_n1 ✅ (v3_A_s1, v3_N1; 14:04 CST Dec 7 to 03:26 CST Dec 8): causal 10,725 samples, 9,992 with a valid observation in the 3x3 cells (1,994 with PACE), 2,045 s per window/pace on the 1g slice at batch 4; effective rank at the samples: A e1 126.3, e3 295.8; N1 e1 184.7, e3 387.8. Analysed (scripts/stage2_compare.py; RESULTS.md Stage 2): N1 - A eDNA siteout +0.007, blockout +0.004; SFER PO4/NO3 R^2 < 0 for every set; A + physics/all - A eDNA +0.020 to +0.032 on every split |
| 2026-12-08 | 118970 | K4b ✅ Bio-GO-SHIP index re-exported: tile_observations 100,534,187 rows, overpasses 413,767,549 rows (0 stale rows). All seven products done, 0 clipped: granules / stored tiles / overpasses: MODIS-Aqua 18,538 / 10,814,917 / 65,054,035; OLCI-A 14,400 / 4,966,248 / 16,829,671; OLCI-B 13,634 / 4,657,592 / 15,920,032; PACE AOP 10,545 / 9,579,546 / 43,819,569; VIIRS-J1 18,162 / 23,366,319 / 96,561,792; VIIRS-J2 13,856 / 22,950,375 / 73,335,560; VIIRS-SNPP 18,965 / 24,199,190 / 102,246,890 (108,100 granules = the manifest). J4 made v3-ready (store from the runs, stats_dir per store, point tiles only); 106 tests pass |
| 2026-12-07 | 118873 | K4b re-export ❌ prune removed 0 stale rows, then ArrowInvalid "offset overflow": a 1e8-row text column passes 2 GB when the sort concatenates chunks (32-bit string offsets). Fixed: large_string while exporting, one chunk per column, plain string in the file (tested with a 2.3 GB column). Rerun K4b |
| 2026-12-07 | 118946 / 118948 / 118949 | L5a ❌ CPU env has no torch (scripts import evaluate) -> ✅ 118948 in oefm_gpu: PISCES 8,406 of 10,725 samples, physics 10,725 of 10,725. L5b ❌ CUDA OOM on the 1g.10gb slice at batch 16 -> --batch 4. L5 split: PISCES moved to a CPU job (L5c) so its 2,319 missing samples do not leave the A vs N comparison |
| 2026-12-07 | 118786 | train v3_N3 running (started 02:44 CST Dec 7): nutrient weight calibrated over 800 micro-batches, reconstruction 3.3469, nutrient 2.3087 -> scale 1.4497, weight 0.3 x scale = 0.4349. At step 4,360 (6.5 h): recon 0.48-1.08, nut 0.44-0.46, 23.9 seq/s, loader wait 11 %, 26.5 GB -> ~45 h for 30,000 steps (CHAIN=1 covers an overrun). Next in the queue: v3_P |
| 2026-12-07 | 118785 | train v3_N1 ✅ Training complete (follow-on 118826 cancelled itself), 06:34 CST Dec 5 to 02:44 CST Dec 7 = 44.2 h (v3_A_s1 34.9 h: the nutrient targets slow the loader). Nutrient weight calibrated over 800 micro-batches: reconstruction 3.3173, nutrient 2.2574 -> scale 1.4695, weight 0.1 x scale = 0.1470. Last 8 records: recon 0.39-0.64 (OLCI 0.78-1.46, PACE 0.13-1.30, MODIS 0.16-0.24, VIIRS 0.21-0.51; = A), nut 0.099-0.253, 24.2 seq/s, loader wait 7.3 %, 26.7 GB. Effective rank E1 197.1 (A 122.9). RESULTS.md Stage 2 |
| 2026-12-05 | 118167 | benchmark P+N on v3 (arm A, physics + nutrients) ✅: 46.70 M params (A 40.2 M), 4 GPUs x 32, length 16, 290 steps timed, 26.3 seq/s, loader wait 33 %, peak 27.3 GB per GPU -> projected 40.6 h for 30,000 steps. P fits in memory at batch 32, no settings change. Calibration in the benchmark: reconstruction 3.3008, nutrient 1.5100 -> scale 2.1859, weight 0.1 -> 0.2186 |
| 2026-12-05 | 117953 | train v3_A_s1 (arm A on the v3 tile store, seed 1) ✅ 30,000 steps in 34.9 h, started 19:13 CST Dec 3, ended 06:09 CST Dec 5; follow-on 117955 cancelled itself. 40.2 M params, 4 GPUs x 32, 858,365 anchors. 30.6 seq/s, 26.7 GB peak, loader wait 22.8 % (v2 runs ~0.1 %: the v3 reader is slower, worth a look before the global run). Last 8 records: recon 0.39-0.69 (OLCI 0.80-1.52, PACE 0.13-1.45, MODIS 0.16-0.26, VIIRS 0.22-0.54). Effective rank of E1 122.9 at step 30,000. The logged lr reads 0.0 at the start and end only because the log rounds to 4 decimals (warm-up and min_lr 1e-6). Evaluation waits for the N runs (one L5 job for all v3 runs) |
| 2026-12-07 | 118784 | Bio-GO-SHIP stream (seven products): last batch tiled (176 granules), "nothing left to download", tile_observations index written (100,534,187 rows), then OOM-killed (256 GB) exporting the overpass table: the export held both tables as pandas Python strings. Fixed: Arrow export, dictionary-encoded text, sorted slices (`tiling3._table_arrow`, `_write_sorted`); same file schema. Also fixed `sena`: NaN azimuths were cast to 0 and 0-360 deg overflowed int16 above 327.67 deg (now (-180, 180], NaN -> FILL; `sena` is not read by any model or evaluation). Re-export with prep STEPS="index3 status" (K4b) |
| 2026-12-01 | – | Decision (user): stage 2 with A, after the D7 check. D5 second seed cancelled; D7 (ν 0.7) training. Built the sensor-identity test (`oefm/model/sensor_id.py`, `--steps sensor`; I7) |
| 2026-12-01 | login | a_vs_d3 --split on eval_pressure6: held-out sites A - D5 causal +0.100 [+0.093, +0.109] (D5 >= A 1.4 %), blockout +0.092 [+0.083, +0.104] (1.4 %); A leads every eDNA family incl. nmf_k5. By the 2.11 rule on new sites: A wins clearly |
| 2026-12-04 | – | Queue: v3_A_s1 training, P+N benchmark waiting behind it (one GPU allocation at a time). v3_A_s2 postponed until after the nutrient runs (user). Bio-GO-SHIP stream still running |
| 2026-12-04 | 117855 (eval_concat7) | A + D5 concatenated: eDNA A - (A+D5) siteout +0.0210 [+0.0172, +0.0237] (A+D5 >= A 24.3 %), blockout +0.0142; SFER siteout A+D5 - A: Chl +0.013, Si +0.024 [-0.001, +0.052], PO4 +0.045 and NO3 +0.021 (both R^2 < 0). Fails your rule: not offered. Granite on held-out stations: A - Granite siteout +0.1229 [+0.0880, +0.1625] (Granite >= A 1.8 %), blockout +0.1166. RESULTS.md created (results moved out of this file verbatim); sensor-identity wording corrected (D5 MODIS-OLCI 2AFC 0.897, not >= 0.97) |
| 2026-12-03 | (prep crop physics) | L3a ✅ v3 physics cube (tiles/v3/physics/pilot_florida_gulf/): 13 variables, days with data sst / sst_error 99.1 %, wind u / v / speed 97.8 %, precip 99.1 %, adt / sla / geo_u / geo_v 99.2 %, current_u / v 99.1 %, mld 99.8 % (glorys_mld:mlotst, 111 files cropped). v3 PISCES targets built (targets: 2 outputs, v2 + v3). Next: L3d benchmark |
| 2026-12-03 | 118132 | MLD inventory ✅ 111 monthly subsets, 0 days uncovered: GLORYS MY runs to 2026-10-27, anfc (cmems_mod_glo_phy_anfc_0.083deg_P1D-m) from 2022-06-01; no interim dataset needed. Catalogue no longer knows cmems_obs-mob_glo_phy-cur_my_0.25deg_P1D-m (GlobCurrent MY): pilot unaffected (116 files already verified), fix the ID before a new region. Built scripts/physics_features.py (P control: physics at the sample, downstream) |
| 2026-12-03 | 117967 / 117968 / 117969 | MLD inventory ❌ DatasetNotFound cmems_mod_glo_phy_myint_0.083deg_P1D-m (whole inventory stopped); download had nothing to fetch; prep crop+physics+targets running (its physics cube will have no MLD: rerun physics after the MLD download). Fixed: unknown CMEMS IDs skipped with a warning; interim ID removed until confirmed |
| 2026-12-03 | – | L3b/c built: arm A + stage2 physics (PhysicsTokens, 2 zero-init cross-attention fusion blocks, dropout 0.3), linear nutrient head on coarse-pooled E1 with loss-ratio calibration (200 steps), evaluation --pace nophys / --with-paces / concat after extras, scripts/pisces_features.py and residual_phosphate.py, benchmark.sbatch OVERRIDES/TAG. 99 tests pass. Steps L3d (benchmark), L4 (runs) |
| 2026-12-03 | – | L3a built: physics cube and PISCES targets on v3 tiles (per-tile zone projections), PISCES per 4 x 4 coarse cell, GLORYS MLD product + physics variable (origin model, log), physics normalisation and origin in the cube, loader returns coarse targets; prep.sbatch gains `targets` and PRODUCTS for crop. 92 tests pass |
| 2026-12-03 | (rerun) | L1 index3 + sequences + normstats (v3) ✅. Training anchors (retro, all) 858,365 on 161 train tiles (v2: 932,992; -8 %, expected from the v3 cloud tile rule and the clean-cell valid fraction); 2018-2025 per year 65,828 / 46,832 / 69,663 / 101,731 / 103,629 / 121,023 / 161,139 / 188,520; PACE train anchors 50,811 (2024 20,691, 2025 30,120). val 36,913 (PACE 5,282), test_temporal 67,650 (15,298), test_geo 53 tiles 271,840 (16,423). Tiles 293: train 161, geo_test 53, buffer 79. normstats rrs 2,996 obs, 183 bands, s(443) 1.32e-4; surface 3,000 obs, 122 bands, s(443) 1.33e-3; PACE ridge 362,461 spectra, 36 heritage bands, hold-out R^2 0.971 -> tiles/v3/train_stats/pilot_florida_gulf/. Ready for L2 |
| 2026-12-03 | 117943 | L1 sequences + normstats (v3) ❌ normstats `BoundsCheckError` (row past the store's 368 tiles): stale v3_tiles rows from re-tiles that stored fewer tiles. Fixed: record() deletes a granule's rows first, index3 prunes rows whose overpass is not stored, loader verifies tile ID per row. Also its v3 sequence summary overwrote the v2 file (path fixed). Rerun with STEPS="index3 sequences normstats" |
| 2026-12-03 | – | L1 v3 loader built: v3 stores read into the v2 sample format (training-mask reflectance from clean means, OLCI 1.2 km from 300 m), catalog_v1 region tiles (293 pilot tiles), tile store recorded per run and applied in evaluation, v3 statistics apart from v2's. 87 tests pass. Next: L1 sequences + normstats job, then L2 |
| 2026-12-03 | – | Decisions (user): stage 2 on A with arms P / N / PN; JEPA parts dropped; linear nutrient head on coarse-cell-pooled E1 (PO4, NO3), weights 0.1 / 0.3 scaled by the starting loss ratio; physics input only incl. modeled MLD; A on v3 with two seeds first; rule fixed before results (siteout + blockout, seed spread, >= 75 % cruises, location-season baselines; N never scored on PISCES; residual-phosphate test). Step L |
| 2026-12-03 | eval_transfer7 | MODIS-only transfer: shift cost (all-sensor probe on MODIS-only embeddings) eDNA A +0.022 / D5 +0.016 (rotate), +0.030 / +0.019 (siteout); raw +0.14 / +0.19. A - D5 eDNA siteout all_modis +0.084 [+0.072, +0.098]: A's lead survives. SFER siteout: A shift cost +0.091 [+0.027, +0.170], D5 +0.021; refitting on MODIS-only removes it. A+D5: rotation best, new stations below A (eDNA 0.234 vs 0.255). Decision log "MODIS-only transfer" |
| 2026-12-03 | – | Built `--concat` (A + D5 joined E1), `--pace modis` (MODIS-only context) and `--robust transfer` (all_all / all_modis / modis_modis; scripts/transfer_test.py); a_vs_d3.py --datasets (SFER). Step I8. SFER held-out stations from eval_stage1_7 (A - D5, years 95 %): siteout Si -0.037 [-0.088, +0.010], Chl +0.014 [+0.004, +0.023], PO4 -0.096 (R^2 A -0.172, D5 -0.076), NO3 -0.039 (both < 0); blockout Si +0.006, Chl +0.036 [+0.023, +0.047]. D5's SFER lead on new sites is mostly less-negative PO4 |
| 2026-12-03 | eval_stage1_7 | D7 check: A - D7 siteout causal +0.100 [+0.088, +0.113] (D7 >= A 0 %), blockout +0.096; D5 - D7 siteout +0.001 [-0.004, +0.006] (tied); rotation A - D7 +0.008. D7 fails the rule: stage 2 with A. Sensor identity: E1 identifies the sensor in every arm (cross-family 2AFC A 0.999, D5 0.973, D7 0.995); sensor shift / scene shift A 0.49-0.56 (≈ input), D5 0.15-0.17, D7 0.19-0.20. Downstream (MODIS-only) harm not yet tested. a_vs_d3.py labels now name a and b |
| 2026-12-02 | eval_pressure5 | Pressure tests on all five stage1_5 arms. JEPA arms B / C collapse on new stations (16S siteout -0.078 / -0.048; below meta_rff, wins vs best baseline 2.5 % / 3.2 %): their rotation score was site recognition only. Transfer to new stations rises with reconstruction weight (16S siteout ν0 -0.08, ν0.1 0.156, ν0.3 0.161, ν0.5 0.198, A 0.311). SFER: D (ν 0.1) best on new sites 0.207. BioGO-SHIP K4: 49 % of files / ~59 % of 10.2 TB tiled (MODIS, OLCI-A/B done; PACE AOP 64 %; VIIRS x3 not started; 0 failed) |
| 2026-12-01 | eval_pressure6 | Pressure tests: under the year rotation site_season (0.336) matches A (0.325) / D5 (0.320); on held-out stations site_season collapses (-0.033) and the embeddings keep A 0.265, D5 0.166, D3 0.132. Drop to siteout: A 16-18 %, D5 46-47 %, D3 54-58 %. A beats the best baseline on new sites by +0.172 [+0.150, +0.196] (99 % of cells), D5 +0.073. SFER: drops 15-27 %, D5 best on new sites. Decision log "Pressure tests" |
| 2026-11-30 | – | Built I6: where-and-when baselines `meta_rff` and `site_season` in every probe, robust step `spatial` (randfold / siteout / blockout, same test years as the rotation), `scripts/pressure_tests.py`; commands for the D5 second seed (`run.seed=20261113`) and D7 (ν 0.7) |
| 2026-11-30 | 116818 log | D5 amplitude: e1 log_amplitude_r2_cv 0.987, rel_distance 0.592 / 0.367, blue/green cv 0.778 (best of A / D3 / D5): passes everything. Focused 18S phyto groups: D5 best embedding (causal -0.030 vs A -0.655, D3 -0.722), 3 cruises, wide intervals. Every measured criterion now favours D5 or ties; decision 2.11 is the user's |
| 2026-11-30 | stage1_6 CSVs | D5 >= D3 in 61 of 81 e1 probe cells (mean +0.0196), >= A in 44 (+0.0102); 2024 bootstrap: D5 13 cells above A / 5 below (D3 8 / 13). D5 keeps silicate (4 of 4 windows above A) and CRCP fish gains and adds PO4; 16S finer families still favour A. Decision log "D5 beyond eDNA"; amplitude from the log pending |
| 2026-11-30 | stage1_6 eval, subsample_d5 array | A vs D5 full set: causal D5 >= A 48.6 %, +0.0044 [-0.0062, +0.0204]; all windows 46.1 %, +0.0042 [+0.0016, +0.0068] -> tied by the rule (D3 was 34.3 %, +0.0221). Few labels: random 393 +0.0198 [+0.0131, +0.0278] (D3 +0.0375), strict +0.0310. eval_granite_strict6 never ran and is not needed (summarise now uses the strict re-run when --strict is absent). Waiting for the stage1_6 probe / amplitude / focused tables to compare D5 with D3 beyond eDNA |
| 2026-11-30 | subsample array (21 tasks) | I5 ✅: random strict-size subsets reproduce the strict-subset lead: causal A - D3 +0.0375 [+0.0266, +0.0484] (strict +0.0374, full +0.0221), seed spread [+0.0267, +0.0504], D3 >= A 25.5 %; all windows +0.0409 (strict +0.0425). 101 % / 93 % of the gap is training-set size; closeness adds nothing. Strict re-run check exact (2.8e-17). `subsample_control` now takes RUNS / EMB / PREFIX for D5 |
| 2026-11-30 | 116749 | train stage1_D5 (arm D, ν 0.5) ✅ 30,000 steps in 27.4 h, started 19:24 CST Nov 28, ended 22:50 CST Nov 29; follow-on 116750 cancelled itself. 39.0 seq/s, 34.5 GB peak, loader wait 0.08%. Last 10 records: pred 0.0044-0.0067 (per sensor 0.0017-0.0108), SIGReg 2.08-2.22, PACE residual 0.010-0.043, recon 0.34-0.52 (OLCI 0.57-0.93, PACE 0.12-0.90, MODIS 0.13-0.39, VIIRS 0.25-0.76), amp 0.0029-0.0037, total 0.28-0.37. Reconstruction is about the same as D3 (0.37-0.59) and D (0.37-0.55): the larger ν changes the weighting, not the reconstruction it reaches. Effective rank of E1 281 (D3 269, D 295; dipped to 148 at step 600, then rose steadily; no collapse). Next: the stage1_6 evaluation (I4) |
| 2026-11-29 | – | Built the I5 sample-size control (`scripts/subsample_control.py`, `cluster/subsample_control.sbatch`): 20 random strict-size subsets (per-year counts matched) plus a strict re-run check; tests confirm the noise-column restriction reproduces the strict run row for row |
| 2026-11-29 | login | a_vs_d3.py on the Granite runs: A - Granite causal +0.144 [+0.124, +0.168] (tile), +0.076 [+0.061, +0.085] (strict); Granite >= A in 0 % / 11.4 % of cells. A - D3 on the strict subset: causal +0.037 [+0.025, +0.047], D3 >= A 28.6 % (full set: +0.022, 34.3 %) |
| 2026-11-29 | 116748 amp_cv, granite robust | Amplitude CV metric: every arm passes at E1 (0.986-0.988); the earlier A/D/D3 fails were the probe. B/C still fail rel_distance. Granite bootstrap (2024): tile delta vs A -0.196 (51/56 below 0, none above); strict -0.094 (13/56 below, none above). Stream 116713: 1,035 granules failed before the fix |
| 2026-11-29 | 116713 | Bio-GO-SHIP stream: OLCI EFR granules FAILED "Shape of array too small to calculate a numerical gradient": the crop to pixels near a zone was 1 column wide where only the swath edge touches a member tile. Fix: `tiling3._min_span` widens crops to >= 3 rows/columns (crops already >= 3 unchanged, so no existing tile changes); `footprint_pairs` returns empty below 2 columns. Failed granules keep their raw file (status verified) and are retried at the start of every stream batch, so `git pull` is enough: each batch spawns fresh workers and records the commit then |
| 2026-11-28 | login | a_vs_d3.py ✅: causal 70 cells, D3 >= A 34.3 %, mean A-D3 +0.0221, years 95 % [+0.0082, +0.0389]; all 280 cells 32.9 %, +0.0200 [+0.0138, +0.0262]. Between the rule's cases; D3 wins nmf_k5, A wins finer families. Decision log "A vs D3 on eDNA" |
| 2026-11-28 | laptop | A vs D3 from the 116711 rotation log: D3 > A in 92 of 280 eDNA cells (33 %), between the rule's two cases; `scripts/a_vs_d3.py` for the intervals (I3). Amplitude: features present in the tokenizer; synthetic E1 probe overfits (blue/green R^2 -1.55 A, -0.72 D3), CV-ridge metric added (I4). nu 0.5 run planned (I4) |
| 2026-11-28 | 116743 / 116744 (robust) | Robustness step ❌ "probes: no embeddings for window": --embeddings-from / --extra-features not passed to the module robust.py imports under `python -m`. Fixed (evaluate.main sets them on oefm.model.evaluate too; test runs it via `python -m`). Rerun `--steps robust` for both. Spearman added to the decision log |
| 2026-11-28 | 116743 / 116744 | Granite I2 probes ✅ (tile / strict): Granite below stage1_A/e1 in 111 of 112 eDNA cells; retro3 family means 16S 0.249 vs 0.456 (tile), 0.319 vs 0.413 (strict); 18S 0.124 vs 0.351, 0.191 vs 0.302. See decision log "Granite benchmark". Rotation table not in the log yet |
| 2026-11-28 | 116741 / 116742 | Granite I2 (tile / strict) ❌ cancelled: the evalsets run that crashed (10:40) had already written `eval/matched/moana_matchups.csv.gz` (1,090 rows, `dataset` column edna_16S); the probes read every matched `*.csv.gz` and took it as a second edna_16S set in the retro windows (`probes edna_16S/retro: extra features granite/...: 240 of 1090`). 116711 predates the file, so step I is clean. Fix: `evaluate.matched_files` reads only `<dataset>.csv.gz` whose dataset column matches the name, logs anything else. Move the stray file aside and resubmit I2 |
| 2026-11-28 | login | evalsets after the eclipse exclusion ✅: counts unchanged from 116353/116167: eDNA 16S/18S test 183 (PACE >= 1: 100, >= 2: 92), train 730; CRCP test 1,057 (1,027/995), train 1,961 (1,942 usable); MaxN test 616 (616/616), train 3,189 (2,821 usable); SFER test 465 (464 usable, 459/457), train 2,709 (2,433 usable; PACE 346/329). The excluded afternoon changed no sample's usability. Next: Granite jobs (I2) |
| 2026-11-28 | 116737, login | evalcover with the eclipse exclusion ✅: 11,823 evaluation points; 1,105 observations excluded (2024-04-08 15:30-21:30 UTC). `evalsets` then crashed (KeyError label_split): moana_matchups.csv.gz, written into eval/ by the MOANA step, was read as a target set. Fixed (non-target files skipped) |
| 2026-11-28 | - | Eclipse exclusion widened to 2024-04-08 15:30-21:30 UTC, lon -120..-50, lat 0..60 (your call: partial phase over the Americas to ~21 UTC; one day, generous margin). Applied to imagery in training, evaluation embeddings (incl. raw baseline features and Bio-GO-SHIP points; all via loader.TileSequences) and evaluation matchup counts (evalcover), via oefm/exclusions.py; in-situ samples are never dropped. Stage 1/1.5 training and step I (116711) ran before it; refresh the matchups (evalcover + evalsets) |
| 2026-11-26 | 116711 | step I evaluate, five runs, TAG=stage1_5 ✅ finished 14:38 CST (only the last 50 lines pasted so far). Focused fish, test-year rotation (median D^2 / Spearman, delta vs habitat): CRCP causal: habitat -0.024/0.331, meta -0.030, raw -0.030, A -0.081/0.386, B -0.023, C -0.023/0.379, D -0.025/0.377, D3 -0.018/0.400 (+0.006); seasonal: A -0.110 (-0.084), C -0.016 (+0.011), D -0.027, D3 -0.015/0.402 (+0.012). MaxN causal: habitat 0.054, meta 0.134 (+0.080), raw 0.085, A 0.099, B 0.071, C 0.089, D 0.086, D3 0.091; seasonal: meta 0.136 (+0.085), raw 0.097, A 0.095, D 0.082, D3 0.089. No embedding beats metadata on MaxN; CRCP all D^2 <= 0 (shallow reefs) |
| 2026-11-26 | 116714 | K1c.5 re-tile Florida SFREFL with valid-range masking ✅ 1,776/1,776 done, 6.4 s per granule wall, clipped 0 (was 291,515,357); stored tiles 3,301,817 and overpasses 7,773,498 unchanged. Next: purge SFREFL raw |
| 2026-11-26 | login, 116712 | Bio-GO-SHIP stream (7 products, no SFREFL/BGC, CHAIN=5) submitted. Range check read like tiling: SFREFL rhos valid range -0.05..1.5 (file attrs); above valid_max 1e-4..9e-4 of values (479-56,914 per sampled granule), all on CLDICE pixels (100 %), mostly HISATZEN, in 719-835 nm (values to 52.8) and 346-375 nm (to 2.4); below valid_min <= 375 per granule. Eclipse granule 20240408T181326: 3.25 % of values below valid_min (UV to -0.97), 210,648 of 544,416 pixels, 1.1 % with no flag set. PACE AOP Rrs (valid -0.01..0.10): below valid_min 0-1,583 values per granule (<= 1.1e-4; floor -0.01553 = int16 minimum) in 346-~400 nm, above 0-119; all on flagged pixels (PRODWARN, STRAYLIGHT, CHLFAIL, MAXAERITER, ATMWARN); 0 clipped in K2. purge-raw report: 22,559 of 22,559 non-SFREFL Florida raw files tiled (2,641.9 GB) |
| 2026-11-26 | login | K1c.2 fill check, 8 Florida granules per product: same pattern as the 2-granule check. Rrs all-band fill 100 % with ATMFAIL, CLDICE, HILT, LAND, BOWTIEDEL (VIIRS), NAVFAIL (OLCI), SEAICE (PACE 1.000, VIIRS 0.994-1.000), HISOLZEN (0.94-1.00); none of the deferred-policy bits reaches 100 %: HISATZEN 0.83-0.89 all-band fill, HIGLINT 0.51-0.85, MODGLINT 0.56-0.80, COASTZ 0.45-0.75, STRAYLIGHT 0.25-0.70, HIPOL 0.25-0.65, ATMWARN/LOWLW/MAXAERITER up to 0.45/0.51/0.56 (OLCI-A), COCCOLITH, TURBIDW, OPSHAL <= 0.007; no bit set: never fill. SFREFL rhos: all-band fill 0 for every flag; any-band fill up to 0.09 (HIPOL, HISATZEN). K1c.3 test_ddp in envs/oefm_gpu: 2/2 OK (379 s). sfrefl_range_check (fixed) found 0 values outside -0.1106..2.5107 in 8 raw granules incl. the eclipse one, but it read with netCDF4 default masking, which hides values outside valid_min/valid_max; tiling reads raw (only _FillValue removed). Check rewritten to read like tiling. Non-SFREFL tiling is confirmed: purge Florida non-SFREFL raw, start Bio-GO-SHIP stream without SFREFL and BGC |
| 2026-11-26 | login | K2 du of tiles/v3: MODIS 65G, OLCI-A 320G, OLCI-B 312G, PACE AOP 397G, SFREFL 292G, VIIRS-J1 107G, J2 56G, N 102G, index 2.3G; total ~1.65 TB (K1e predicted ~1.68 TB). SFREFL clipped per granule: 487 of 1,776 granules 0; percentiles 10/25/50/75/90/99/max 0/0/82,094/274,726/455,309/696,223/10,140,481; top PACE_OCI.20240408T181326 (10.1 M; 2024-04-08 18:13 UTC = North American total solar eclipse), next 1.1 M and below. sfrefl_range_check part 2 failed (wavelengths is a property; fixed). test_ddp skipped 2/2 (no torch.distributed in envs/oefm; run in envs/oefm_gpu). flag_fill_check_8 tables cut off by tail; CSV at data/reports/flag_fill_check_8.csv |
| 2026-11-26 | 116523 | K2 tiles3, all Florida ✅ 24,311/24,311 done, 0 failed, 5.7 s per granule wall (28 workers, gpu-a100-mig7; ~38.5 h), ended 07:34 CST Nov 26. Index v3: 36,560,497 tile rows, 100,292,038 overpass rows. Stored tiles / overpasses: MODIS 3,744,545 / 14,510,417; OLCI-A 1,329,994 / 2,664,684; OLCI-B 1,301,128 / 2,552,894; PACE AOP 2,265,295 / 7,769,103; SFREFL 3,301,817 / 7,773,498; VIIRS-J1 9,820,128 / 26,014,454; VIIRS-J2 5,395,184 / 12,861,110; VIIRS-N 9,392,881 / 26,145,878. Granules MODIS 4,166, OLCI-A 2,221, OLCI-B 2,129, PACE 1,776 each, J1 4,930, J2 2,451, N 4,886. SFREFL clipped 291,515,357 cell-band values (~164,000 per granule; K1 had 1,142 in 3 granules with clouds emptied); values below -0.1106 become FILL, so SFREFL raw is not purged until K1c.4 explains them. processing.sqlite is 38 GB. du of tiles/v3 not yet pasted |
| 2026-11-26 | 116469 | train stage1_D3 (ν 0.3 by its total loss: ~0.11 + 0.3 × recon ~0.45) ✅ 30,000 steps in 28.3 h, ended 06:49 CST Nov 26; follow-on 116558 cancelled itself. 37.7 seq/s, 34.5 GB peak, loader wait 0.08%. Last steps: pred 0.004-0.008 (per sensor 0.003-0.017), SIGReg 2.08-2.20 per group, PACE residual 0.015-0.057, recon 0.37-0.59 (OLCI 0.59-0.91, PACE 0.06-0.75, MODIS 0.19-0.37, VIIRS 0.25-0.68; about the same as D at ν 0.1), amp 0.003-0.004, total 0.23-0.30; effective rank of E1 269 (D 295, C 212; no collapse). H done; next I |
| 2026-11-25 | 116468 | train arm D (ν 0.1 by its total loss: C's ~0.11 + 0.1 × recon ~0.45) ✅ 30,000 steps, ended 02:28 CST Nov 25 after 16.1 h in this job (second job of the run; resumed from checkpoint); follow-on 116470 cancelled itself. 38.1 seq/s, 34.7 GB peak, loader wait 0.1%. Last steps: pred 0.004-0.011 (per sensor 0.001-0.026), SIGReg 2.0-2.2 per group (same as C), PACE residual 0.013-0.028, recon 0.37-0.55 (OLCI highest 0.72-1.04, PACE 0.07-0.54, MODIS 0.16-0.43, VIIRS 0.21-0.57), amp 0.002-0.0035, total 0.15-0.18; effective rank of E1 295 (C 212; no collapse). stderr: only the DDP find_unused_parameters notice and harmless 'Mean of empty slice' from cells with no valid pixels. Jobs for D and D3 run one after the other (QOSMaxGRESPerUser = per-user GPU cap); the last D-family job is now running. Next: check weights_final.pt for stage1_D, then I after D3 |
| 2026-11-18 | 116167 | targets rerun after the xarray pin: 109/109 PISCES files; 3,295 of 3,301 days (3,218 reanalysis, 77 forecast), median tile coverage 1.00; evaluation sets re-matched (same counts as 116161). Stage 1 training A, B, C submitted (user) |
| 2026-11-22 | 116376 | evaluate (all three arms, final weights) ✅ 1 h 30 min: embeddings 4 × ~815 s, probes, PACE retention. A leads (decision log, Stage 1 results). Bugs: SFER 0 targets (missing Chl dropped every target), family means dominated by 3 near-constant test targets; fixed, rerun probes (F2) |
| 2026-11-21 | 116240 | train arm C ✅ 30,000 steps in 25.6 h (41.7 seq/s, 27.1 GB peak, loader wait 0.1%); follow-on 116366 cancelled itself. Last steps: prediction loss 0.003-0.007 per sensor, SIGReg ~2.0 per group (from 1,456 at the start), PACE residual 0.02-0.17, total loss ~0.11; effective rank of E1 212 (no collapse). Next: confirm weights_final.pt for A, B, C, then step F |
| 2026-11-20 | 116353 | targets `STEPS=evalsets` with the refreshed eDNA files (sequencing covariates): all sets matched in 4 s; counts identical to 116161/116167 (eDNA test 183, 100/92 with PACE; SFER test 465, 459/457; CRCP 1,057, 1,027/995; MaxN 616, all). PISCES 109/109 verified |
| 2026-11-18 | 116200, 116201 | benchmark B/C (fix works) and A at batch 16/32. L16 b32: A 42.2 seq/s 26.0 GB 25.3 h; B 40.1, 26.0 GB, 26.6 h; C 39.9, 26.7 GB, 26.7 h (30k steps × 128). L8 b32 ~74 seq/s (~14.5 h); L24 b32 ~27 seq/s (~39 h), 38-39 GB. Loader wait ≤ 0.14. Over 200 steps SIGReg fell 1,456 → ~34, effective rank of E1 ~150-170 (no collapse), per-sensor losses all falling. Chosen: L16, b32, 30k steps for all arms; train.sbatch cancels its follow-on when an arm finishes |
| 2026-11-18 | 116191 | benchmark: arm A ✅ all 9 (seq/s, peak GB, projected h for 30k steps × 128: L8 b2/4/8 42.4/60.1/83.6, 1.8/2.6/4.4 GB, 25.1/17.7/12.8 h; L16 33.8/45.5/53.6, 2.5/4.2/7.4 GB, 31.6/23.5/19.9 h; L24 29.0/34.5/38.3, 3.3/5.7/10.5 GB, 36.8/30.9/27.9 h; loader wait ≤ 1%). Arms B and C: all 18 died at ~10.5 min each = NCCL 10-min timeout. Cause: GroupSIGReg's autograd all_reduce ran inside backward and interleaved with DDP's gradient all-reduces in a different order per rank (ranks hold different view groups). Reproduced with 2-process gloo DDP; fixed (all-reduce detached sums in forward, gradient through local tokens × world size: identical loss and gradient to 1e-9); new tests/test_ddp.py |
| 2026-11-17 | 116190 | benchmark: 932,992 training anchors (date fix works; normstats rebuilt in 116188), but the first configuration failed under bf16 autocast: `Index put requires the source and destination dtypes match` (predictor input grid float32, projection output bf16). Fixed in `oefm/model/net.py`; new test runs all arms under bf16 autocast. Rerun benchmark |
| 2026-11-17 | 116176 | benchmark: all 27 configurations failed with `anchors 0` (reported as "probably out of memory"). Cause: pandas 3 in the GPU env parses times at µs resolution; `astype(int64)/1e9` in the loader gave 1970 dates. Fixed (resolution-independent epoch seconds); empty training set now errors; benchmark stops if the first configuration fails |
| 2026-11-16 | 116161 | targets: evalsets ✅ (eDNA test 183, 100 with ≥1 PACE / 92 with ≥2; SFER test 465, 459/457; CRCP test 1,057, 1,027/995; MaxN test 616, all with PACE). PISCES download: 0 of 109 (xarray 2026.4+ passes `zarr_format`, unsupported by zarr 2). Fixed: `xarray<2026.4`; rebuild env, rerun download build evalsets |
| 2026-11-16 | 116124 | prep v2 finished successfully (user report): tiles, index, coverage, physics, sequences, normstats. Next: targets + GPU env |
| 2026-11-14 | 116124 | prep v2 resubmitted after cleanup: tiles/v1 and data_smoke deleted (~233 GB); `processed --prune-version v1` removed 1,986,998 tile records and 24,335 outputs (database 964 MB → 40 MB). `mmlsquota` is not available to users, so the quota cause stays unconfirmed. All 3,290 MUR days are cropped (so the 8 md5 failures of step 1.7 are resolved) |
| 2026-11-14 | 116106 | prep v2 re-tile stopped after ~800 of 24,335 granules: `sqlite3.OperationalError: database or disk is full` when writing processing.sqlite (0.3 s per granule before that). Filesystem 21% full, database intact, `quota`/`mmlsquota` printed nothing (errors hidden): a user/group quota (EDQUOT) is the likely cause; usage ~6.15 TB. Also found: index rows of v1 could leak into the v2 index (fixed, export filtered by version) and v1 records made the database 964 MB (new `processed --prune-version v1`). Cleanup + resubmit |
| 2026-11-12 | 116101 | prep trial again after the fix: 36 granules tiled, 4 empty (no valid cell in any tile), 0.6 s per granule on 12 workers; 6 example figures; 2.4b ran (all zero: only Feb 2018 tiled) |
| 2026-11-12 | 116100 | prep trial (`LIMIT=40`): layout, grid (272 tiles), 40 CCMP crops OK; all 40 tile jobs failed on 2018 files without `scan_line_attributes/time`. Fixed: fall back to year/day/msec, then to the file's start/end time. Failed granules are retried automatically on the next run |
| 2026-11-12 | qc.sbatch | QC run on all data, reviewed (1.6). 34,000+ files verified across 15 products, 6.44 TB; 8 MUR files failed md5 (step 1.7). 21 eDNA windows loaded. HISATZEN settled per sensor (MODIS keeps the hard mask). 7,245 region-days with 2+ instrument families, 2,610 with PACE |
| 2026-11-12 | download (1.4, 1.4b) | PACE, physical products and the eDNA-window days downloaded; ~220–270 MB/s aggregate |
| 2026-11-11 | 116027–116029 | Three download jobs ran at once and found nothing to do; the six satellite products are fully verified (1.79 TB) |
| 2026-11-11 | 116018 | Satellite download crashed at 9103/9129 (thread-unsafe manifest writes; fixed in `01d3ed4`); follow-on 116019 finished the rest |
| 2026-11-11 | 116016 | Smoke test, 23/23 verified; ~25 MB/s per NASA connection |
| 2026-11-11 | (inventory) | First inventory stopped before PACE; re-run by the user |
