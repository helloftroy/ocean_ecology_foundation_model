# Results: Ocean Ecology Foundation Model (Florida / Gulf pilot)

Model training and evaluation results, with exact values. Cluster steps, commands and the decisions
that are not results live in `cluster_instructions.md` (its job history has one row per job).
Every new result goes here in the same commit as the code or job it comes from.

## How to read the numbers

- **Arms (stage 1, optics only, 30,000 steps each, same data and capacity).** A: masked reconstruction
  of the band values. B: JEPA latent prediction + SIGReg. C: B + PACE residual decoder. D (stage 1.5):
  C + A's band decoder at weight nu (D nu 0.1, D3 0.3, D5 0.5, D7 0.7) + an amplitude term (kappa 0.1).
- **Embeddings.** E1: per cell, the temporal-stage tokens averaged over observations (weighted by valid
  share), averaged over the 3 x 3 cells around the sample. E2: the predictor queried at dt = 0 with
  MODIS-Aqua's bands (B, C, D only). E3: E1 + its spread over the window.
- **Probes.** Ridge, penalty by grouped cross-validation on training labels; eDNA with sequencing
  platform and depth as unpenalised covariates. A cell = dataset x target family x window x test year;
  its value is the family median test R^2 (mean AUC for presence targets).
- **Windows.** causal: 30 days up to the sample; retro: +/- 15 days; retro1 / retro3: +/- 1 / 3 days.
- **Splits.** official: train before 2024, test 2024 (eDNA, fish) or 2025 (SFER). rotation: every label
  year held out in turn. Held-out sites (eDNA, SFER): randfold (control, sites shared), siteout (0.05
  degree stations held out), blockout (0.5 degree blocks held out).
- **Intervals.** 95 %, resampling whole test years (cells of one year move together) unless stated.
- **Baselines.** meta (lat, lon, season), meta_rff (smooth where x when), site_season (one-hot station +
  month + station seasonal cycle: pure memorisation of repeated stations), raw (Rrs on MODIS bands).

## Headline conclusions (2026-12-04)

1. Arm A (masked reconstruction) led stage 1 on every measure (job 116376).
2. The JEPA arms B and C lost amplitude information (job 116439); arm D added reconstruction and an
   amplitude term.
3. Under the year rotation D3 / D5 tie A on eDNA, but the rotation largely measures station recognition:
   site_season (0.336) matches A (0.325) there (eval_pressure6).
4. On held-out stations A wins clearly: A - D5 +0.100 [+0.093, +0.109] (siteout, causal), A leads every
   eDNA family. Transfer to new stations rises with the reconstruction weight (16S siteout: B -0.078,
   D 0.156, D3 0.161, D5 0.198, D7 0.202, A 0.311). B and C score below zero on new stations.
5. D7 = D5 (siteout D5 - D7 +0.001 [-0.004, +0.006]). Decision: stage 2 on A.
6. Granite (metagenome-trained) is below A everywhere: rotation A - Granite +0.144 (tile set); held-out
   stations +0.123 [+0.088, +0.163] (Granite >= A in 1.8 % of cells).
7. Every arm's E1 identifies the sensor of an observation (cross-family paired 2AFC: group medians
   0.968-1.000; lowest pair 0.897, D5 MODIS vs OLCI-A); the sensor shift is largest for A (about half the
   scene-to-scene change).
8. That shift is mostly harmless: an all-sensor probe on MODIS-only embeddings loses 0.016-0.030 on eDNA
   (raw input: 0.141-0.194), and A's eDNA lead survives MODIS-only input. Exception: SFER on new stations
   (A shift cost +0.091); refitting on MODIS-only embeddings removes it.
9. A + D5 concatenated is not worth offering: it costs eDNA skill on new stations (A - (A+D5) +0.021
   [+0.017, +0.024]) and its SFER gain is mostly in phosphate, which no model predicts (R^2 < 0).
10. (Provisional, one A seed, 2026-12-08) The PISCES nutrient head (N1) barely changes E1's skill:
   eDNA on held-out stations +0.007 [+0.003, +0.012], blocks +0.004; measured SFER PO4 / NO3 stay
   unpredictable (R^2 < 0) with or without it. Physics added downstream to A gives eDNA +0.020 to +0.032 on
   every split, the bar P has to clear. A and N1 beat the location-and-season baseline by ~0.29-0.30 on
   new stations and blocks (eval stage2_n1). Residual-phosphate test (2026-12-09): PISCES phosphate adds
   <= 0.006 on top of A's or N1's E1 and the gain is not smaller for N1, so no sign the head put nutrient
   information into E1 (and little was missing).
   N3 (larger nutrient weight, eval 2026-12-10) is no better: eDNA N3 - A -0.006 to +0.007 (causal), below
   N1 on held-out blocks (-0.013 [-0.021, -0.005]), and clearly worse at the 3-year window (eDNA -0.037 to
   -0.056 on every split). N is closed (decision 2026-12-09).
11. (2026-12-08) PISCES does not track measured SFER PO4 / NO3 anywhere on the shelf (Spearman 0.03 / -0.16;
   measured values mostly at detection), which explains why N cannot help them. On Bio-GO-SHIP (R71 bundle,
   2026-12-09) the Florida-trained E1 is far below Granite (all KOs A 5.13 vs Granite 13.99 on the same tiles;
   C 11.63 vs 44.16) and at the level of raw reflectance (5.19; C 15.26): out of domain and without
   temperature. N1 leaves all KOs unchanged (5.19) but raises C to 24.50 and lowers the prokaryote targets;
   the new depth covariate halved A's C (23.27 pre-R71), so N1's C advantage grew (+12.9).
12. (2026-12-12, one seed each) P (physics as encoder input) fails the fixed rule: eDNA P - A causal siteout
   +0.000, blockout +0.006 [-0.000, +0.012]; it never beats A + physics added downstream (causal -0.022 to
   -0.032; tie only at retro3), and it costs SFER (held-out stations / blocks -0.087 / -0.099, from the physics
   input itself). P's eDNA gain over A grows with the window (+0.024 to +0.029 at retro3), matching the
   downstream control there. Physics (incl. temperature) is better added at the probe (eval stage2_p).
13. (2026-12-14, one seed each) J5 (Florida + Bio-GO-SHIP corridors, share 0.5) raises Bio-GO-SHIP skill:
   all KOs 5.13 -> 7.82, C 11.63 -> 27.15 (causal), and the gain holds on held-out blocks (geo_test 9.55 vs
   5.47). It stays below Granite (13.99 / 44.16) and below temperature alone on C (39.07); with temperature
   at the probe j5 (11.66) is below raw + T (12.34). Florida cost: eDNA causal -0.003 to -0.013, all in 18S
   (-0.013 to -0.021); -0.021 to -0.025 at retro3; SFER ties (eval stage2_j5, biogoship_j5).
   Open (2026-12-14): our Florida Granite R^2 (0.25 family mean) is lower than the Granite project's (~0.40);
   different targets, split and metric, see the Granite benchmark section; a like-for-like rerun is planned.

## Stage 1 results (job 116376, 2026-11-22): arm A (masked reconstruction) leads on every measure
Frozen final weights (step 30,000) of all three arms. CSVs on the laptop in
`multimodal_seusmbol/eval_results/stage1/` (outside the repo). The SFER probes are missing (bug,
rerun F2), so the main PACE on/off test is still to come.

**Embeddings.** 10,725 unique evaluation places/times. 10,021 (causal window) and 9,996 (retro)
have a valid observation in the 3 × 3 cells; 2,006 and 2,098 of those include PACE. Effective
rank at the evaluation samples (causal, PACE visible; other settings within ±3):

| Arm | E1 (512) | E2 (512) | E3 (1024) |
|---|---|---|---|
| A | 115.9 | – | 280.0 |
| B | 103.2 | 243.1 | 119.4 |
| C | 127.1 | 244.2 | 151.4 |

No collapse in any arm. In training, arm C's E1 rank was 212 on training batches.

**Probes, median test R² per target family.** Settings:
- causal window, PACE visible;
- eDNA with the sequencing covariates;
- targets with test spread < 0.25 × training spread left out (three of them).

Test sets: eDNA 183 samples (2024), CRCP 1,057, MaxN 616.

| Dataset | Family | meta | raw | A/e1 | A/e3 | B/e1 | B/e2 | C/e1 | C/e2 |
|---|---|---|---|---|---|---|---|---|---|
| 16S | NMF k5 | 0.269 | 0.376 | 0.711 | 0.679 | 0.645 | 0.680 | **0.745** | 0.678 |
| 16S | NMF k10 | 0.188 | 0.171 | **0.423** | 0.411 | 0.186 | 0.176 | 0.196 | 0.171 |
| 16S | NMF k15 | 0.151 | 0.125 | **0.389** | 0.354 | 0.137 | 0.144 | 0.056 | 0.141 |
| 16S | NMF k20 | 0.073 | 0.075 | **0.297** | 0.288 | 0.062 | 0.070 | 0.094 | 0.066 |
| 16S | PCs | 0.104 | 0.141 | **0.377** | 0.305 | 0.076 | 0.074 | 0.053 | 0.070 |
| 16S | genera | 0.084 | 0.141 | **0.304** | 0.274 | 0.167 | 0.147 | 0.144 | 0.141 |
| 18S | NMF k5 | 0.181 | 0.181 | 0.489 | 0.419 | 0.400 | 0.573 | 0.460 | **0.578** |
| 18S | NMF k10 | 0.151 | 0.071 | 0.417 | **0.418** | 0.165 | 0.203 | 0.183 | 0.203 |
| 18S | NMF k15 | 0.132 | 0.176 | 0.345 | **0.359** | 0.121 | 0.124 | 0.110 | 0.126 |
| 18S | NMF k20 | 0.093 | 0.140 | 0.284 | **0.285** | 0.069 | 0.106 | 0.107 | 0.109 |
| 18S | PCs | 0.057 | 0.070 | **0.220** | 0.215 | 0.103 | 0.123 | 0.115 | 0.122 |
| 18S | genera | −0.030 | 0.020 | **0.096** | 0.062 | 0.007 | 0.023 | 0.027 | 0.034 |
| CRCP | log1p count | 0.016 | 0.040 | −0.568 | −0.067 | 0.040 | 0.060 | 0.041 | **0.067** |
| MaxN | log1p MaxN | 0.050 | 0.009 | 0.069 | **0.076** | 0.068 | 0.027 | 0.055 | 0.034 |

The same comparison as mean Spearman: A/e1 is highest for every eDNA family.

| Dataset | Family | meta | raw | A/e1 | best of B or C |
|---|---|---|---|---|---|
| 16S | NMF k5 | 0.597 | 0.726 | 0.775 | 0.709 |
| 16S | NMF k20 | 0.383 | 0.396 | 0.543 | 0.450 |
| 16S | PCs | 0.483 | 0.465 | 0.626 | 0.476 |
| 18S | NMF k5 | 0.572 | 0.593 | 0.717 | 0.683 |
| 18S | NMF k20 | 0.446 | 0.501 | 0.574 | 0.476 |
| 18S | PCs | 0.352 | 0.393 | 0.588 | 0.443 |
| CRCP | log1p count | 0.254 | 0.281 | 0.290 | 0.318 |
| MaxN | log1p MaxN | 0.270 | 0.221 | 0.329 | 0.298 |

CRCP presence, mean AUC (causal):

| meta | raw | A/e1 | A/e3 | B/e1 | B/e2 | C/e1 | C/e2 |
|---|---|---|---|---|---|---|---|
| 0.542 | 0.612 | 0.642 | 0.628 | 0.626 | 0.624 | 0.631 | 0.624 |

Retro vs causal windows: within a few hundredths for A. B and C are lower in the retro window for
NMF k5.

**PACE in the probes (visible − dropped).** Mean change in R² on the test samples with usable PACE:

| Dataset | raw | A/e1 | A/e3 | B/e1 | B/e2 | C/e1 | C/e2 |
|---|---|---|---|---|---|---|---|
| 16S | −0.049 | −0.003 | +0.005 | −0.001 | 0.000 | −0.002 | 0.000 |
| 18S | −0.056 | +0.025 | +0.042 | −0.001 | 0.000 | −0.003 | 0.000 |
| CRCP | +0.004 | −0.235 | −0.038 | −0.003 | 0.000 | −0.005 | 0.000 |
| MaxN | +0.002 | −0.005 | −0.006 | −0.001 | −0.002 | −0.001 | −0.005 |

Why the eDNA and fish probes can't show a PACE benefit:
- Their training labels have no PACE (all pre-2024), so a probe never sees PACE-influenced
  embeddings until the test.
- A's embeddings move when PACE is present: E1 R² differs by up to 0.72 between settings. For A,
  PACE-visible is therefore partly a distribution shift (CRCP −0.235).
- B's and C's E2 barely change: mean |ΔR²| is 0.0001–0.0002.

SFER (346 training samples with PACE) is the fair test of PACE: rerun F2.

**PACE spectral retention.** Ridge decoder from E1 to the normalised PACE spectrum (172 bands,
346–719 nm). Trained on 1,959 anchors (61,845 cells); tested on 777 anchors each:
- test_temporal: Apr–Oct 2026, 24,354 cells;
- test_geo: geographic blocks, 24,512 cells.

R² by band group:

| Model | Setting | geo all | geo UV | geo blue | geo green | geo red | temp all | temp UV | temp blue | temp green | temp red |
|---|---|---|---|---|---|---|---|---|---|---|---|
| heritage ridge* | – | 0.967 | 0.940 | 1.000 | 0.999 | 0.942 | 0.968 | 0.946 | 1.000 | 0.998 | 0.943 |
| A | visible | **0.738** | 0.673 | 0.889 | 0.939 | 0.578 | **0.637** | 0.535 | 0.579 | 0.855 | 0.592 |
| A | hidden | 0.687 | 0.626 | 0.873 | 0.929 | 0.487 | 0.572 | 0.451 | 0.538 | 0.836 | 0.497 |
| B | visible | −0.126 | −0.449 | −0.287 | 0.500 | −0.248 | 0.188 | 0.077 | 0.003 | 0.565 | 0.139 |
| B | hidden | −0.119 | −0.437 | −0.282 | 0.507 | −0.240 | 0.190 | 0.076 | 0.005 | 0.570 | 0.138 |
| C | visible | −0.033 | −0.335 | −0.208 | 0.579 | −0.147 | 0.204 | 0.060 | −0.011 | 0.598 | 0.171 |
| C | hidden | −0.030 | −0.334 | −0.212 | 0.580 | −0.137 | 0.204 | 0.056 | −0.010 | 0.602 | 0.170 |
| train mean | – | −0.074 | −0.083 | −0.131 | −0.015 | −0.069 | −0.092 | −0.144 | −0.110 | −0.013 | −0.104 |

RMSE (all bands, normalised units), test_geo / test_temporal: heritage 0.101 / 0.126; A visible
0.393 / 0.598; A hidden 0.428 / 0.650; B 0.859 / 0.895; C 0.822 / 0.885; train mean
0.862 / 1.046.

\* The heritage ridge maps the same observation's own heritage bands to its PACE spectrum. It is a
ceiling for "spectrum given the heritage bands", not a competitor for an embedding.

Reading:
- A's E1 keeps most of the spectrum.
- B's and C's E1 keep almost none outside the green, and hiding PACE changes nothing. Their
  embeddings ignore the PACE observation.
- C's PACE-residual term did not create retention (C − B: +0.09 geo, +0.02 temporal).
- A is worse in Apr–Oct 2026 than on the geographic blocks (blue 0.58 vs 0.89). That period has
  no OLCI (OB.DAAC ends April 2026), and it is outside the training years.

**Sequencing covariates (eDNA).** They raise every feature set. The mean R² of 16S NMF k10 (causal,
PACE dropped) goes:
- meta 0.023 → 0.187;
- A/e1 0.204 → 0.442;
- B/e2 0.126 → 0.273.

For the strongest target the gain is small (16S NMF k5 A/e1: 0.738 → 0.744).

**Fish.** Weak for all arms. MaxN R² ≤ 0.08, CRCP presence AUC ≤ 0.64.

CRCP counts with A/e1 have a strongly negative R² (−0.57) but the best Spearman and AUC. So the
ranking carries over but the level does not: the training years are 2018/2021/2022 and the test
year is 2024. A/e3 (−0.07) is far less affected.

**SFER (F2, 2026-11-23).** Surface samples, test 2025 (464 samples, 459 with PACE). Training
2018–2024: 2,433 samples (causal) / 2,358 (retro), 346 of them with PACE. Chl has 2,301 training
labels. Test R² with PACE visible (one target per family, so median = value):

| Target | Window | meta | raw | A/e1 | A/e3 | B/e1 | B/e2 | C/e1 | C/e2 |
|---|---|---|---|---|---|---|---|---|---|
| Chl | causal | −0.080 | 0.740 | **0.800** | 0.787 | 0.573 | 0.556 | 0.601 | 0.543 |
| Chl | retro | −0.080 | 0.771 | **0.838** | 0.808 | 0.610 | 0.555 | 0.647 | 0.539 |
| Si | causal | −0.012 | 0.338 | 0.378 | 0.404 | 0.406 | **0.411** | 0.404 | 0.400 |
| Si | retro | −0.011 | 0.360 | 0.387 | 0.387 | **0.408** | 0.405 | 0.407 | 0.395 |
| NO₃ | causal | −0.016 | −0.079 | 0.013 | 0.016 | −0.044 | 0.022 | −0.044 | **0.026** |
| NO₃ | retro | 0.003 | −0.049 | 0.022 | 0.022 | 0.023 | 0.040 | 0.039 | **0.044** |
| PO₄ | causal | −0.178 | −0.049 | 0.012 | −0.029 | 0.008 | **0.073** | 0.029 | 0.066 |
| PO₄ | retro | −0.176 | −0.064 | 0.026 | −0.042 | **0.107** | 0.082 | 0.083 | 0.076 |

E3: B 0.425 / 0.426 and C 0.516 / 0.530 for Chl; B 0.231 / 0.248 and C 0.319 / 0.334 for Si.

Reading:
- Chl: A is best. It beats the raw reflectance baseline by +0.06 / +0.07, while B and C fall
  0.14–0.20 below raw.
- Si: all arms ≈ 0.38–0.41, raw 0.34–0.36.
- NO₃ and PO₄: no skill from any feature set (≤ 0.11). Surface nutrients at these stations are
  mostly not optically expressed. They are the targets Stage 2 (PISCES supervision) is meant to
  help.
- PACE on/off for SFER, the fair test (346 training samples with PACE): **no benefit for any arm**.
  The table shows test R² on the 459 test samples with usable PACE, as dropped → visible (Δ).
  Training labels: 2,431 (causal) / 2,357 (retro); Chl 2,028 / 1,956.

| Target | Window | raw | A/e1 | A/e3 | B/e1 | B/e2 | C/e1 | C/e2 |
|---|---|---|---|---|---|---|---|---|
| Chl | causal | 0.728 → 0.735 (+0.007) | 0.787 → 0.796 (+0.009) | 0.780 → 0.783 (+0.003) | 0.561 → 0.564 (+0.003) | 0.546 → 0.545 (0.000) | 0.589 → 0.591 (+0.002) | 0.531 → 0.531 (0.000) |
| Chl | retro | 0.769 → 0.766 (−0.003) | 0.839 → 0.833 (−0.005) | 0.811 → 0.804 (−0.007) | 0.602 → 0.600 (−0.002) | 0.544 → 0.544 (0.000) | 0.639 → 0.639 (0.000) | 0.526 → 0.527 (0.000) |
| Si | causal | 0.315 → 0.326 (+0.011) | 0.382 → 0.365 (−0.017) | 0.393 → 0.392 (−0.001) | 0.398 → 0.394 (−0.004) | 0.399 → 0.399 (0.000) | 0.396 → 0.392 (−0.003) | 0.388 → 0.388 (0.000) |
| Si | retro | 0.322 → 0.348 (+0.027) | 0.357 → 0.374 (+0.017) | 0.396 → 0.375 (−0.021) | 0.406 → 0.396 (−0.010) | 0.393 → 0.393 (0.000) | 0.414 → 0.395 (−0.019) | 0.383 → 0.383 (0.000) |
| PO₄ | causal | −0.098 → −0.094 | −0.017 → −0.051 (−0.034) | −0.027 → −0.096 (−0.069) | −0.076 → −0.074 | −0.011 → −0.011 | −0.049 → −0.047 | −0.019 → −0.019 |
| NO₃ | causal | −0.088 → −0.088 | 0.009 → 0.004 | 0.013 → 0.006 | −0.054 → −0.054 | 0.009 → 0.009 | −0.055 → −0.055 | 0.015 → 0.015 |

  The changes are within ±0.03 everywhere (PO₄ A/e3 −0.07, on a target with no skill).

  Why PACE adds nothing here:
  - PACE presence is not where the information gain is: the embeddings already reach R² 0.80–0.84
    on Chl from the heritage sensors.
  - Only 14% of the probe's training samples carry PACE.
  - B/E2 and C/E2 do not respond to PACE at all (Δ 0.000), consistent with the retention result.

  The PACE question for this phase: hyperspectral PACE does not improve these frozen-embedding
  probes in Stage 1.

**Summary for 2.11:**
- A wins the eDNA probes in 10 of 12 families (median R²).
- B or C wins 16S NMF k5 (C/e1 0.745 vs A 0.711) and 18S NMF k5 (C/e2 0.578 vs A 0.489), by small
  margins.
- A is the only arm that retains PACE spectra (0.74 / 0.64 vs ≤ 0.20).
- SFER Chl: A 0.80 / 0.84 vs B/C ≤ 0.65 (raw 0.74 / 0.77). Si: tie. NO₃/PO₄: no skill.
- PACE visible vs dropped: no gain on SFER (|Δ| ≤ 0.03 for Chl and Si, every arm), eDNA or fish.
- Recommendation: A. It is best or tied on every probe family except 16S/18S NMF k5, and it is the
  only arm that retains PACE spectra.

Each entry gives the decision, the evidence, the reasoning, and what would reopen it. Newest first.


## G results (job 116439, 2026-11-23): B/C lose amplitude; arm D gets an amplitude term
**Amplitude test on trained weights** (design document: log-amplitude R² ≥ 0.95, relative distance > 0.05):

| Level | Metric | A | B | C |
|---|---|---|---|---|
| E1 | log-amplitude R² | 0.926 FAIL | 0.985 | 0.984 |
| E1 | log blue/green R² | −1.549 | 0.916 | 0.921 |
| E1 | rel. distance ×0.5 | 0.388 | 0.002 FAIL | 0.001 FAIL |
| E1 | rel. distance ×2 | 0.278 | 0.003 FAIL | 0.001 FAIL |
| token | log-amplitude R² | 0.988 | 0.987 | 0.987 |
| token | log blue/green R² | 0.909 | 0.908 | 0.909 |
| token | rel. distance ×0.5 | 0.865 | 0.034 FAIL | 0.034 FAIL |
| token | rel. distance ×2 | 0.860 | 0.052 | 0.052 |

- B/C keep amplitude only in a direction of ~0.1–0.3 % of the E1 norm; already the tokenizer
  output moves only 3–5 % (A 86 %). The JEPA target is encoded by the same tokenizer, so dropping
  brightness makes targets easier to predict.
- On real samples it is an information loss, not only a scale: retention (CV R², causal) of log
  brightness A 0.981, B 0.296, C 0.316 (meta 0.379); band 443 A 0.971, B 0.124, C 0.178; log
  blue/green A 0.990, B 0.700, C 0.716. A's synthetic E1 failures (0.926; blue/green −1.55) are
  on uniform synthetic scenes; on real samples A retains both at ≥ 0.98.
- **Fix in the hybrid (review: "if either failed, fix it in the hybrid too"):** arm D's
  reconstruction term already needs amplitude; in addition D gets `amp_loss` at κ = 0.1 (linear
  head D → 2 on the context tokens, target the tokenizer's own two amplitude features per cell).
  `loss.kappa=0` turns it off. Caveat: D's brightness retention is then partly by construction;
  the downstream probes and the distance part of the amplitude test are the independent checks.

**Test-year rotation** (mean over test years of the family median R²; [years better than A/e1]):

| Target | A/e1 | B/e1 | C/e1 | best other |
|---|---|---|---|---|
| 16S NMF k5 causal | 0.705 | 0.575 | 0.608 [1/5] | – |
| 16S phyto CLR causal | 0.584 | 0.421 | 0.424 | seq 0.463 |
| 18S NMF k5 causal | 0.553 | 0.491 [1/5] | 0.513 [2/5] | B/e2 0.531 [3/5], C/e2 0.539 [3/5] |
| 18S phyto CLR causal | 0.365 | 0.241 | 0.249 | seq 0.245 |
| SFER Chl causal | 0.702 | 0.458 | 0.462 | raw 0.661 |
| SFER Si causal | 0.340 | 0.337 [4/8] | 0.339 [4/8] | C/e2 0.344 [4/8] |
| SFER PO4 causal | −0.025 | −0.074 | −0.073 | B/e2 0.057, C/e2 0.055 [8/8] |
| CRCP log1p causal | −0.287 | −0.067 | −0.088 | C/e2 −0.034 |
| MaxN causal | 0.083 | 0.018 | 0.038 | A/e3 0.084 |

- Sequencing covariates alone (`seq`) explain the phytoplankton CLR about as well as B/C
  (16S 0.463, 18S 0.245): platform and depth shift group shares.
- The stage 1 Si advantage of B/C is gone over years (≈ A). PO4 B/C E2 wins 8/8 but at R² ≈ 0.05.
- Official split bootstrap (95 %): SFER Chl A 0.800 (0.77, 0.83), B 0.573 (0.52, 0.63), C 0.601
  (0.54, 0.65), raw 0.740 (0.70, 0.78); 16S NMF k5 A 0.711 (0.64, 0.78), C 0.745 (0.67, 0.79).
- CRCP intervals were degenerate (e.g. 0.016 (0.02, 0.02)): CRCP groups were primary sample units,
  which are random per survey (3,018 samples, 2,406 units), so every group had one sample. Fixed:
  0.1° blocks, 62 groups of median 30 (`group_of`). MaxN PACE-era R² differences (−59 … +9) come
  from near-zero variance in small month groups; uninterpretable, superseded by focused fish.

**PACE-era visible − dropped (probes trained on PACE-era samples):** every E1 interval includes 0
except negative ones (16S phyto causal B/e3 −0.197 (−0.32, −0.06); 18S phyto causal A/e1 −0.179
(−0.34, −0.02)). No arm shows a PACE gain.

**Focused phyto** (PACE-era, leave-one-cruise-out, 3 cruises; MOANA ±3 d for causal, ±1 d for
retro; n = 46 causal, 50 retro after requiring PACE and a MOANA matchup): median R² over groups

| Features | 16S causal | 16S retro | 18S causal | 18S retro |
|---|---|---|---|---|
| MOANA | 0.333 (0.18, 0.46) | 0.562 (0.40, 0.70) | −0.077 | −0.224 |
| raw visible | 0.065 | −0.008 | −0.306 | −0.475 |
| A/e1 visible | 0.154 (−0.14, 0.34) | 0.113 | −0.655 | −0.363 |
| B/e1 visible | 0.078 | 0.005 | −0.706 | −0.291 |
| C/e1 visible | −0.071 | −0.056 | −0.519 | −0.155 |
| meta | −0.471 | −0.324 | −0.068 | −0.079 |

- MOANA (Pro, Syn, picoeukaryote cells) beats every embedding on 16S (E1 − MOANA: A −0.18
  (−0.51, 0.10), B −0.26 (−0.62, −0.10), C −0.40 (−0.62, −0.25) causal; all three below in retro,
  p_better ≤ 0.0005). Nothing predicts 18S groups across cruises (all ≤ 0; C/e1 retro vs MOANA
  +0.069 (−0.04, 0.27)).
- E1 visible − dropped: point values were NaN (ordering bug, fixed); intervals all include 0
  except A/e1 18S retro (−0.54, −0.03).
- ±1/±3 d embedding windows come in I (they need new embeddings).

**Focused fish** (Poisson ridge, habitat covariates in every model; official split): median over species

| Features | CRCP D² | CRCP D² level-free | CRCP Spearman | MaxN D² | MaxN Δ vs habitat (95 %) |
|---|---|---|---|---|---|
| habitat | 0.097 | 0.162 | 0.401 | 0.069 | 0 |
| meta | 0.150 | 0.195 | 0.477 | 0.093 | +0.024 (−0.001, 0.063) |
| raw | 0.121 | 0.154 | 0.428 | 0.069 | −0.000 (−0.03, 0.03) |
| A/e1 | 0.102 | 0.168 | 0.470 | 0.075 | +0.006 (−0.02, 0.05) |
| B/e1 | 0.123 | 0.194 | 0.416 | 0.100 | +0.030 (0.003, 0.054) |
| C/e1 | 0.131 | 0.189 | 0.424 | 0.099 | +0.030 (0.006, 0.059) |

- Year rotation: CRCP D² is negative for every set (habitat −0.024) but level-free 0.11–0.14 and
  Spearman 0.33–0.38: the stage 1 negative R² is a year-level shift, as the review suspected.
  MaxN rotation: meta 0.134, A 0.099, C 0.089, raw 0.085, B 0.071, habitat 0.054.
- Embeddings add a little over habitat (MaxN B/C +0.03, interval above 0) but not more than
  position and season (meta). CRCP intervals were degenerate (group bug above).


## Stage 1.5 results (job 116711, 2026-11-26): D3 meets the 2.11 reopening test; A still leads on eDNA overall
Five runs (A, B, C, D ν 0.1, D3 ν 0.3), final weights, tag `stage1_5`, windows causal, retro, retro1, retro3,
seasonal. Log: `oefm_eval_116711.out` (repo root, 767 lines). Effective rank of E1 at the evaluation
samples (causal/visible): A 115.9, B 103.2, C 127.1, D 196.3, D3 172.1 (E3: A 280.0, D 320.9, D3 289.8).

**Mean of family medians, official test split, E1 (E2 for D/D3 in the last two columns), PACE visible:**

| dataset | window | meta | raw | A | B | C | D | D3 | D/e2 | D3/e2 |
|---|---|---|---|---|---|---|---|---|---|---|
| eDNA 16S | causal | 0.141 | 0.217 | **0.439** | 0.250 | 0.251 | 0.395 | 0.413 | 0.350 | 0.376 |
| eDNA 16S | retro | 0.141 | 0.237 | **0.453** | 0.243 | 0.258 | 0.409 | 0.430 | 0.355 | 0.377 |
| eDNA 18S | causal | 0.110 | 0.131 | **0.328** | 0.179 | 0.195 | 0.283 | 0.298 | 0.257 | 0.281 |
| eDNA 18S | retro | 0.110 | 0.125 | **0.336** | 0.177 | 0.201 | 0.312 | 0.326 | 0.258 | 0.282 |
| SFER | causal | -0.072 | 0.237 | 0.301 | 0.236 | 0.247 | 0.312 | 0.311 | 0.311 | **0.322** |
| SFER | retro | -0.066 | 0.254 | 0.318 | 0.287 | 0.294 | **0.343** | 0.335 | 0.331 | 0.337 |
| CRCP log1p | causal | -0.003 | 0.033 | -0.008 | -0.005 | 0.015 | **0.091** | 0.078 | 0.017 | 0.016 |
| MaxN | causal | 0.050 | 0.009 | **0.069** | 0.068 | 0.055 | 0.063 | 0.064 | 0.036 | 0.042 |

**The 2.11 reopening test** (decision log "Stage 1.5 and robustness checks"): D matches A on Chl and
PACE retention, keeps B/C's NMF k5 and Si, and is not behind A on the focused tests.

| criterion | A | C (best of B/C) | D | D3 | met by |
|---|---|---|---|---|---|
| SFER Chl, causal / retro | 0.800 / 0.838 | 0.601 / 0.647 | 0.792 / 0.824 | 0.800 / 0.829 | D, D3 |
| PACE retention R² visible, test_geo / test_temporal (ridge on raw 0.967 / 0.968) | 0.738 / 0.637 | -0.033 / 0.204 | 0.713 / 0.618 | 0.728 / 0.636 | D3 (D -0.02) |
| 16S NMF k5 causal (C/e1 0.745) | 0.711 | 0.745 | 0.681 e1, 0.798 e2 | 0.750 e1, 0.816 e2 | D, D3 |
| 18S NMF k5 causal (C/e2 0.578) | 0.489 | 0.578 | 0.417 e1, 0.567 e2 | 0.451 e1, 0.615 e2 | D3 |
| SFER Si causal | 0.378 | 0.404 | 0.404 | 0.449 | D, D3 |
| PACE-era phyto, E1 visible, 16S causal / retro (n 46 / 50, 3 cruises) | 0.154 / 0.113 | -0.071 / -0.056 | 0.008 / 0.113 | -0.049 / 0.168 | mixed |
| PACE-era phyto, E1 visible, 18S causal / retro | -0.655 / -0.363 | -0.519 / -0.155 | -0.375 / 0.140 | -0.722 / 0.090 | D, D3 on retro |
| vs MOANA, 18S retro (delta, p better) | -0.139 (0.033) | +0.069 (0.819) | +0.364 (0.958) | +0.314 (0.989) | D, D3 |
| vs MOANA, 16S retro | -0.449 | -0.618 | -0.448 | -0.393 | none (MOANA 0.562) |
| fish CRCP over habitat, rotation, seasonal D² | -0.110 | -0.016 | -0.027 | -0.015 | C, D3 |
| fish MaxN, rotation causal D² (meta 0.134) | 0.099 | 0.089 | 0.086 | 0.091 | A |

Test-year rotation (mean over years of family medians; [years better than A/e1]): A leads most eDNA
families but D/D3 beat it in 1-4 of 5 years, e.g. 16S NMF k5 causal A 0.705, D3 0.718 [3/5], D 0.695
[1/5]; 18S NMF k5 retro1 A 0.495, D3 0.556 [5/5], D 0.546 [4/5]; 16S NMF k10 causal A 0.41, D 0.394
[2/5], D3 0.367 [1/5]. SFER Chl causal A 0.702, D3 0.692 [3/8], D 0.673 [2/8]; Si causal A 0.34,
D 0.371 [6/8], D3 0.351 [4/8].

**Amplitude check on trained weights** (pass: log-amplitude R² >= 0.95 and relative distance > 0.05):

| level | metric | A | B | C | D | D3 |
|---|---|---|---|---|---|---|
| E1 | log-amplitude R² | 0.926 FAIL | 0.985 | 0.984 | 0.897 FAIL | 0.944 FAIL |
| E1 | log blue/green R² | -1.549 | 0.916 | 0.921 | -1.223 | -0.719 |
| E1 | relative distance x0.5 / x2.0 | 0.388 / 0.278 | 0.002 / 0.003 FAIL | 0.001 / 0.001 FAIL | 0.684 / 0.567 | 0.599 / 0.469 |
| token | log-amplitude R² | 0.988 | 0.987 | 0.987 | 0.987 | 0.988 |
| token | relative distance x0.5 / x2.0 | 0.865 / 0.86 | 0.034 FAIL / 0.052 | 0.034 FAIL / 0.052 | 0.128 / 0.136 | 0.179 / 0.176 |

No run passes both at E1: A, D, D3 respond to brightness but do not encode it linearly enough; B/C
encode it but are blind to a 2x brightness change. D3 is closest (0.944).

**PACE visible minus dropped** (PACE-era probes, leave-one-cruise-out, 3 cruises): no run shows a
reliable gain; most intervals include 0. D3 16S causal is worse with PACE (-0.125, interval -0.161..-0.014).

**Fish (focused, rotation):** CRCP D² <= 0 for every feature set (shallow reefs); best D3 seasonal
-0.015 (+0.012 vs habitat). MaxN: metadata alone 0.134 causal beats every embedding (A 0.099, D3 0.091).

**Conclusions:**
1. D3 (ν 0.3) meets the reopening test: it matches A on Chl (0.800 vs 0.800) and PACE retention (0.728
   vs 0.738 test_geo; 0.636 vs 0.637 test_temporal), exceeds B/C on NMF k5 (E2) and Si (0.449), and is
   not behind A on the focused tests (ahead on 18S retro and CRCP; behind on 16S causal and MaxN).
2. A still has the highest eDNA means on the official split (16S 0.439 vs D3 0.413; 18S 0.328 vs 0.298),
   but the margin is within year-to-year variation (D3 beats A in 1-5 of 5 rotated years per family).
3. ν 0.3 is better than ν 0.1 on PACE retention, eDNA means and amplitude; D (ν 0.1) is better on CRCP
   and SFER retro.
4. Neither arm passes the E1 amplitude test; D3 nearly does.
5. PACE adds no measurable skill in any run yet (138 PACE-era eDNA samples, 3 cruises).
6. 2.11 (A vs D3 for stage 2) is your decision.


## A vs D3 on eDNA (scripts/a_vs_d3.py on eval_stage1_5/robust_rotate.csv, 2026-11-28)

Test years 2020-2024; cells = dataset x family x window x test year; median R^2, seq covariates, PACE visible.

| scope | cells | D3 >= A | mean A - D3 | 95 % cells | 95 % years |
|---|---|---|---|---|---|
| all windows, both markers | 280 | 32.9 % | +0.0200 | [+0.0144, +0.0254] | [+0.0138, +0.0262] |
| causal | 70 | 34.3 % | +0.0221 | [+0.0107, +0.0336] | [+0.0082, +0.0389] |
| retro | 70 | 30.0 % | +0.0261 | [+0.0159, +0.0369] | [+0.0182, +0.0358] |
| retro1 | 70 | 32.9 % | +0.0107 | [-0.0013, +0.0228] | [+0.0023, +0.0191] |
| retro3 | 70 | 34.3 % | +0.0210 | [+0.0110, +0.0312] | [+0.0123, +0.0341] |
| 16S causal / retro / retro1 / retro3 | 35 each | 22.9 / 28.6 / 25.7 / 28.6 % | +0.0321 / +0.0366 / +0.0212 / +0.0261 | all exclude 0 | all exclude 0 |
| 18S causal / retro / retro1 / retro3 | 35 each | 45.7 / 31.4 / 40.0 / 40.0 % | +0.0121 / +0.0156 / +0.0003 / +0.0160 | causal, retro1 include 0 | causal [-0.0098, +0.0341], retro1 [-0.0110, +0.0101] include 0 |

Per family (mean A - D3 over 4 windows x 5 years; cells with D3 >= A of 20): 16S nmf_k5 -0.0265 (14),
nmf_k10 +0.0264 (7), nmf_k15 +0.0330 (6), nmf_k20 +0.0506 (0), pc +0.0746 (1), phyto +0.0307 (4),
taxon +0.0139 (5); 18S nmf_k5 -0.0236 (15), nmf_k10 +0.0263 (7), nmf_k15 +0.0184 (8), nmf_k20 +0.0206 (4),
pc +0.0067 (9), phyto +0.0222 (5), taxon +0.0064 (7).

- Neither case of the rule: A wins 66 % (causal) / 67 % (all), below 70 %, but the year interval
  excludes 0 in every pooled scope. A's eDNA lead is real and small (~0.02 R^2 on family medians of
  ~0.2-0.7), carried by 16S; on 18S the two are tied in causal and retro1.
- The split is by resolution: D3 wins the coarsest communities (nmf_k5, both markers, 14-15 of 20
  cells); A wins finer structure (nmf_k20, 16S pc, phyto). D3's other wins (silicate, coarse
  communities, amplitude on real data, stage-2 fit) stand.
- One seed per arm; the D5 (nu 0.5) evaluation reruns this comparison.
- Strict subset check (eval_granite_strict/robust_rotate.csv: the 393 samples within 6.3 km and 3 d of a
  Granite tile, so 311 training samples instead of 730): D3 >= A in 28.6 % of causal cells, mean A - D3
  +0.0374, years 95 % [+0.0251, +0.0472]; all windows 21.4 %, +0.0425 [+0.0339, +0.0511]; 16S causal
  28.6 %, +0.0480 [+0.0313, +0.0647]; 18S causal 28.6 %, +0.0268 [+0.0134, +0.0443]. Per family 18S
  nmf_k5 is the only one where D3 leads (-0.0086, 10 of 20). On tight matchups A's lead roughly doubles
  and meets the rule's "A wins clearly" case; on the full set it does not. Not separable here: close
  matchups favouring A's spectral detail vs the smaller training set favouring A.
- **Separated (I5, 2026-11-30): it is the training-set size, not closeness.** 20 random subsets of the 913
  events with the strict set's per-year counts (393; ~311 train per fold) and no closeness filter.
  The strict re-run reproduced eval_granite_strict exactly (causal mean differs by 2.8e-17).

  | causal (70 cells) | D3 >= A | mean A - D3 | years 95 % |
  |---|---|---|---|
  | full set (913) | 34.3 % | +0.0221 | [+0.0082, +0.0389] |
  | strict subset (393) | 28.6 % | +0.0374 | [+0.0251, +0.0472] |
  | random 393, mean of 20 seeds | 25.5 % | +0.0375 | [+0.0266, +0.0484] |

  Seed-to-seed spread of the mean +0.0267 to +0.0504 (per seed +0.0255 to +0.0504; D3 >= A 18.6-34.3 %).
  Size alone explains 101 % of the strict-vs-full gap; 50 % of random subsets have a lead >= strict.
  All windows (280 cells): full 32.9 % / +0.0200; strict 21.4 % / +0.0425 [+0.0339, +0.0511]; random
  22.8 % / +0.0409 [+0.0336, +0.0509], spread [+0.0331, +0.0524]; 93 % explained by size, 40 % >= strict.
  Reading: close matchups add nothing beyond what any 393 events give. A's embedding is easier for a
  ridge probe with few labels: its lead over D3 grows from ~0.02 (730 training samples) to ~0.04 (311).
  This is a real advantage for downstream users with few labels. At this size A wins >= 70 % of causal
  cells in 15 of 20 seeds (pooled year interval excludes 0), i.e. the rule's "A wins clearly" region.
  The full-set result (between the rule's cases) is unchanged. Same control for D5 after stage1_6:
  `PREFIX=subsample_d5` (I5).
- **D5 (ν 0.5) vs A (2026-11-30; eval_stage1_6 and the subsample_d5 array).** Full set (913):

  | A - D5 | D5 >= A | mean A - D5 | years 95 % | cells 95 % |
  |---|---|---|---|---|
  | causal (70) | 48.6 % | +0.0044 | [-0.0062, +0.0204] | [-0.0056, +0.0147] |
  | all windows (280) | 46.1 % | +0.0042 | [+0.0016, +0.0068] | [-0.0010, +0.0090] |
  | retro / retro1 / retro3 | 42.9 / 48.6 / 44.3 % | +0.0081 / -0.0050 / +0.0092 | | |
  | 16S causal / 18S causal | 37.1 / 60.0 % | +0.0149 / -0.0060 | [-0.0001, +0.0333] / [-0.0195, +0.0079] | |

  By the rule: tied on eDNA (D5 wins ~half the cells) -> D. Against D3 (34.3 %, +0.0221) ν 0.5 closes
  most of A's full-set lead. Per family (mean A - D5 over years x windows; cells D5 >= A of 20): D5 wins
  nmf_k5 (16S -0.0250, 14; 18S -0.0478, 19), 18S nmf_k10 (-0.0192, 16) and 18S pc (-0.0023, 13); A keeps
  16S pc (+0.0375, 2), 16S nmf_k20 (+0.0274, 4), phyto (16S +0.0192, 4; 18S +0.0221, 7), 18S nmf_k20
  (+0.0132, 5); the rest are near even. Few labels (393 events, ~311 training): random subsets A - D5
  causal +0.0198 [+0.0131, +0.0278], D5 >= A 34.6 % (seed spread [+0.0096, +0.0371]; A >= 70 % of cells in
  5 of 20 seeds); all windows +0.0228 [+0.0202, +0.0269], 31.8 %. Strict subset (the subsample_d5_strict
  re-run, = the strict run): causal +0.0310, 28.6 %, years [+0.0206, +0.0402]; all windows +0.0276
  [+0.0140, +0.0422], 28.2 %. Size explains 58 % (causal) / 79 % (all) of the strict-vs-full gap; 10 % / 15 %
  of random subsets reach the strict lead, so closeness may add a little for D5 (not clear at 20 seeds).
  Compared with D3 at the same size (+0.0375, 25.5 %), D5 halves A's few-labels lead but does not remove it.
- **D5 beyond eDNA (eval_stage1_6 probes_summary.csv / robust_bootstrap.csv, official split, PACE
  visible, sequencing covariates on eDNA; laptop copy eval_results/stage1_6/).** e1 cells, D5 >= D3 / D5 >= A
  (mean D5 - D3 / D5 - A): all 81 cells 61 / 44 (+0.0196 / +0.0102); edna_16S 20 of 28 / 9 (+0.0224 /
  -0.0169); edna_18S 21 of 28 / 17 (+0.0245 / +0.0110); fish_crcp 6 of 6 / 5 (+0.0156 / +0.0757);
  fish_maxn 1 of 3 / 1 (-0.0005 / -0.0057); sfer 13 of 16 / 12 (+0.0111 / +0.0347).
  Bootstrap vs A (1,000 within-cruise resamples, 95 % excluding 0): D5 13 cells above A, 5 below (D3: 8
  above, 13 below). D5 keeps D3's gains: silicate above A in all four windows (causal +0.056, retro +0.053,
  retro1 +0.074, retro3 +0.079; D3 3 of 4), CRCP fish abundance (log1p) +0.10 / +0.11 / +0.24 (causal / retro
  / seasonal; D3 +0.09 / +0.06 / +0.22), NO3 retro1 +0.093; adds PO4 (causal +0.070, retro +0.041, retro3
  +0.056). Below A: 16S pc retro1 -0.094, 16S nmf_k10 retro1 -0.102, 16S phyto causal -0.067 and retro3
  -0.108, 16S taxon causal -0.053 (D3: 9 eDNA 16S cells below). Above A on eDNA: 16S nmf_k10 causal +0.063,
  18S nmf_k10 retro1 +0.059. Coarse communities (nmf_k5): D5 above D3 in 7 of 8 cells. Chl, fish presence
  and MaxN level across A / D3 / D5.
- **D5 amplitude and PACE-era phytoplankton (job 116818, stage1_6 log).** Amplitude, A / D3 / D5: e1
  log_amplitude_r2_cv 0.987 / 0.986 / 0.987 (all pass >= 0.95; the v1 alpha-1e-2 probe 0.926 / 0.944 / 0.940
  fails all three, as before); rel_distance x0.5 0.388 / 0.599 / 0.592, x2 0.278 / 0.469 / 0.367 (all pass
  > 0.05); log_blue_green_r2_cv 0.659 / 0.681 / 0.778 (D5 best; v1 -1.549 / -0.719 / -3.04). Token level
  log_amplitude 0.988 for all; token rel_distance x0.5 0.865 / 0.179 / 0.199, x2 0.860 / 0.176 / 0.189 (pass).
  D5 passes every amplitude criterion. Focused phytoplankton groups (PACE era, leave-one-cruise-out, n
  46-50, 3 cruises; median R^2 [95 % within-cruise bootstrap], PACE visible): 18S causal A -0.655
  [-0.97, -0.17], D3 -0.722, D5 -0.030 [-0.46, 0.17]; 18S retro A -0.363, D3 0.090, D5 0.145 [-0.15, 0.32];
  18S retro3 A -0.362, D3 0.109, D5 0.153. 16S causal A 0.154 [-0.14, 0.34], D3 -0.049, D5 0.018; 16S retro
  A 0.113, D3 0.168, D5 0.079. MOANA (16S) 0.333 causal / 0.562 retro beats every embedding. D5 is the
  best embedding on 18S groups, but 3 cruises and wide intervals: weak evidence either way.


## Granite benchmark (jobs 116743 tile / 116744 strict, 2026-11-28): Granite does not beat our runs

Same eDNA targets, splits, ridge probe and sequencing covariates; median test R^2 per family, PACE visible.
Granite is one fixed embedding per sample, so its causal and retro values are identical; retro1 / retro3
differ only through the samples common to every feature set.

Mean over the 7 eDNA families (nmf_k5/10/15/20, pc, phyto, taxon), retro3 window:

| set | 16S Granite | 16S raw | 16S A/e1 | 16S D3/e1 | 18S Granite | 18S raw | 18S A/e1 | 18S D3/e1 |
|---|---|---|---|---|---|---|---|---|
| tile (913: train 730, test 183) | 0.249 | 0.210 | 0.456 | 0.399 | 0.124 | 0.086 | 0.351 | 0.317 |
| strict (<= 6.3 km, <= 3 d; 393: train 311, test 82) | 0.319 | 0.127 | 0.413 | 0.357 | 0.191 | 0.039 | 0.302 | 0.238 |

- Cells where Granite beats stage1_A/e1: tile 0 of 56; strict 1 of 56 (16S phyto retro1, 0.654 vs
  0.649). Closest strict cells: 16S pc causal 0.291 vs 0.296, 16S nmf_k15 retro1 0.214 vs 0.217,
  18S taxon 0.074 vs 0.078 (causal).
- Granite beats stage1_D3/e1 in some strict 16S cells: phyto in every window (0.646-0.654 vs
  0.512-0.550), nmf_k10 causal (0.313 vs 0.260), pc causal (0.291 vs 0.237). D3 still leads on the
  family mean.
- Granite beats raw reflectance and meta almost everywhere, and the B / C arms on many families.
- The strict subset helps Granite (16S mean 0.249 -> 0.319) and costs us (A/e1 0.456 -> 0.413),
  but the gap stays ~0.1 R^2 (16S) and ~0.11 (18S). The strict test set is 82 samples (47 with PACE).
- Spearman (family mean, retro3; from the copied probes_summary.csv): tile 16S Granite 0.573 vs
  A/e1 0.665, D3/e1 0.633; 18S 0.525 vs 0.608, 0.588; Granite above A/e1 in 0 of 56 cells. Strict
  16S 0.592 vs 0.614, 0.585; 18S 0.544 vs 0.577, 0.542; Granite above A/e1 in 3 of 56. On the strict
  subset Granite's ranking skill is close to A and level with D3, so the bootstrap intervals decide
  whether A's lead there is real.
- The robustness step (rotation, bootstrap) did not run in 116743/116744: under `python -m` the
  options --embeddings-from / --extra-features were set only on `__main__`, not on the
  `oefm.model.evaluate` module robust.py imports ("probes: no embeddings for window ..."). Fixed;
  rerun with `--steps robust` only.
- Paired bootstrap on the official 2024 test year (robust_bootstrap.csv, 1,000 resamples within the 4
  test cruises; difference to stage1_A/e1, 56 eDNA family x window cells each):
  tile (183 test): Granite mean delta -0.196; interval below 0 in 51 cells, includes 0 in 5, above 0 in
  none; mean P(better than A) 0.01. strict (82 test): Granite mean delta -0.094; below 0 in 13, includes
  0 in 43, above 0 in none; mean P(better) 0.13. For scale, D3 vs A on the same cells: tile -0.026
  (below 0 in 13, none above), strict -0.054 (below 0 in 9, none above). These intervals cover
  sampling within 4 cruises, not cruise-to-cruise variation (rotation does).
- Test-year rotation (scripts/a_vs_d3.py --b granite/...; 2020-2024): tile Granite >= A in 0 % of
  causal cells (1.1 % of all 280), mean A - Granite +0.1444, years 95 % [+0.1240, +0.1683]; strict
  11.4 % (13.2 %), +0.0757 [+0.0609, +0.0846]. Largest strict gaps 16S nmf_k10 +0.140, 16S pc +0.114,
  18S nmf_k5 +0.109; smallest 18S taxon +0.014, 16S phyto +0.028.
- **Why this is lower than the Granite project's ~0.40 (pinned 2026-12-14; to fix before any paper claim).**
  Same samples, different test. (1) Targets: here NMF k5/10/15/20 + pc / phyto / taxon families, NMF fitted
  on training samples (< 2024) only; there 16S k7 / 18S k8 fitted on all 1,207 samples. Our 7-family mean
  includes the hard families (taxon, pc). (2) Split: here train < 2024, test 2024 (183 samples, 4 cruises)
  or the year rotation; there 5-fold pooled out-of-fold over all years (event-date, cruise or 12.6 km block
  groups). (3) Metric: here the median test R^2 per family; there the mean of pooled OOF R^2 per component
  (Granite only: 16S 0.404 event-date / 0.343 cruise / 0.422 block; 18S 0.358 / 0.296 / 0.379;
  multimodal_granite/sensitivity/README.md). (4) Covariates: here sequencing platform and depth; check what
  the Granite-only model there had. Fair test: score Granite and our E1 on the Granite project's own targets
  (Hellinger NMF k7 / k8) and its exact folds and metric, and on our split, with the same covariates.
  Also different: the probe (there CatBoost on the embedding alone, no covariates; here ridge with
  sequencing covariates) and the rows (there 1,118 16S / 1,099 18S samples from 2016-2024; our evaluation set
  starts 2018: 913 / 897 of them). Built 2026-12-14: `scripts/granite_fair.py` (prepare on the laptop -> 
  `eval_results/granite_fair/granite_fair_inputs.npz`; run on the cluster, `cluster/granite_fair.sbatch`):
  the project's targets, fold assignments (read from its OOF files) and CatBoost settings, plus ridge and a
  2024 hold-out, for Granite, raw, v3 E1 and j5 E1 (causal and retro) on the same paired rows; Granite also
  on all of the project's rows to reproduce 0.404 / 0.422. Our sets: job 120394, below.
  **Granite part, from the local smoke test (ridge, real Granite embeddings and targets; 2026-12-14).** Mean
  over components of the pooled OOF R^2, block / cruise / event date / 2024 hold-out:
  16S all 1,118 rows 0.440 / 0.378 / 0.421 / 0.157; paired 898 rows (in our evaluation set) 0.437 / 0.370 /
  0.425 / 0.268. 18S all 1,099 rows 0.394 / 0.338 / 0.373 / -1.200; paired 882 rows 0.392 / 0.338 / 0.373 /
  -1.035 (18S NMF5 -10.9 / -9.9 in 2024: nearly absent that year; without it 0.189 all rows / 0.227 paired).
  Ridge matches or slightly exceeds the project's CatBoost numbers under its CV (16S CatBoost 0.404 event
  date / 0.422 block / 0.343 cruise), so the probe is not the cause. The gap is the test: the same Granite model loses ~0.15-0.27 (16S) on a 2024
  hold-out, which is what our benchmark uses. Restricting to our 2018+ rows changes little.
  **G-fair cluster result (job 120394, 2026-12-14; files in eval_results/granite_fair/summary.csv, compare.csv).**
  Rows: 16S 1,118 project rows, 912 paired (every set present); 18S 1,099, 896 paired. 11,040 fits, 2,873 s. Paired rows, Granite project's targets (Hellinger NMF k8), folds and metric (mean
  over components of the pooled OOF R^2, mean of 3 repeats; 2024 = train < 2024, test 2024). Set vs Granite,
  difference and 95 % cluster-bootstrap interval over the scheme's groups:

  | 18S, CatBoost | block 12.6 km | cruise | event date | 2024 hold-out |
  |---|---|---|---|---|
  | Granite | 0.375 | 0.299 | 0.361 | -0.860 |
  | v3_A_s1 E1 causal | 0.520 (+0.145 [+0.087, +0.196]) | 0.489 (+0.190 [+0.160, +0.226]) | 0.553 (+0.192 [+0.163, +0.224]) | -0.025 (+0.835 [+0.487, +1.352]) |
  | v3_A_s1 E1 retro | 0.507 (+0.131 [+0.081, +0.178]) | 0.481 (+0.182 [+0.149, +0.219]) | 0.537 (+0.176 [+0.149, +0.206]) | -0.155 (+0.706 [+0.416, +1.118]) |
  | j5_A_s1 E1 causal | 0.494 (+0.119 [+0.061, +0.172]) | 0.466 (+0.166 [+0.133, +0.207]) | 0.540 (+0.179 [+0.152, +0.210]) | -0.074 (+0.787 [+0.439, +1.304]) |
  | j5_A_s1 E1 retro | 0.495 (+0.120 [+0.067, +0.168]) | 0.458 (+0.159 [+0.126, +0.197]) | 0.521 (+0.160 [+0.132, +0.190]) | -0.268 (+0.592 [+0.305, +0.960]) |
  | raw causal | 0.248 (-0.127 [-0.165, -0.092]) | 0.224 (-0.075 [-0.120, -0.028]) | 0.261 (-0.100 [-0.131, -0.066]) | -0.755 (+0.105 [-0.286, +0.483]) |
  | raw retro | 0.253 (-0.122 [-0.155, -0.090]) | 0.223 (-0.076 [-0.120, -0.034]) | 0.269 (-0.092 [-0.123, -0.058]) | -0.686 (+0.175 [-0.186, +0.554]) |

  | 18S, ridge | block 12.6 km | cruise | event date | 2024 hold-out |
  |---|---|---|---|---|
  | Granite | 0.393 | 0.340 | 0.370 | -1.041 |
  | v3_A_s1 E1 causal | 0.490 (+0.097 [+0.054, +0.147]) | 0.490 (+0.151 [+0.113, +0.188]) | 0.542 (+0.172 [+0.141, +0.204]) | 0.047 (+1.089 [+0.693, +1.608]) |
  | v3_A_s1 E1 retro | 0.476 (+0.083 [+0.037, +0.134]) | 0.492 (+0.152 [+0.117, +0.191]) | 0.530 (+0.159 [+0.131, +0.190]) | -0.106 (+0.935 [+0.590, +1.341]) |
  | j5_A_s1 E1 causal | 0.468 (+0.075 [+0.030, +0.122]) | 0.470 (+0.130 [+0.093, +0.173]) | 0.520 (+0.150 [+0.117, +0.185]) | -0.114 (+0.928 [+0.503, +1.456]) |
  | j5_A_s1 E1 retro | 0.461 (+0.068 [+0.024, +0.115]) | 0.458 (+0.118 [+0.077, +0.162]) | 0.500 (+0.130 [+0.098, +0.165]) | -0.193 (+0.849 [+0.469, +1.253]) |
  | raw causal | 0.257 (-0.136 [-0.163, -0.103]) | 0.224 (-0.116 [-0.167, -0.056]) | 0.264 (-0.106 [-0.142, -0.068]) | -1.121 (-0.079 [-0.695, +0.446]) |
  | raw retro | 0.258 (-0.135 [-0.161, -0.103]) | 0.232 (-0.108 [-0.159, -0.047]) | 0.266 (-0.104 [-0.139, -0.070]) | -0.775 (+0.266 [-0.091, +0.654]) |

  Reading (18S): under the Granite project's own protocol, Granite reproduces its numbers (CatBoost block
  0.375 vs the project's 0.379; ridge 0.393), and every E1 set beats it in every scheme, intervals excluding
  0: +0.07 to +0.15 on 12.6 km blocks, +0.12 to +0.19 across cruises and event dates. Raw Rrs is 0.08-0.14
  below Granite, so the gain is the encoder, not the inputs. So the Florida gain is real and protocol
  independent; the Bio-GO-SHIP shortfall is specific to that benchmark (see the diagnosis under J5). The
  Florida-only v3 is ahead of j5 by 0.01-0.03 in every 18S cell (the same small corridor cost as in the J5
  section). The 2024 hold-out is negative for every set (18S NMF component nearly absent in 2024) but E1
  is far less negative than Granite.

  | 16S, CatBoost | block 12.6 km | cruise | event date | 2024 hold-out |
  |---|---|---|---|---|
  | Granite, all 1,118 project rows | 0.422 | 0.343 | 0.404 | 0.326 |
  | Granite (paired) | 0.408 | 0.328 | 0.400 | 0.361 |
  | v3_A_s1 E1 causal | 0.582 (+0.175 [+0.117, +0.219]) | 0.562 (+0.234 [+0.196, +0.283]) | 0.626 (+0.226 [+0.201, +0.257]) | 0.633 (+0.272 [+0.208, +0.342]) |
  | v3_A_s1 E1 retro | 0.563 (+0.155 [+0.102, +0.201]) | 0.554 (+0.226 [+0.195, +0.263]) | 0.611 (+0.211 [+0.188, +0.238]) | 0.627 (+0.265 [+0.204, +0.331]) |
  | j5_A_s1 E1 causal | 0.565 (+0.157 [+0.105, +0.201]) | 0.549 (+0.221 [+0.179, +0.268]) | 0.611 (+0.212 [+0.186, +0.242]) | 0.597 (+0.235 [+0.161, +0.313]) |
  | j5_A_s1 E1 retro | 0.547 (+0.139 [+0.085, +0.184]) | 0.542 (+0.213 [+0.185, +0.250]) | 0.597 (+0.198 [+0.174, +0.224]) | 0.603 (+0.241 [+0.184, +0.301]) |
  | raw causal | 0.292 (-0.116 [-0.147, -0.092]) | 0.272 (-0.056 [-0.095, -0.013]) | 0.317 (-0.083 [-0.115, -0.051]) | 0.298 (-0.064 [-0.135, -0.011]) |
  | raw retro | 0.297 (-0.111 [-0.144, -0.087]) | 0.276 (-0.052 [-0.089, -0.012]) | 0.319 (-0.081 [-0.111, -0.050]) | 0.265 (-0.097 [-0.161, -0.054]) |

  | 16S, ridge | block 12.6 km | cruise | event date | 2024 hold-out |
  |---|---|---|---|---|
  | Granite, all rows | 0.443 | 0.379 | 0.422 | 0.260 |
  | Granite (paired) | 0.455 | 0.370 | 0.422 | 0.308 |
  | v3_A_s1 E1 causal | 0.580 (+0.125 [+0.052, +0.177]) | 0.570 (+0.200 [+0.152, +0.256]) | 0.628 (+0.206 [+0.175, +0.240]) | 0.594 (+0.286 [+0.170, +0.430]) |
  | v3_A_s1 E1 retro | 0.556 (+0.101 [+0.018, +0.161]) | 0.557 (+0.188 [+0.152, +0.233]) | 0.614 (+0.193 [+0.164, +0.224]) | 0.608 (+0.300 [+0.181, +0.448]) |
  | j5_A_s1 E1 causal | 0.573 (+0.118 [+0.044, +0.166]) | 0.567 (+0.197 [+0.151, +0.254]) | 0.617 (+0.195 [+0.166, +0.227]) | 0.618 (+0.311 [+0.198, +0.456]) |
  | j5_A_s1 E1 retro | 0.549 (+0.094 [+0.027, +0.144]) | 0.542 (+0.172 [+0.136, +0.216]) | 0.599 (+0.177 [+0.148, +0.208]) | 0.552 (+0.244 [+0.118, +0.391]) |
  | raw causal | 0.307 (-0.148 [-0.177, -0.111]) | 0.288 (-0.082 [-0.135, -0.013]) | 0.318 (-0.103 [-0.136, -0.069]) | 0.298 (-0.009 [-0.125, +0.127]) |
  | raw retro | 0.302 (-0.153 [-0.182, -0.117]) | 0.278 (-0.092 [-0.140, -0.032]) | 0.316 (-0.106 [-0.136, -0.072]) | 0.324 (+0.016 [-0.084, +0.144]) |

  18S Granite on all 1,099 project rows: CatBoost 0.379 / 0.296 / 0.358 / -0.772, ridge 0.389 / 0.337 / 0.374 /
  -1.212 (block / cruise / event date / 2024). Median over components (robust to 18S NMF5 in 2024), paired,
  CatBoost, block / cruise / event date / 2024: 16S Granite 0.428 / 0.267 / 0.406 / 0.354, v3 causal 0.613 /
  0.525 / 0.633 / 0.621, j5 causal 0.611 / 0.515 / 0.609 / 0.611; 18S Granite 0.389 / 0.297 / 0.364 / 0.240,
  v3 causal 0.505 / 0.554 / 0.616 / 0.534, j5 causal 0.483 / 0.520 / 0.608 / 0.517 (full table in summary.csv).

  **Conclusion (G-fair).** On all 1,118 16S rows the cluster run reproduces the Granite project's CatBoost
  numbers exactly (0.422 block / 0.343 cruise / 0.404 event date), so this is the project's protocol. Under
  it, every E1 set beats Granite in every scheme, assay and probe, all 64 intervals excluding 0 (16S +0.09 to
  +0.31, 18S +0.07 to +0.19 outside the 2024 cell). The earlier 0.25 vs ~0.40 was our harder benchmark (2024
  hold-out, our NMF and families), not an unfair comparison; the Florida gain over Granite holds under both.
  The smallest gains are on 12.6 km blocks (spatially held-out), as expected. v3 leads j5 in every cell but
  one (16S ridge 2024 causal, j5 0.618 vs v3 0.594), by 0.00-0.04 outside the 18S 2024 cell. Raw Rrs is
  below Granite everywhere except the 2024 cells, where it ties, so the gain comes from the encoder.
  Figure: `eval_results/granite_fair/granite_fair_bars.png` (scripts/plot_granite_fair.py; CatBoost, causal,
  paired rows; J5 labelled "Short global pilot"); event-date-only version for showing people: `granite_fair_eventdate.png`
  (16S 0.63 / 0.61 / 0.40 / 0.32, 18S 0.55 / 0.54 / 0.36 / 0.26 for v3 / j5 / Granite / raw). Open question it raised: is j5's small Florida cost step
  dilution? Test T3 (j5 at 60,000 steps) is queued behind T2 (cluster_instructions.md).

  **G-fair2: temperature and Granite + ours (job 120422, 2026-12-14; eval_results/granite_fair_tc/).** Same
  protocol, causal, paired rows that also have in-situ CTD temperature (T as a cubic in standardised T).
  Mean over components of the pooled OOF R^2, block / cruise / event date / 2024:

  | | 16S CatBoost | 16S ridge | 18S CatBoost | 18S ridge |
  |---|---|---|---|---|
  | T alone | 0.152 / 0.088 / 0.130 / 0.114 | 0.140 / 0.135 / 0.149 / 0.147 | 0.106 / 0.063 / 0.090 / -1.344 | 0.112 / 0.088 / 0.110 / -1.309 |
  | Granite | 0.403 / 0.328 / 0.399 / 0.372 | 0.453 / 0.369 / 0.423 / 0.301 | 0.368 / 0.298 / 0.360 / -0.850 | 0.391 / 0.338 / 0.368 / -1.095 |
  | Granite + T | 0.429 / 0.345 / 0.420 / 0.389 | 0.481 / 0.408 / 0.455 / 0.351 | 0.395 / 0.316 / 0.378 / -0.947 | 0.411 / 0.352 / 0.386 / -1.244 |
  | v3 E1 | 0.585 / 0.561 / 0.627 / 0.633 | 0.577 / 0.573 / 0.629 / 0.606 | 0.517 / 0.487 / 0.549 / -0.049 | 0.489 / 0.492 / 0.541 / 0.048 |
  | v3 E1 + T | 0.595 / 0.579 / 0.647 / 0.663 | 0.603 / 0.602 / 0.650 / 0.627 | 0.540 / 0.504 / 0.571 / -0.112 | 0.510 / 0.514 / 0.560 / 0.072 |
  | Granite + v3 E1 | 0.590 / 0.560 / 0.627 / 0.610 | 0.594 / 0.574 / 0.635 / 0.593 | 0.533 / 0.483 / 0.552 / -0.198 | 0.514 / 0.500 / 0.548 / -0.065 |
  | j5 E1 | 0.559 / 0.554 / 0.614 / 0.601 | 0.568 / 0.566 / 0.615 / 0.603 | 0.492 / 0.464 / 0.537 / -0.152 | 0.470 / 0.467 / 0.520 / -0.124 |
  | j5 E1 + T | 0.601 / 0.571 / 0.638 / 0.630 | 0.598 / 0.600 / 0.645 / 0.646 | 0.531 / 0.501 / 0.572 / -0.077 | 0.490 / 0.492 / 0.541 / -0.048 |
  | Granite + j5 E1 | 0.583 / 0.545 / 0.620 / 0.599 | 0.593 / 0.566 / 0.627 / 0.600 | 0.512 / 0.469 / 0.544 / -0.201 | 0.499 / 0.482 / 0.535 / -0.132 |
  | raw | 0.289 / 0.272 / 0.317 / 0.300 | 0.307 / 0.290 / 0.319 / 0.298 | 0.246 / 0.225 / 0.263 / -0.760 | 0.256 / 0.226 / 0.263 / -1.117 |

  Paired differences (95 % cluster bootstrap; block / cruise / event date; full table in compare.csv):
  - Gain from T: Granite +0.017 to +0.039 (16S), +0.014 to +0.027 (18S), all intervals above 0; v3 +0.010
    to +0.028 (16S), +0.017 to +0.023 (18S); j5 +0.017 to +0.041 / +0.020 to +0.039. About the same size
    for both encoders, and the same under CatBoost (which can form T x optics interactions) as under ridge.
  - Ours + T vs Granite + T: v3 +0.099 to +0.234 (CatBoost 16S +0.166 / +0.234 / +0.228; 18S +0.145 /
    +0.188 / +0.194), j5 +0.080 to +0.226; every interval excludes 0 (2024 too).
  - Granite added to ours: on 12.6 km blocks a little (v3 +0.005 [-0.002, +0.013] 16S CatBoost, +0.018
    ridge; 18S +0.016 / +0.025; j5 +0.020 to +0.029), across cruises and event dates ~0 (-0.009 to +0.015,
    intervals include 0), in 2024 slightly negative (18S -0.008 to -0.148). The block-only gain is about the
    size of T's and smaller than T's on 16S CatBoost, i.e. Granite's extra over E1 behaves like temperature.

  Reading: in Florida, temperature is a small add-on (+0.01 to +0.04) for both encoders, interactions do not
  change that, and Granite holds almost nothing E1 lacks. The Florida lead over Granite is unchanged with T on
  both sides. So Florida cannot explain the Bio-GO-SHIP gap; it points to what differs there: temperature
  explaining much more of the open-ocean targets (T alone 8.06 vs j5 7.82 on Bio-GO-SHIP; T alone 0.09-0.15
  vs E1 0.49-0.65 in Florida) and low optical variation (D4).
- Conclusion: the benchmark gives no reason to stop this training. Remaining caveat: Granite is
  scored on its own tile choice (whole 12.6 km tile mean-pooled); a sample-centred re-extraction is
  the last fairness step, unlikely to close a 0.1 gap.


## Pressure tests (job eval_pressure6, 2026-12-01): the year rotation partly measures site recognition

stage1_6 embeddings (A, D3, D5), windows causal / retro / retro1 / retro3, `scripts/pressure_tests.py`
(means over cells pooled across windows and test years; 95 % intervals resample whole test years).

**(3) Where-and-when baseline, year rotation (eDNA, 280 cells).** Best baseline per cell is `site_season`
(per-station mean and seasonal cycle) in 276 of 280. Mean values: meta 0.072, meta_rff 0.193, site_season
0.336, A 0.325, D3 0.305, D5 0.320. Embedding - best baseline: A -0.0118 [-0.0239, +0.0003] (wins 45.4 %),
D3 -0.0318 [-0.0491, -0.0152] (38.9 %), D5 -0.0160 [-0.0285, -0.0007] (42.1 %). 16S causal: A +0.0066
[-0.0270, +0.0348] (57.1 %), D3 -0.0255, D5 -0.0083. 18S causal: A -0.0285 [-0.0462, -0.0108], D3 -0.0406,
D5 -0.0225 [-0.0345, -0.0113]. Under the year rotation no embedding beats memorising station + season.

**(4) Repeated-station leakage.** Share of test samples whose station is in training: randfold 0.97,
siteout 0.00, blockout 0.00. Mean value randfold / siteout / blockout and the drop to siteout (95 %):

| | 16S randfold / siteout / blockout | drop to siteout | 18S randfold / siteout / blockout | drop to siteout |
|---|---|---|---|---|
| meta | 0.079 / 0.014 / -0.078 | +0.065 (83 %) | 0.063 / 0.008 / -0.068 | +0.055 (88 %) |
| meta_rff | 0.215 / 0.112 / 0.032 | +0.103 (48 %) | 0.143 / 0.060 / 0.014 | +0.084 (58 %) |
| site_season | 0.362 / -0.029 / -0.060 | +0.391 [+0.359, +0.439] (108 %) | 0.260 / -0.038 / -0.058 | +0.298 (114 %) |
| A | 0.380 / 0.311 / 0.287 | +0.070 [+0.053, +0.081] (18 %) | 0.261 / 0.219 / 0.191 | +0.042 [+0.036, +0.047] (16 %) |
| D3 | 0.347 / 0.161 / 0.145 | +0.186 [+0.166, +0.207] (54 %) | 0.244 / 0.103 / 0.075 | +0.141 [+0.128, +0.155] (58 %) |
| D5 | 0.363 / 0.198 / 0.181 | +0.165 [+0.143, +0.186] (46 %) | 0.257 / 0.135 / 0.116 | +0.122 [+0.111, +0.135] (47 %) |

Drop to blockout: A 16S +0.093 (25 %), 18S +0.070 (27 %); D3 +0.202 (58 %) / +0.168 (69 %); D5 +0.183 (50 %)
/ +0.141 (55 %). SFER (nutrients + Chl) randfold / siteout / blockout: A 0.236 / 0.173 / 0.186 (drop
+0.063, 27 %), D3 0.238 / 0.196 / 0.169 (+0.042, 18 %), D5 0.250 / 0.212 / 0.189 (+0.038 [+0.024, +0.050],
15 %); site_season 0.156 / -0.097 / -0.151, meta_rff 0.122 / -0.012 / 0.017.

**(3) on held-out sites.** siteout means: meta 0.011, meta_rff 0.086, site_season -0.033, A 0.265, D3
0.132, D5 0.166. Embedding - best baseline (all 280 eDNA cells): A +0.1719 [+0.1500, +0.1959] (wins
99.3 %), D3 +0.0387 [+0.0098, +0.0686] (65.4 %), D5 +0.0734 [+0.0458, +0.1018] (78.6 %); 16S causal A
+0.199, D3 +0.053 [-0.004, +0.101], D5 +0.082; 18S causal A +0.161, D3 +0.049, D5 +0.078. blockout: A
+0.2065 [+0.1809, +0.2346] (100 %), D3 +0.0780 (81.8 %), D5 +0.1157 [+0.0828, +0.1487] (89.6 %).

**Reading.** All three embeddings carry ocean information beyond where and when (they beat every baseline
on held-out sites), but much of the D arms' eDNA score under the year rotation is site recognition: they
lose about half of it when the station is new, A loses about a sixth. On new sites A leads D5 on eDNA by
roughly +0.11 (16S) and +0.08 (18S) (pooled means; paired intervals pending: `a_vs_d3.py --split siteout`).
On SFER nutrients the D arms keep their lead on new sites (D5 0.212 vs A 0.173 under siteout). D5
generalises better than D3 (siteout 0.198 vs 0.161 on 16S), so ν is not simply trading generalisation for
reconstruction. The 2.11 comparison so far (rotation) understated A on eDNA; leave-site-out is the fairer
headline for eDNA from here on. Why the D arms carry site identity is not tested; one possibility is that
reconstruction keeps fixed site-specific optical signals (e.g. bottom reflectance on the shallow Keys
stations).

- **Paired A - D5 on held-out sites (a_vs_d3.py --split, eval_pressure6/robust_spatial.csv, 2026-12-01).**
  siteout: causal D5 >= A in 1.4 % of 70 cells, mean A - D5 +0.1003, years 95 % [+0.0927, +0.1088]; all
  windows 2.9 % of 280, +0.0985 [+0.0898, +0.1087]; 16S causal +0.1168 [+0.1097, +0.1228] (0 %), 18S causal
  +0.0838 [+0.0724, +0.0960] (2.9 %). blockout: causal 1.4 %, +0.0922 [+0.0828, +0.1041]; all windows 3.2 %,
  +0.0908 [+0.0826, +0.1025]; 16S causal +0.1118, 18S causal +0.0726. Per family (siteout, mean over years x
  windows; cells D5 >= A of 20): A leads in every family, including nmf_k5 (16S +0.122, 2; 18S +0.103, 0),
  where D led under the rotation; largest 16S pc +0.151, 16S phyto +0.134; smallest 18S taxon +0.017 (3).
  By the 2.11 rule applied on held-out sites: A wins clearly (>= 70 % of cells, year interval excludes 0),
  in both splits and every window. D's coarse-community advantage under the rotation was site recognition.
  Left for D on new sites: SFER nutrients (D5 0.212 vs A 0.173 siteout, pooled) and CRCP fish (not
  site-tested; random survey units).

- **All five arms (eval_pressure5, stage1_5 embeddings, 2026-12-02).** A and D3 reproduce eval_pressure6
  exactly (same embeddings). New: B (JEPA + SIGReg), C (B + PACE residual) and D (C + reconstruction ν 0.1).
  Mean value randfold / siteout / blockout, drop to siteout:

  | arm (reconstruction weight) | 16S | drop | 18S | drop | SFER |
  |---|---|---|---|---|---|
  | B (none) | 0.201 / -0.078 / -0.113 | +0.279 (139 %) | 0.145 / -0.066 / -0.105 | +0.212 (146 %) | 0.170 / -0.030 / -0.150 |
  | C (none) | 0.208 / -0.048 / -0.077 | +0.257 (123 %) | 0.146 / -0.056 / -0.086 | +0.203 (139 %) | 0.180 / 0.052 / -0.042 |
  | D (ν 0.1) | 0.342 / 0.156 / 0.127 | +0.186 (54 %) | 0.239 / 0.101 / 0.073 | +0.139 (58 %) | 0.251 / 0.207 / 0.178 |
  | D3 (ν 0.3) | 0.347 / 0.161 / 0.145 | +0.186 (54 %) | 0.244 / 0.103 / 0.075 | +0.141 (58 %) | 0.238 / 0.196 / 0.169 |
  | D5 (ν 0.5, pressure6) | 0.363 / 0.198 / 0.181 | +0.165 (46 %) | 0.257 / 0.135 / 0.116 | +0.122 (47 %) | 0.250 / 0.212 / 0.189 |
  | A (reconstruction only) | 0.380 / 0.311 / 0.287 | +0.070 (18 %) | 0.261 / 0.219 / 0.191 | +0.042 (16 %) | 0.236 / 0.173 / 0.186 |

  Embedding - best baseline under siteout (280 eDNA cells): B -0.1651 [-0.1969, -0.1397] (wins 2.5 %), C
  -0.1453 [-0.1793, -0.1138] (3.2 %), D +0.0354 [+0.0026, +0.0683] (64.3 %); blockout B -0.1415 (3.6 %), C
  -0.1139 (4.6 %), D +0.0679 [+0.0306, +0.1053] (76.1 %). Under the rotation B (0.189) and C (0.196) were
  already at meta_rff (0.193) and far below site_season (0.336).
  **Reading.** The pure JEPA arms carry no eDNA signal that transfers to a new station: on held-out sites they
  score below zero, below even lat/lon/season (meta_rff 0.086), so their rotation score was site recognition
  only. Transfer to new stations rises monotonically with the reconstruction weight (16S siteout: ν 0 -0.08,
  0.1 0.156, 0.3 0.161, 0.5 0.198, A 0.311), i.e. what generalises comes from the reconstruction objective.
  Expect D7 between D5 and A on new sites; this supports A for stage 2. SFER is the exception again: D (ν 0.1)
  is best on new sites (siteout 0.207) and A lowest of the reconstruction arms (0.173), though A leads under
  blockout over D3.


## D7 (ν 0.7) check (eval_stage1_7, 2026-12-03): D7 = D5; A stays the stage-2 model

`a_vs_d3.py` on eval_stage1_7 (a - b, 95 % intervals resampling test years; 280 eDNA cells, 70 causal).
| comparison | split | b >= a (all / causal) | mean a - b all windows [years] | causal [years] |
|---|---|---|---|---|
| A - D7 | siteout | 2.5 % / 0.0 % | +0.0996 [+0.0933, +0.1059] | +0.1003 [+0.0876, +0.1130] |
| A - D7 | blockout | 1.8 % / 0.0 % | +0.0947 [+0.0903, +0.1015] | +0.0959 [+0.0869, +0.1019] |
| D5 - D7 | siteout | 46.1 % / 50.0 % | +0.0011 [-0.0039, +0.0061] | -0.0000 [-0.0073, +0.0068] |
| A - D7 | year rotation | 42.1 % / 45.7 % | +0.0079 [+0.0032, +0.0124] | +0.0089 [-0.0016, +0.0219] |

A - D7 siteout per family: A leads all 14 (16S nmf_k5 +0.127 with D7 >= A in 2 of 20 cells, pc +0.128,
phyto +0.133, nmf_k20 +0.089, taxon +0.072; 18S nmf_k5 +0.123, taxon +0.018 with 4 of 20). D5 - D7 siteout
per family: within +/-0.023 (largest 16S pc -0.023, D7 ahead in 16 of 20; 18S nmf_k5 +0.020, D5 ahead in
18 of 20). Under the rotation A - D7 is the old picture (D7 ahead on nmf_k5: 16S -0.019, 18S -0.050).
Pressure tests (pressure_tests.py): 16S randfold / siteout / blockout D7 0.363 / 0.202 / 0.182 (D5 0.363 /
0.198 / 0.181), 18S 0.256 / 0.129 / 0.106 (D5 0.257 / 0.135 / 0.116); drop to siteout D7 44 % (16S), 50 %
(18S). D7 - best baseline under siteout +0.0723 [+0.0490, +0.0957] (78.6 %; D5 +0.0734), blockout +0.1118
(92.1 %). SFER D7 0.243 / 0.206 / 0.179 (D5 0.250 / 0.212 / 0.189). Amplitude (amplitude_check.csv): D7 token
rel. distance x0.5 / x2 0.223 / 0.210 (D5 0.199 / 0.189, A 0.865 / 0.860); E1 0.582 / 0.486; log-amplitude
R^2 cv E1 0.986, blue/green cv 0.518 (D5 0.778, A 0.659).
**Reading.** Raising ν from 0.5 to 0.7 changed nothing on new stations: the reconstruction curve is flat
between D3 and D7 on eDNA (16S siteout 0.161 / 0.198 / 0.202) and the jump is only to A (0.311). D7 fails your
rule (does not close A's lead, fine families or otherwise). Stage 2 goes ahead with A.


## Sensor identity (eval_stage1_7 sensor step, 2026-12-03): E1 tells the sensor apart; A amplifies the gap

`sensor_identity.csv` (eval_results/stage1_7): 28 product pairs x 400 matched same-tile same-day pairs (180-198
tiles each), up to 8 shared cells per pair, each observation embedded alone. Medians over pair groups
(paired_2afc / auc / dist_ratio):
| group | raw (input) | A | D5 | D7 |
|---|---|---|---|---|
| MODIS vs other (6 pairs) | 0.990 / 0.991 / 0.51 | 1.000 / 0.999 / 0.49 | 0.968 / 0.932 / 0.15 | 0.996 / 0.997 / 0.19 |
| cross-family, no MODIS (15) | 0.998 / 0.999 / 0.57 | 0.999 / 0.999 / 0.56 | 0.973 / 0.944 / 0.17 | 0.995 / 0.993 / 0.20 |
| same family (OLCI A/B, VIIRS x3; 4) | 0.924 / 0.870 / 0.37 | 0.892 / 0.863 / 0.49 | 0.807 / 0.728 / 0.15 | 0.813 / 0.758 / 0.16 |
Selected pairs: MODIS-VIIRS-SNPP (dt 0.57 h) raw 0.997 / 0.66, A 0.999 / 0.45, D5 0.993 / 0.16. MODIS-OLCI-A
(dt 3.4 h) raw 0.972 / 0.44, A 0.999 / 0.52, D5 0.897 / 0.14. OLCI-A - PACE AOP raw 0.885 / 0.37, A 0.996 /
0.66. PACE AOP - VIIRS: A dist_ratio 0.64-0.68 vs raw 0.56-0.63. OLCI-A - OLCI-B raw 0.764, A 0.846, D5 0.857.
VIIRS-NOAA-20 - SNPP raw 0.999, A 0.854, D5 0.763.
**Reading.** No arm removes the sensor: a linear probe identifies the sensor from E1 of the same cell and day
almost perfectly (cross-family group medians 0.968-1.000 in every arm; correction 2026-12-04: the earlier
wording "2AFC >= 0.97 for every cross-family pair, all arms" was wrong: D5's MODIS-OLCI pairs are 0.897
(OLCI-A) and 0.905 (OLCI-B), D7's 0.953 / 0.960; A's lowest cross-family pair is 0.995). The size of the shift differs: in A the
sensor change is about half of the scene-to-scene change (dist_ratio 0.41-0.70), at or above the input's,
and larger than the input for PACE and OLCI pairs; in D5 / D7 it is 0.12-0.33. So A carries the most sensor
artefact, D5 the least. Caveats: the encoder sees the band set (wavelengths), so identity is in principle
always available; high-dimensional linear separability can come from a small consistent offset, so
dist_ratio, not AUC, is the size measure; MODIS-OLCI pairs include ~3.4 h of real change and different
geometry. What this test does not show is downstream harm: whether a probe trained on mixed-sensor embeddings
loses skill on MODIS-only embeddings (historical use). That needs a cross-sensor transfer test.


## MODIS-only transfer (eval_transfer7, 2026-12-03): the encoder harmonises sensors; A's eDNA lead survives

`scripts/transfer_test.py` on robust_transfer.csv. Samples with both all-sensor and MODIS-only embeddings: eDNA
causal 885, retro 880, retro1 418, retro3 713; SFER 2,832 / 2,733 / 1,235 / 2,169; CRCP 2,911 / 2,949; MaxN
3,286 / 3,434. Means over cells (years 95 %). shift = modis_modis - all_modis; info = all_all - modis_modis.

| split / set | features | all_all | all_modis | modis_modis | shift cost | info cost |
|---|---|---|---|---|---|---|
| rotate / eDNA | A | 0.317 | 0.274 | 0.296 | +0.022 [+0.011, +0.037] | +0.021 [+0.018, +0.023] |
| | D5 | 0.303 | 0.262 | 0.278 | +0.016 [+0.010, +0.022] | +0.026 |
| | A+D5 | 0.334 | 0.300 | 0.312 | +0.011 [+0.001, +0.022] | +0.022 |
| | raw | 0.126 | -0.005 | 0.136 | +0.141 [+0.112, +0.168] | -0.010 |
| siteout / eDNA | A | 0.255 | 0.202 | 0.231 | +0.030 [+0.011, +0.047] | +0.024 |
| | D5 | 0.148 | 0.117 | 0.136 | +0.019 [+0.013, +0.026] | +0.012 |
| | A+D5 | 0.234 | 0.199 | 0.216 | +0.017 [+0.006, +0.029] | +0.017 |
| | raw | 0.103 | -0.090 | 0.104 | +0.194 [+0.143, +0.249] | -0.001 |
| rotate / SFER | A | 0.205 | 0.180 | 0.201 | +0.021 [-0.009, +0.056] | +0.004 |
| | D5 | 0.211 | 0.183 | 0.210 | +0.027 [+0.010, +0.047] | +0.001 |
| | raw | 0.171 | -0.044 | 0.157 | +0.201 [+0.131, +0.276] | +0.014 |
| siteout / SFER | A | 0.120 | 0.056 | 0.147 | +0.091 [+0.027, +0.170] | -0.028 [-0.063, +0.010] |
| | D5 | 0.174 | 0.152 | 0.173 | +0.021 [+0.010, +0.033] | +0.001 |
| | A+D5 | 0.156 | 0.123 | 0.172 | +0.049 [+0.009, +0.091] | -0.016 |
| | raw | 0.162 | -0.154 | 0.142 | +0.297 [+0.202, +0.392] | +0.019 |
| rotate / CRCP | A / D5 / A+D5 | 0.290 / 0.309 / 0.317 | 0.264 / 0.301 / 0.300 | 0.276 / 0.274 / 0.289 | A +0.013, D5 -0.027 | |
| rotate / MaxN | A / D5 / A+D5 | 0.090 / 0.067 / 0.101 | 0.074 / 0.048 / 0.081 | 0.090 / 0.077 / 0.099 | A +0.015, D5 +0.029 | |

A - D5: eDNA siteout all_all +0.107 [+0.100, +0.114] (D5 >= A 1 %), all_modis +0.084 [+0.072, +0.098] (6 %),
modis_modis +0.095 [+0.082, +0.109] (4 %); eDNA rotate all_modis +0.012 [-0.002, +0.019]. SFER siteout all_all
-0.055 [-0.092, -0.017], all_modis -0.096 [-0.200, -0.032] (64 %), modis_modis -0.026 [-0.076, +0.016].
CRCP rotate all_modis -0.037 [-0.061, -0.002]; MaxN +0.026 [+0.010, +0.043]. eDNA siteout all_modis per family
A / A+D5 / D5: nmf_k5 0.434 / 0.422 / 0.298, phyto 0.365 / 0.360 / 0.276, pc 0.074 / 0.080 / -0.016.
**Reading.** (1) The encoder harmonises sensors: a probe trained on mixed-sensor inputs and applied to
MODIS-only inputs loses 0.14-0.30 on raw reflectance but only 0.01-0.03 on the embeddings (eDNA), so the
sensor identity found by the identity test is mostly a small offset, not a different representation.
(2) A's eDNA lead survives MODIS-only use (+0.084 on new stations). (3) The exception is SFER on new stations:
A's shift cost is +0.091 (wide interval) and D5's +0.021, matching A's larger sensor shift. Refitting the
probe on MODIS-only embeddings removes it (A modis_modis 0.147 vs D5 0.173, interval includes 0). (4) The
other sensors add little over MODIS alone for these labels (info cost <= 0.026). (5) A+D5 is best under the
rotation (eDNA 0.334) but below A on new stations (0.234 vs 0.255): D5 adds site recognition, not transferable
signal; paired intervals from concat7. Practical rule for A in historical use: fit probes on MODIS-only
embeddings (or on both settings together, untested) rather than reusing a mixed-sensor probe.

## A + D5 concatenated, and Granite on held-out stations (eval_concat7, 2026-12-04)

stage1_7 embeddings; `--concat stage1_A/e1+stage1_D5/e1` (the two E1 vectors side by side, each column
standardised, one ridge penalty); Granite tile embeddings added (`granite/tile`). Your rule: offer A + D5 if
it beats A on nutrients without losing eDNA.

**eDNA, A - (A+D5)** (scripts/a_vs_d3.py, robust_spatial.csv; 280 cells all windows, 70 causal):

| split | (A+D5) >= A, all / causal | mean A - (A+D5), all windows [years] | causal [years] |
|---|---|---|---|
| siteout | 24.3 % / 21.4 % | +0.0210 [+0.0172, +0.0237] | +0.0232 [+0.0152, +0.0312] |
| blockout | 27.9 % / 27.1 % | +0.0142 [+0.0107, +0.0177] | +0.0168 [+0.0125, +0.0210] |

Per family (siteout, mean over years and windows; cells (A+D5) >= A of 20): 16S nmf_k10 +0.028 (5),
nmf_k15 +0.022 (7), nmf_k20 +0.024 (3), nmf_k5 +0.020 (6), pc +0.035 (3), phyto +0.032 (3), taxon +0.011 (7);
18S nmf_k10 +0.028 (4), nmf_k15 +0.033 (1), nmf_k20 +0.020 (2), nmf_k5 +0.014 (4), pc +0.018 (6), phyto
+0.009 (10), taxon +0.003 (7). blockout retro1 is the only window whose interval includes 0 (+0.0061
[-0.0013, +0.0139]). eDNA mean R^2 randfold / siteout / blockout: A 0.320 / 0.265 / 0.239, D5 0.310 /
0.166 / 0.148, A+D5 0.337 / 0.244 / 0.225 (A+D5 best when stations are shared, below A on new ones).

**SFER per target** (mean over 4 windows x 8 test years; differences with year intervals):

| split | target | A | D5 | A+D5 | A+D5 - A | A+D5 - D5 |
|---|---|---|---|---|---|---|
| siteout | Chl | 0.718 | 0.704 | 0.731 | +0.013 [+0.009, +0.018] | +0.027 [+0.020, +0.034] |
| siteout | Si | 0.281 | 0.319 | 0.306 | +0.024 [-0.001, +0.052] | -0.013 [-0.037, +0.010] |
| siteout | PO4 | -0.172 | -0.076 | -0.126 | +0.045 [+0.012, +0.083] | -0.050 [-0.097, -0.005] |
| siteout | NO3 | -0.137 | -0.098 | -0.116 | +0.021 [-0.005, +0.045] | -0.018 [-0.044, +0.012] |
| blockout | Chl | 0.727 | 0.691 | 0.727 | +0.001 [-0.008, +0.007] | +0.036 [+0.028, +0.044] |
| blockout | Si | 0.264 | 0.258 | 0.267 | +0.003 [-0.011, +0.018] | +0.009 [-0.008, +0.024] |
| blockout | PO4 | -0.130 | -0.091 | -0.103 | +0.026 [+0.010, +0.042] | -0.012 [-0.034, +0.005] |
| blockout | NO3 | -0.116 | -0.102 | -0.111 | +0.006 [-0.002, +0.012] | -0.009 [-0.028, +0.009] |
| randfold | Chl | 0.736 | 0.740 | 0.742 | +0.006 [+0.001, +0.012] | +0.002 [-0.005, +0.010] |
| randfold | Si | 0.332 | 0.361 | 0.351 | +0.020 [+0.008, +0.030] | -0.009 [-0.019, -0.000] |
| randfold | PO4 | -0.037 | -0.015 | -0.035 | +0.002 [-0.010, +0.012] | -0.020 [-0.038, -0.003] |
| randfold | NO3 | -0.089 | -0.085 | -0.082 | +0.007 [-0.003, +0.017] | +0.003 [-0.005, +0.010] |

SFER pooled over the four targets (log of job 117855, causal; blockout / randfold / siteout / site effect):
A 0.169 / 0.231 / 0.135 / 0.096; A+D5 0.182 / 0.237 / 0.172 / 0.065; D5 0.192 / 0.246 / 0.208 / 0.038;
D7 0.170 / 0.229 / 0.191 / 0.037; site_season -0.152 / 0.167 / -0.094 / 0.261.

**Granite on held-out stations** (A - granite/tile, same 48,552 test-sample rows):

| split | Granite >= A, all / causal | mean A - Granite, all windows [years] | causal [years] |
|---|---|---|---|
| siteout | 1.8 % / 0.0 % | +0.1229 [+0.0880, +0.1625] | +0.1336 [+0.0969, +0.1641] |
| blockout | 3.6 % / 0.0 % | +0.1166 [+0.0851, +0.1494] | +0.1269 [+0.0934, +0.1547] |

Mean R^2 randfold / siteout / blockout: 16S Granite 0.233 / 0.191 / 0.172 vs A 0.380 / 0.311 / 0.287; 18S
Granite 0.130 / 0.093 / 0.073 vs A 0.261 / 0.219 / 0.191. Granite loses 18-29 % of its score on new
stations (A 16-27 %): it is not a station memoriser, it is weaker throughout.

**Reading.** A + D5 is best only where stations are shared (randfold eDNA 0.337 vs A 0.320); on new
stations it loses to A on eDNA in every family, as D5 alone did, so what D5 adds is station recognition.
Its SFER gain over A on new stations is largest for PO4 (+0.045) and NO3 (+0.021), where every model is
below zero; on the measurable targets it adds +0.013 Chl and +0.024 Si (interval touching 0) at
siteout and ~0 at blockout. By your rule (nutrients up without eDNA down) A + D5 fails: not offered.

## Stage 2 (P / N / PN on A, v3 tiles)

Decision rule fixed before results in `cluster_instructions.md`, decision log "Stage 2 on A". No
evaluation yet; training records only (last 8 log records, steps 29,860-30,000, 20 steps apart).

### Training records (v3 tile store, arm A, 30,000 steps, 4 GPUs x 32)

| Run | Job | Hours | seq/s | Loader wait | Peak GB | Params | Nutrient weight (nominal x scale) | recon (last 8) | OLCI | PACE | MODIS | VIIRS | nut (last 8) | Effective rank E1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3_A_s1 | 117953 | 34.9 | 30.6 | 22.8 % | 26.7 | 40.2 M | - | 0.39-0.69 | 0.80-1.52 | 0.13-1.45 | 0.16-0.26 | 0.22-0.54 | - | 122.9 |
| v3_N1 | 118785 | 44.1 | 24.2 | 7.3 % | 26.7 | 40.2 M + head | 0.1 x 1.4695 = 0.1470 | 0.39-0.64 | 0.78-1.46 | 0.13-1.30 | 0.16-0.24 | 0.21-0.51 | 0.099-0.253 | 197.1 |
| v3_N3 | 118786 | 45.1 | 23.7 | 15.1 % | 26.7 | 40.2 M + head | 0.3 x 1.4497 = 0.4349 | 0.39-0.63 | 0.78-1.49 | 0.13-1.07 | 0.16-0.26 | 0.21-0.52 | 0.061-0.221 | 221.9 |
| v3_P | 118884 | 46.97 (stopped at step 29,519, time limit) | 22.4 | 27.9 % | 26.9 | (A + physics tokens and fusion) | - | 0.44-0.66 | 0.87-1.16 | 0.21-0.76 | 0.17-0.58 | 0.26-0.51 | - | 93.8 |
| j5_A_s1 (Florida + corridors, 50/50) | 119161 | 43.07 | 24.8 | 11.95 % | 26.3 | 40.2 M | - | 0.41-0.69 | 0.85-1.24 | 0.15-1.04 | 0.11-0.46 | 0.26-0.50 | - | 112.2 |
| P+N benchmark | 118167 | 290 steps | 26.3 | 33 % | 27.3 | 46.7 M | 0.1 x 2.1859 = 0.2186 | | | | | | | |

v3_P: last 8 records are steps 29,360-29,500 (the run stopped at 29,519 with the learning rate at ~1.35e-6, the
cosine floor; the checkpoint is treated as final). E1 effective rank 93.8, below A's 122.9: physics in the
context may let E1 use fewer dimensions (one seed; not yet an evaluation). Slower than A (22.4 vs 30.6 seq/s), loader wait 27.9 % (physics inputs).

Calibration (first 200 steps at nutrient weight 0, 800 micro-batches): N1 reconstruction 3.3173, nutrient
2.2574; N3 3.3469, 2.3087; P+N benchmark 3.3008, 1.5100.

Reading (training losses only, not an evaluation):
- The nutrient head does not cost reconstruction: N1's last-8 reconstruction (0.39-0.64, every sensor) is
  within A's (0.39-0.69).
- E1 uses more dimensions with the nutrient head: effective rank 197.1 vs 122.9 (one seed each; A seed 2 gives
  the spread).
- The head fits PISCES closely in training (normalised-log MSE 0.10-0.25 from 2.26 at calibration). This is a
  fit to PISCES, which is never a readout (circular); the readouts are measured SFER nutrients, eDNA and the
  residual-phosphate test.
- With physics on, the starting nutrient loss was 1.51 instead of 2.26-2.31 (benchmark, 200 steps): physics
  inputs already carry PISCES-relevant information, as expected for a physics-driven model. Not yet a result.
- N runs train slower (24.2 vs 30.6 seq/s; 44 h vs 35 h).
- N3 (weight 0.4349, three times N1's) also leaves reconstruction unchanged (last 8: 0.39-0.63) and raises
  E1's effective rank further: 122.9 (A) -> 197.1 (N1) -> 221.9 (N3). Its nutrient loss is lower than N1's
  (0.061-0.221 vs 0.099-0.253), i.e. a closer fit to PISCES. Evaluation pending (L5d).

### First evaluation: v3_A_s1 vs v3_N1 (job 118954, eval stage2_n1, 2026-12-08)

Direction only: one seed of A (the rule needs the v3_A_s1 / v3_A_s2 spread), N3 still training.
All 10,725 samples; causal window; 9,992 with a valid observation in the 3 x 3 cells (1,994 with PACE).
Effective rank at the samples: A e1 126.3, e3 295.8; N1 e1 184.7, e3 387.8. A cell = dataset x family x
test year (x split); value = family median test R^2, sequencing covariates on for eDNA. Intervals
resample whole test years (`scripts/stage2_compare.py`; full table in
`eval_results/stage2_n1/stage2_compare.csv`). Splits: rotate = held-out year, randfold = random folds,
siteout = held-out 0.05 deg stations, blockout = held-out 0.5 deg blocks (siteout / blockout primary).
Fish (CRCP, MaxN) only in the year rotation.

**N1 - A (the nutrient head):**

| Set | Split | Cells | v3_N1/e1 | v3_A_s1/e1 | Difference | 95 % (years) | Share a > b |
|---|---|---|---|---|---|---|---|
| edna | rotate | 70 | 0.328 | 0.327 | +0.001 | [-0.006, +0.006] | 49% |
| edna | randfold | 70 | 0.318 | 0.318 | +0.000 | [-0.008, +0.006] | 51% |
| edna | siteout | 70 | 0.259 | 0.252 | +0.007 | [+0.003, +0.012] | 59% |
| edna | blockout | 70 | 0.247 | 0.243 | +0.004 | [+0.002, +0.005] | 54% |
| edna_16S | rotate | 35 | 0.383 | 0.383 | -0.000 | [-0.003, +0.005] | 49% |
| edna_16S | randfold | 35 | 0.373 | 0.379 | -0.005 | [-0.014, +0.000] | 40% |
| edna_16S | siteout | 35 | 0.304 | 0.300 | +0.003 | [-0.004, +0.012] | 54% |
| edna_16S | blockout | 35 | 0.289 | 0.286 | +0.002 | [-0.007, +0.009] | 46% |
| edna_18S | rotate | 35 | 0.273 | 0.271 | +0.002 | [-0.011, +0.014] | 49% |
| edna_18S | randfold | 35 | 0.263 | 0.258 | +0.005 | [-0.003, +0.013] | 63% |
| edna_18S | siteout | 35 | 0.215 | 0.204 | +0.011 | [+0.004, +0.018] | 63% |
| edna_18S | blockout | 35 | 0.205 | 0.200 | +0.005 | [+0.001, +0.010] | 63% |
| fish | rotate | 11 | 0.033 | 0.037 | -0.004 | [-0.011, +0.005] | 36% |
| sfer | rotate | 32 | 0.242 | 0.238 | +0.004 | [-0.009, +0.016] | 59% |
| sfer | randfold | 32 | 0.239 | 0.236 | +0.003 | [-0.004, +0.010] | 53% |
| sfer | siteout | 32 | 0.149 | 0.140 | +0.009 | [-0.023, +0.044] | 66% |
| sfer | blockout | 32 | 0.189 | 0.191 | -0.001 | [-0.012, +0.010] | 38% |
| sfer:chl | rotate | 8 | 0.700 | 0.695 | +0.005 | [-0.001, +0.012] | 62% |
| sfer:chl | randfold | 8 | 0.698 | 0.696 | +0.002 | [-0.005, +0.010] | 50% |
| sfer:chl | siteout | 8 | 0.678 | 0.676 | +0.002 | [-0.011, +0.015] | 62% |
| sfer:chl | blockout | 8 | 0.664 | 0.675 | -0.011 | [-0.024, +0.001] | 38% |
| sfer:si | rotate | 8 | 0.373 | 0.364 | +0.009 | [-0.014, +0.033] | 50% |
| sfer:si | randfold | 8 | 0.357 | 0.357 | -0.001 | [-0.020, +0.023] | 38% |
| sfer:si | siteout | 8 | 0.297 | 0.281 | +0.016 | [-0.017, +0.051] | 62% |
| sfer:si | blockout | 8 | 0.301 | 0.293 | +0.008 | [-0.015, +0.038] | 38% |
| sfer:po4 | rotate | 8 | -0.029 | -0.035 | +0.006 | [-0.012, +0.025] | 62% |
| sfer:po4 | randfold | 8 | -0.032 | -0.031 | -0.001 | [-0.012, +0.012] | 50% |
| sfer:po4 | siteout | 8 | -0.234 | -0.231 | -0.003 | [-0.103, +0.084] | 75% |
| sfer:po4 | blockout | 8 | -0.094 | -0.090 | -0.005 | [-0.024, +0.017] | 38% |
| sfer:no3 | rotate | 8 | -0.075 | -0.071 | -0.004 | [-0.027, +0.013] | 62% |
| sfer:no3 | randfold | 8 | -0.067 | -0.077 | +0.010 | [+0.001, +0.019] | 75% |
| sfer:no3 | siteout | 8 | -0.146 | -0.166 | +0.021 | [-0.028, +0.068] | 62% |
| sfer:no3 | blockout | 8 | -0.113 | -0.114 | +0.001 | [-0.017, +0.025] | 38% |

**A + physics added downstream - A (the P control; `physics/all` = sample-day and 30-day means of the 13
variables + 30-day max MLD):**

| Set | Split | Cells | v3_A_s1/e1+physics/all | v3_A_s1/e1 | Difference | 95 % (years) | Share a > b |
|---|---|---|---|---|---|---|---|
| edna | rotate | 70 | 0.347 | 0.327 | +0.020 | [+0.014, +0.025] | 77% |
| edna | randfold | 70 | 0.339 | 0.318 | +0.021 | [+0.016, +0.026] | 81% |
| edna | siteout | 70 | 0.285 | 0.252 | +0.032 | [+0.021, +0.043] | 79% |
| edna | blockout | 70 | 0.271 | 0.243 | +0.028 | [+0.022, +0.034] | 77% |
| edna_16S | rotate | 35 | 0.403 | 0.383 | +0.020 | [+0.013, +0.027] | 80% |
| edna_16S | randfold | 35 | 0.399 | 0.379 | +0.021 | [+0.014, +0.028] | 86% |
| edna_16S | siteout | 35 | 0.334 | 0.300 | +0.034 | [+0.019, +0.048] | 80% |
| edna_16S | blockout | 35 | 0.322 | 0.286 | +0.036 | [+0.026, +0.046] | 77% |
| edna_18S | rotate | 35 | 0.290 | 0.271 | +0.019 | [+0.013, +0.026] | 74% |
| edna_18S | randfold | 35 | 0.279 | 0.258 | +0.021 | [+0.015, +0.027] | 77% |
| edna_18S | siteout | 35 | 0.235 | 0.204 | +0.031 | [+0.017, +0.041] | 77% |
| edna_18S | blockout | 35 | 0.221 | 0.200 | +0.021 | [+0.015, +0.027] | 77% |
| fish | rotate | 11 | 0.034 | 0.037 | -0.003 | [-0.008, +0.002] | 45% |
| sfer | rotate | 32 | 0.242 | 0.238 | +0.004 | [-0.003, +0.011] | 56% |
| sfer | randfold | 32 | 0.240 | 0.236 | +0.004 | [-0.005, +0.011] | 56% |
| sfer | siteout | 32 | 0.117 | 0.140 | -0.022 | [-0.047, -0.001] | 34% |
| sfer | blockout | 32 | 0.188 | 0.191 | -0.003 | [-0.022, +0.015] | 50% |
| sfer:chl | rotate | 8 | 0.709 | 0.695 | +0.014 | [-0.005, +0.031] | 62% |
| sfer:chl | randfold | 8 | 0.708 | 0.696 | +0.012 | [-0.008, +0.029] | 62% |
| sfer:chl | siteout | 8 | 0.690 | 0.676 | +0.014 | [-0.008, +0.034] | 62% |
| sfer:chl | blockout | 8 | 0.684 | 0.675 | +0.010 | [-0.009, +0.027] | 62% |
| sfer:si | rotate | 8 | 0.373 | 0.364 | +0.009 | [-0.007, +0.022] | 62% |
| sfer:si | randfold | 8 | 0.371 | 0.357 | +0.013 | [-0.000, +0.025] | 88% |
| sfer:si | siteout | 8 | 0.260 | 0.281 | -0.022 | [-0.049, +0.005] | 25% |
| sfer:si | blockout | 8 | 0.305 | 0.293 | +0.012 | [-0.022, +0.047] | 75% |
| sfer:po4 | rotate | 8 | -0.041 | -0.035 | -0.006 | [-0.017, +0.005] | 38% |
| sfer:po4 | randfold | 8 | -0.043 | -0.031 | -0.012 | [-0.029, +0.000] | 12% |
| sfer:po4 | siteout | 8 | -0.326 | -0.231 | -0.095 | [-0.183, -0.025] | 12% |
| sfer:po4 | blockout | 8 | -0.106 | -0.090 | -0.016 | [-0.031, -0.003] | 25% |
| sfer:no3 | rotate | 8 | -0.071 | -0.071 | -0.001 | [-0.005, +0.004] | 62% |
| sfer:no3 | randfold | 8 | -0.076 | -0.077 | +0.001 | [-0.009, +0.010] | 62% |
| sfer:no3 | siteout | 8 | -0.153 | -0.166 | +0.013 | [-0.039, +0.070] | 38% |
| sfer:no3 | blockout | 8 | -0.132 | -0.114 | -0.018 | [-0.053, +0.015] | 38% |

**A - location-and-season baseline (`site_season`):**

| Set | Split | Cells | v3_A_s1/e1 | site_season | Difference | 95 % (years) | Share a > b |
|---|---|---|---|---|---|---|---|
| edna | rotate | 70 | 0.327 | 0.337 | -0.010 | [-0.038, +0.010] | 47% |
| edna | randfold | 70 | 0.318 | 0.315 | +0.003 | [-0.022, +0.022] | 50% |
| edna | siteout | 70 | 0.252 | -0.032 | +0.285 | [+0.267, +0.302] | 100% |
| edna | blockout | 70 | 0.243 | -0.059 | +0.302 | [+0.284, +0.318] | 100% |
| fish | rotate | 11 | 0.037 | -0.014 | +0.051 | [+0.022, +0.081] | 91% |
| sfer | rotate | 32 | 0.238 | 0.190 | +0.048 | [+0.029, +0.065] | 59% |
| sfer | randfold | 32 | 0.236 | 0.169 | +0.068 | [+0.049, +0.083] | 72% |
| sfer | siteout | 32 | 0.140 | -0.091 | +0.231 | [+0.154, +0.298] | 72% |
| sfer | blockout | 32 | 0.191 | -0.151 | +0.342 | [+0.304, +0.378] | 91% |
| sfer:chl | rotate | 8 | 0.695 | 0.484 | +0.211 | [+0.167, +0.263] | 100% |
| sfer:chl | randfold | 8 | 0.696 | 0.458 | +0.238 | [+0.187, +0.289] | 100% |
| sfer:chl | siteout | 8 | 0.676 | -0.046 | +0.722 | [+0.665, +0.786] | 100% |
| sfer:chl | blockout | 8 | 0.675 | -0.153 | +0.828 | [+0.763, +0.900] | 100% |
| sfer:si | rotate | 8 | 0.364 | 0.336 | +0.028 | [-0.013, +0.067] | 62% |
| sfer:si | randfold | 8 | 0.357 | 0.315 | +0.043 | [+0.000, +0.079] | 88% |
| sfer:si | siteout | 8 | 0.281 | -0.069 | +0.350 | [+0.271, +0.429] | 100% |
| sfer:si | blockout | 8 | 0.293 | -0.166 | +0.459 | [+0.388, +0.531] | 100% |
| sfer:po4 | rotate | 8 | -0.035 | -0.027 | -0.008 | [-0.046, +0.035] | 38% |
| sfer:po4 | randfold | 8 | -0.031 | -0.041 | +0.010 | [-0.013, +0.036] | 62% |
| sfer:po4 | siteout | 8 | -0.231 | -0.169 | -0.063 | [-0.173, +0.034] | 50% |
| sfer:po4 | blockout | 8 | -0.090 | -0.196 | +0.106 | [+0.045, +0.178] | 100% |
| sfer:no3 | rotate | 8 | -0.071 | -0.034 | -0.037 | [-0.091, +0.013] | 38% |
| sfer:no3 | randfold | 8 | -0.077 | -0.058 | -0.019 | [-0.065, +0.026] | 38% |
| sfer:no3 | siteout | 8 | -0.166 | -0.080 | -0.087 | [-0.251, +0.076] | 38% |
| sfer:no3 | blockout | 8 | -0.114 | -0.087 | -0.027 | [-0.154, +0.102] | 62% |

N1 - site_season: eDNA siteout +0.292 [+0.271, +0.308], blockout +0.306 [+0.288, +0.320], rotate -0.009
[-0.044, +0.017]; SFER blockout +0.340 [+0.305, +0.375]. Physics alone (`physics/all`) - site_season:
eDNA siteout +0.176 [+0.155, +0.205], blockout +0.146 [+0.131, +0.168]; physics alone eDNA siteout R^2 0.143
vs A 0.252.

Reading:
- **N1 adds almost nothing to E1 for eDNA**: +0.007 [+0.003, +0.012] on held-out stations, +0.004 [+0.002,
  +0.005] on held-out blocks, N1 ahead in 59 % / 54 % of cells; 0.000 on random folds and held-out years.
  The intervals exclude 0 but the size is about a tenth of the physics control, and the A seed spread is
  not known yet (stage 1: D5 vs D7 differed by 0.001). Fish CRCP slightly worse (-0.017 [-0.027, -0.007]).
- **N1 does not make measured SFER nutrients predictable**: PO4 and NO3 R^2 stay below 0 for A, N1, the
  physics control and site_season on every split. The head fits PISCES in training (MSE 0.10-0.25) but
  E1 + ridge does not carry that to the measured values. The residual-phosphate test (L5c) and the
  PISCES-vs-measured coastal check say whether PISCES itself tracks them.
- **Physics added downstream helps eDNA 4-5x more than N1**: +0.020 to +0.032 on every split, in 77-80 % of
  cells, both markers. It does not help SFER (siteout -0.022 [-0.047, -0.001], PO4 siteout -0.095).
  So P has a concrete bar: it must beat A + physics/all on eDNA, not just A.
- **Against the location-and-season baseline**: A and N1 beat it by ~+0.29 to +0.30 on new stations and
  blocks (100 % of cells) and tie with it on held-out years and random folds, where the baseline knows
  the station (as in the stage-1 pressure tests). Fish: A +0.051 [+0.022, +0.081].
- The higher effective rank of N1 (185 vs 126) did not turn into better probes.
- Not computed yet: the >= 75 % of held-out cruises criterion (needs a per-cruise breakdown; builds next).

### Residual-phosphate test (L5c, job 119154, eval stage2_n1_resid, 2026-12-09)
Question: does adding PISCES phosphate (at the sample, `pisces/po4`) to a run's E1 still improve the probes?
If the nutrient head had put phosphate information into E1, the gain should be smaller for N1 than for A.
8,406 samples with PISCES (of 10,725); same embeddings as stage2_n1. Values: per cell median test R^2
(eDNA with sequencing covariates); 95 % intervals resample whole test years.

**All windows (causal, retro, retro1, retro3), `scripts/residual_phosphate.py --runs v3_A_s1 v3_N1`:**

| Split | Set | Gain for A | Gain for N1 | Gain N1 - gain A (share of cells smaller) |
|---|---|---|---|---|
| rotate | eDNA (140 cells) | +0.0003 [-0.0037, +0.0040] (> 0 in 62 %) | +0.0011 [-0.0002, +0.0027] (63 %) | +0.0008 [-0.0024, +0.0046] (54 %) |
| rotate | fish CRCP (16) | -0.0013 [-0.0032, -0.0001] (44 %) | -0.0005 [-0.0057, +0.0038] (75 %) | +0.0009 [-0.0025, +0.0043] (44 %) |
| rotate | fish MaxN (14) | +0.0000 [-0.0011, +0.0007] (86 %) | +0.0013 [+0.0003, +0.0028] (86 %) | +0.0013 [+0.0002, +0.0027] (29 %) |
| rotate | SFER (128) | +0.0004 [-0.0011, +0.0019] (50 %) | +0.0005 [-0.0003, +0.0014] (51 %) | +0.0000 [-0.0013, +0.0012] (52 %) |
| siteout | eDNA (140) | +0.0049 [+0.0025, +0.0073] (64 %) | +0.0044 [+0.0017, +0.0072] (80 %) | -0.0005 [-0.0020, +0.0008] (45 %) |
| siteout | SFER (128) | -0.0066 [-0.0170, +0.0012] (52 %) | -0.0003 [-0.0037, +0.0027] (51 %) | +0.0063 [+0.0003, +0.0138] (49 %) |
| blockout | eDNA (140) | +0.0035 [+0.0012, +0.0059] (66 %) | +0.0050 [+0.0022, +0.0076] (74 %) | +0.0014 [-0.0003, +0.0031] (54 %) |
| blockout | SFER (128) | -0.0019 [-0.0058, +0.0015] (55 %) | -0.0043 [-0.0093, +0.0004] (45 %) | -0.0024 [-0.0079, +0.0022] (59 %) |

**Causal window only (`scripts/stage2_compare.py`), E1 + PISCES PO4 minus E1:**

| Set | Split | A: E1 | A: + PO4 | A gain | N1: E1 | N1: + PO4 | N1 gain |
|---|---|---|---|---|---|---|---|
| eDNA (70 cells) | rotate | 0.334 | 0.336 | +0.002 [+0.000, +0.004] | 0.339 | 0.341 | +0.002 [-0.002, +0.006] |
| eDNA | randfold | 0.324 | 0.328 | +0.004 [+0.001, +0.009] | 0.333 | 0.335 | +0.002 [-0.002, +0.006] |
| eDNA | siteout | 0.245 | 0.251 | +0.006 [+0.001, +0.011] | 0.259 | 0.264 | +0.004 [+0.001, +0.009] |
| eDNA | blockout | 0.223 | 0.226 | +0.004 [-0.001, +0.011] | 0.223 | 0.227 | +0.004 [+0.001, +0.007] |
| SFER (32) | rotate | 0.162 | 0.162 | +0.000 [-0.003, +0.002] | 0.171 | 0.171 | +0.000 [-0.001, +0.001] |
| SFER | siteout | 0.058 | 0.060 | +0.002 [-0.007, +0.011] | 0.032 | 0.033 | +0.001 [-0.008, +0.009] |
| SFER | blockout | 0.083 | 0.078 | -0.005 [-0.017, +0.005] | 0.078 | 0.072 | -0.006 [-0.018, +0.002] |
| SFER PO4 (8) | siteout | -0.399 | -0.394 | +0.005 [-0.011, +0.023] | -0.482 | -0.483 | -0.001 [-0.018, +0.011] |
| SFER NO3 (8) | siteout | -0.165 | -0.167 | -0.002 [-0.012, +0.008] | -0.212 | -0.211 | +0.002 [-0.005, +0.011] |

PISCES PO4 alone vs the location-and-season baseline (causal): eDNA rotate -0.014 vs 0.317, siteout
-0.041 vs -0.048; measured SFER PO4 siteout -0.180 vs -0.261, blockout -0.197 vs -0.259 (both below 0).

Reading:
- **The test cannot separate A and N1: PISCES phosphate adds almost nothing on top of either E1.** The largest
  gain is +0.006 R^2 (eDNA, held-out stations, A). N1's gain is not smaller than A's on any split (every
  interval of the difference includes 0 or favours N1 by <= 0.006).
- So there is no sign that N1 put phosphate information into E1, but there was also almost none left to put:
  A's E1 already carries what PISCES phosphate offers these targets, or PISCES phosphate carries little
  (consistent with the coastal check: PISCES does not track measured SFER phosphate on the shelf).
- Measured SFER phosphate stays unpredictable (R^2 < 0) with E1, E1 + PISCES PO4, and PISCES PO4 alone.
- With N1's small eDNA gains (+0.007 / +0.004), the readouts so far give N little to stand on. N3 (L5d)
  and the A seed spread decide it.

### N3 evaluation (L5d, eval stage2_n3 + stage2_n3_resid, 2026-12-10): N3 is no better than N1, worse at long windows

v3_A_s1, v3_N1 and v3_N3 re-embedded in one job; the residual test uses the same embeddings. CSVs:
`eval_results/stage2_n3_reside/` (main evaluation; `stage2_compare.csv` = causal pairs below,
`stage2_compare_retro.csv` = retro / retro1 / retro3 / seasonal) and `eval_results/stage2_n3_reside/residual/`
(residual test). Consistency check: every A and N1 cell (A - N1, A + physics, A - site_season) reproduces
stage2_n1 to the third decimal, so the re-embedding is deterministic and the N3 numbers are directly comparable.
Same protocol as the N1 section: cell = dataset x family x test year (x split), family median test R^2, eDNA with
sequencing covariates, 95 % intervals resample whole test years. N3 = nutrient weight 0.4349 (three times N1's 0.1470;
same head); training record in "Training records".

**N3 - A, E1, causal:**

| Set | Split | Cells | v3_N3/e1 | v3_A_s1/e1 | Difference | 95 % (years) | Share a > b |
|---|---|---|---|---|---|---|---|
| edna | rotate | 70 | 0.321 | 0.327 | -0.006 | [-0.008, -0.002] | 40% |
| edna | randfold | 70 | 0.316 | 0.318 | -0.002 | [-0.012, +0.006] | 50% |
| edna | siteout | 70 | 0.259 | 0.252 | +0.007 | [+0.000, +0.014] | 54% |
| edna | blockout | 70 | 0.234 | 0.243 | -0.009 | [-0.019, +0.001] | 40% |
| edna_16S | rotate | 35 | 0.380 | 0.383 | -0.004 | [-0.012, +0.005] | 49% |
| edna_16S | randfold | 35 | 0.373 | 0.379 | -0.006 | [-0.017, +0.007] | 49% |
| edna_16S | siteout | 35 | 0.302 | 0.300 | +0.001 | [-0.010, +0.012] | 46% |
| edna_16S | blockout | 35 | 0.277 | 0.286 | -0.009 | [-0.029, +0.008] | 34% |
| edna_18S | rotate | 35 | 0.263 | 0.271 | -0.008 | [-0.015, -0.003] | 31% |
| edna_18S | randfold | 35 | 0.258 | 0.258 | +0.001 | [-0.007, +0.007] | 51% |
| edna_18S | siteout | 35 | 0.217 | 0.204 | +0.013 | [+0.004, +0.019] | 63% |
| edna_18S | blockout | 35 | 0.192 | 0.200 | -0.008 | [-0.015, -0.002] | 46% |
| fish | rotate | 11 | 0.044 | 0.037 | +0.007 | [-0.001, +0.014] | 64% |
| fish_crcp | rotate | 4 | -0.039 | -0.046 | +0.007 | [-0.010, +0.024] | 50% |
| fish_maxn | rotate | 7 | 0.091 | 0.084 | +0.007 | [-0.003, +0.016] | 71% |
| sfer | rotate | 32 | 0.241 | 0.238 | +0.003 | [-0.009, +0.013] | 47% |
| sfer | randfold | 32 | 0.241 | 0.236 | +0.005 | [-0.005, +0.013] | 56% |
| sfer | siteout | 32 | 0.142 | 0.140 | +0.002 | [-0.026, +0.029] | 59% |
| sfer | blockout | 32 | 0.185 | 0.191 | -0.005 | [-0.019, +0.006] | 38% |
| sfer:po4 | rotate | 8 | -0.037 | -0.035 | -0.002 | [-0.025, +0.024] | 38% |
| sfer:po4 | randfold | 8 | -0.032 | -0.031 | -0.001 | [-0.023, +0.022] | 50% |
| sfer:po4 | siteout | 8 | -0.239 | -0.231 | -0.007 | [-0.112, +0.086] | 62% |
| sfer:po4 | blockout | 8 | -0.129 | -0.090 | -0.039 | [-0.068, -0.012] | 12% |
| sfer:no3 | rotate | 8 | -0.080 | -0.071 | -0.009 | [-0.036, +0.011] | 62% |
| sfer:no3 | randfold | 8 | -0.077 | -0.077 | +0.000 | [-0.014, +0.014] | 62% |
| sfer:no3 | siteout | 8 | -0.174 | -0.166 | -0.008 | [-0.040, +0.031] | 50% |
| sfer:no3 | blockout | 8 | -0.121 | -0.114 | -0.007 | [-0.029, +0.016] | 50% |

**N3 - N1, E1, causal:**

| Set | Split | Cells | v3_N3/e1 | v3_N1/e1 | Difference | 95 % (years) | Share a > b |
|---|---|---|---|---|---|---|---|
| edna | rotate | 70 | 0.321 | 0.328 | -0.007 | [-0.012, -0.001] | 39% |
| edna | randfold | 70 | 0.316 | 0.318 | -0.003 | [-0.014, +0.008] | 49% |
| edna | siteout | 70 | 0.259 | 0.259 | +0.000 | [-0.006, +0.008] | 51% |
| edna | blockout | 70 | 0.234 | 0.247 | -0.013 | [-0.021, -0.005] | 30% |
| edna_16S | blockout | 35 | 0.277 | 0.289 | -0.012 | [-0.024, +0.000] | 37% |
| edna_18S | rotate | 35 | 0.263 | 0.273 | -0.011 | [-0.020, -0.002] | 26% |
| edna_18S | blockout | 35 | 0.192 | 0.205 | -0.014 | [-0.022, -0.005] | 23% |
| fish | rotate | 11 | 0.044 | 0.033 | +0.011 | [+0.001, +0.021] | 73% |
| fish_crcp | rotate | 4 | -0.039 | -0.063 | +0.024 | [+0.006, +0.042] | 75% |
| sfer | rotate | 32 | 0.241 | 0.242 | -0.001 | [-0.006, +0.005] | 41% |
| sfer | siteout | 32 | 0.142 | 0.149 | -0.007 | [-0.019, +0.003] | 41% |
| sfer | blockout | 32 | 0.185 | 0.189 | -0.004 | [-0.011, +0.003] | 41% |
| sfer:po4 | blockout | 8 | -0.129 | -0.094 | -0.034 | [-0.059, -0.011] | 12% |
| sfer:no3 | siteout | 8 | -0.174 | -0.146 | -0.028 | [-0.079, +0.020] | 38% |

**N3 - A, E3 (encoder output before pooling), causal, eDNA:** rotate -0.001 [-0.005, +0.003], randfold +0.000
[-0.005, +0.005], siteout +0.007 [-0.001, +0.014], blockout -0.011 [-0.017, -0.003] (16S blockout -0.019
[-0.030, -0.009]; 18S siteout +0.015 [+0.005, +0.022]). Fish +0.010 [-0.001, +0.019]; SFER within +-0.006;
SFER NO3 siteout +0.029 [+0.003, +0.056] (R^2 still -0.137).

**N3 - A and N3 - N1, E1, longer windows (eDNA; `stage2_compare_retro.csv`):**

| Window | Split | N3 | A | N3 - A | N1 | N3 - N1 |
|---|---|---|---|---|---|---|
| retro | rotate | 0.318 | 0.327 | -0.009 [-0.022, -0.001] | 0.333 | -0.016 [-0.018, -0.013] |
| retro | randfold | 0.315 | 0.321 | -0.006 [-0.017, +0.004] | 0.329 | -0.014 [-0.021, -0.008] |
| retro | siteout | 0.257 | 0.253 | +0.004 [-0.004, +0.011] | 0.257 | -0.000 [-0.008, +0.010] |
| retro | blockout | 0.226 | 0.237 | -0.011 [-0.015, -0.008] | 0.245 | -0.019 [-0.028, -0.008] |
| retro1 | rotate | 0.296 | 0.301 | -0.006 [-0.021, +0.007] | 0.300 | -0.005 [-0.015, +0.005] |
| retro1 | randfold | 0.286 | 0.289 | -0.003 [-0.019, +0.011] | 0.287 | -0.001 [-0.018, +0.012] |
| retro1 | siteout | 0.233 | 0.238 | -0.006 [-0.017, +0.005] | 0.229 | +0.003 [-0.013, +0.013] |
| retro1 | blockout | 0.216 | 0.220 | -0.004 [-0.012, +0.008] | 0.222 | -0.006 [-0.014, +0.002] |
| retro3 | rotate | 0.264 | 0.302 | -0.037 [-0.078, -0.013] | 0.304 | -0.039 [-0.081, -0.014] |
| retro3 | randfold | 0.245 | 0.292 | -0.047 [-0.087, -0.021] | 0.289 | -0.044 [-0.083, -0.019] |
| retro3 | siteout | 0.183 | 0.227 | -0.044 [-0.095, -0.012] | 0.219 | -0.036 [-0.082, -0.001] |
| retro3 | blockout | 0.154 | 0.211 | -0.056 [-0.099, -0.027] | 0.205 | -0.051 [-0.093, -0.022] |

Other sets, longer windows: SFER N3 - A within [-0.014, +0.009] in every window and split; fish seasonal
N3 - A +0.033 [+0.006, +0.060] (N3 - N1 +0.008 [-0.006, +0.024]); fish retro N3 - A +0.001.

**N3 - location-and-season baseline, causal:** eDNA siteout +0.292 [+0.271, +0.312], blockout +0.293 [+0.279,
+0.303], rotate -0.016 [-0.045, +0.008], randfold +0.000; fish +0.058 [+0.026, +0.089]; SFER blockout +0.336
[+0.299, +0.373]. (A: +0.285 / +0.302; N1: +0.292 / +0.306.)

**Residual-phosphate test with N3 (all windows causal, retro, retro1, retro3; `scripts/residual_phosphate.py
--runs v3_A_s1 v3_N1 v3_N3`).** A and N1 rows are identical to the L5c table; N3:

| Split | Set | Gain for N3 | Gain N3 - gain A (share of cells smaller) |
|---|---|---|---|
| rotate | eDNA (140 cells) | +0.0030 [-0.0006, +0.0056] (> 0 in 74 %) | +0.0027 [+0.0005, +0.0054] (43 %) |
| rotate | fish CRCP (16) | -0.0000 [-0.0006, +0.0007] (50 %) | +0.0013 [+0.0000, +0.0032] (38 %) |
| rotate | fish MaxN (14) | +0.0002 [-0.0002, +0.0007] (71 %) | +0.0002 [-0.0006, +0.0012] (50 %) |
| rotate | SFER (128) | +0.0007 [-0.0007, +0.0017] (55 %) | +0.0002 [-0.0006, +0.0010] (58 %) |
| siteout | eDNA (140) | +0.0049 [+0.0022, +0.0082] (74 %) | -0.0000 [-0.0031, +0.0024] (46 %) |
| siteout | SFER (128) | -0.0009 [-0.0040, +0.0017] (52 %) | +0.0057 [+0.0000, +0.0147] (51 %) |
| blockout | eDNA (140) | +0.0050 [+0.0013, +0.0087] (63 %) | +0.0014 [-0.0004, +0.0031] (53 %) |
| blockout | SFER (128) | -0.0022 [-0.0037, -0.0007] (43 %) | -0.0003 [-0.0032, +0.0026] (57 %) |

Reading:
- **A stronger nutrient head does not help and starts to hurt.** N3 - A on eDNA, causal: -0.006 to +0.007,
  with held-out blocks -0.009 [-0.019, +0.001]; N3 is below N1 on blocks (-0.013 [-0.021, -0.005]) and held-out
  years (-0.007). So N1's small gains (+0.007 / +0.004) do not grow with the weight; they shrink or reverse.
- **The 3-year window degrades clearly**: eDNA N3 - A -0.037 to -0.056 on every split (intervals exclude 0,
  A ahead in 71-80 % of cells), while N1 at retro3 is level with A. The heavier head appears to cost E1 the
  long-history information A keeps; at causal / retro the cost is small.
- Measured SFER nutrients stay unpredictable (PO4 / NO3 R^2 < 0); N3 is worse than A on SFER PO4 blockout
  (-0.039 [-0.068, -0.012]).
- Fish is the only set that leans towards N3 (+0.007 causal, +0.033 seasonal; 11 cells, 2 families).
- Residual test: N3's gain from PISCES PO4 is never smaller than A's (eDNA siteout difference -0.0000), so
  even with the larger weight there is no sign of nutrient information in E1.
- This closes N: N1 ~ A, N3 <= N1, retro3 worse; consistent with the decision of 2026-12-09 (N dropped).

### P evaluation (L5e, jobs 120053 / 120054, eval stage2_p, 2026-12-12): physics inside the encoder does not beat physics added downstream, and costs SFER

v3_A_s1 and v3_P (checkpoint at step 29,519; learning rate at the cosine floor). `v3_P/e1` = P with physics in
its context; `v3_P/e1@nophys` = the same P with physics left out; `+physics/all` = the downstream physics
features (sample-day and 30-day means of the 13 variables + 30-day max MLD) joined to E1. A's cells reproduce
stage2_n1 exactly. CSVs: `eval_results/stage2_p/` (`stage2_compare.csv` causal, `stage2_compare_retro.csv`
retro / retro1 / retro3 / seasonal). Same protocol as the N sections (family median R^2 per dataset x family x
test year (x split), eDNA with sequencing covariates, 95 % intervals resample test years). No A seed spread
(v3_A_s2 cancelled), so the decision rule's noise floor is not measured.

**Causal window (the primary test):**

| Set | Split | P | A | A + phys | P - A | P - (A + phys) | P@nophys - A | (P + phys) - P |
|---|---|---|---|---|---|---|---|---|
| eDNA (70 cells) | rotate | 0.322 | 0.327 | 0.347 | -0.005 [-0.012, +0.003] | -0.024 [-0.036, -0.011] | -0.015 [-0.021, -0.009] | +0.010 [+0.005, +0.015] |
| eDNA | randfold | 0.317 | 0.318 | 0.339 | -0.001 [-0.008, +0.006] | -0.022 [-0.033, -0.011] | -0.014 [-0.021, -0.006] | +0.009 [+0.002, +0.015] |
| eDNA | siteout | 0.253 | 0.252 | 0.285 | +0.000 [-0.008, +0.007] | -0.032 [-0.048, -0.016] | -0.003 [-0.009, +0.003] | +0.018 [+0.014, +0.023] |
| eDNA | blockout | 0.250 | 0.243 | 0.271 | +0.006 [-0.000, +0.012] | -0.022 [-0.029, -0.014] | -0.001 [-0.007, +0.005] | +0.005 [-0.004, +0.013] |
| fish (11) | rotate | 0.031 | 0.037 | 0.034 | -0.006 [-0.018, +0.005] | -0.003 [-0.019, +0.011] | -0.018 [-0.037, -0.004] | -0.006 [-0.015, +0.002] |
| SFER (32) | rotate | 0.218 | 0.238 | 0.242 | -0.020 [-0.028, -0.012] | -0.024 [-0.032, -0.016] | -0.006 [-0.019, +0.004] | +0.002 [-0.003, +0.005] |
| SFER | randfold | 0.214 | 0.236 | 0.240 | -0.022 [-0.027, -0.016] | -0.026 [-0.034, -0.016] | -0.009 [-0.030, +0.004] | +0.003 [-0.000, +0.008] |
| SFER | siteout | 0.052 | 0.140 | 0.117 | -0.087 [-0.127, -0.046] | -0.065 [-0.093, -0.036] | -0.012 [-0.039, +0.017] | -0.001 [-0.028, +0.026] |
| SFER | blockout | 0.092 | 0.191 | 0.188 | -0.099 [-0.144, -0.055] | -0.096 [-0.149, -0.050] | -0.034 [-0.056, -0.013] | +0.012 [-0.004, +0.030] |

SFER by variable, P - A, causal (rotate / randfold / siteout / blockout): Chl -0.024 / -0.026 / -0.020 / -0.041;
Si -0.009 / -0.005 / -0.035 / -0.017; PO4 -0.044 / -0.047 / -0.138 / -0.239; NO3 -0.005 / -0.010 / -0.157 / -0.099
(PO4 / NO3 R^2 < 0 for every set; P's are the most negative, e.g. PO4 blockout -0.329 vs A -0.090).
P - site_season, causal: eDNA siteout +0.285 [+0.273, +0.295], blockout +0.308 [+0.293, +0.321]; SFER siteout
+0.143 [+0.042, +0.239], blockout +0.242 [+0.167, +0.315] (A: +0.231 / +0.342).
E3 (before pooling), P - A causal: eDNA siteout +0.013 [+0.004, +0.022], blockout +0.009 [+0.003, +0.016],
rotate +0.007, randfold +0.007; SFER -0.018 to -0.060.
(P + phys) - (A + phys), causal: eDNA -0.014 to -0.017 on every split; SFER -0.022 to -0.084.

**Longer windows, eDNA (70 cells each):**

| Window | Split | P | A | A + phys | P - A | P - (A + phys) | P@nophys - A | (P + phys) - P |
|---|---|---|---|---|---|---|---|---|
| retro | rotate | 0.336 | 0.327 | 0.346 | +0.010 [+0.003, +0.017] | -0.010 [-0.021, +0.003] | -0.006 [-0.011, -0.001] | +0.005 [+0.002, +0.008] |
| retro | randfold | 0.331 | 0.321 | 0.342 | +0.010 [+0.005, +0.016] | -0.010 [-0.017, -0.001] | -0.009 [-0.014, -0.005] | +0.009 [+0.006, +0.012] |
| retro | siteout | 0.265 | 0.253 | 0.281 | +0.012 [+0.004, +0.020] | -0.015 [-0.030, -0.001] | -0.002 [-0.007, +0.003] | +0.017 [+0.011, +0.027] |
| retro | blockout | 0.255 | 0.237 | 0.262 | +0.018 [+0.009, +0.027] | -0.007 [-0.017, +0.004] | +0.006 [+0.000, +0.016] | +0.009 [+0.003, +0.013] |
| retro1 | rotate | 0.325 | 0.301 | 0.342 | +0.023 [+0.018, +0.030] | -0.017 [-0.026, -0.009] | -0.002 [-0.010, +0.010] | +0.015 [+0.011, +0.020] |
| retro1 | randfold | 0.311 | 0.289 | 0.326 | +0.021 [+0.019, +0.024] | -0.016 [-0.024, -0.008] | +0.003 [-0.004, +0.011] | +0.013 [+0.007, +0.019] |
| retro1 | siteout | 0.265 | 0.238 | 0.276 | +0.027 [+0.013, +0.040] | -0.010 [-0.022, +0.002] | +0.010 [+0.004, +0.017] | +0.008 [-0.004, +0.016] |
| retro1 | blockout | 0.254 | 0.220 | 0.252 | +0.033 [+0.022, +0.045] | +0.002 [-0.016, +0.018] | +0.013 [+0.010, +0.016] | +0.006 [-0.001, +0.011] |
| retro3 | rotate | 0.331 | 0.302 | 0.320 | +0.029 [+0.013, +0.048] | +0.010 [-0.007, +0.033] | +0.004 [-0.008, +0.015] | +0.007 [+0.003, +0.012] |
| retro3 | randfold | 0.318 | 0.292 | 0.314 | +0.025 [+0.015, +0.036] | +0.004 [-0.010, +0.017] | +0.004 [-0.003, +0.013] | +0.006 [+0.003, +0.008] |
| retro3 | siteout | 0.253 | 0.227 | 0.250 | +0.026 [+0.016, +0.043] | +0.003 [-0.020, +0.027] | +0.005 [-0.009, +0.015] | +0.008 [-0.002, +0.018] |
| retro3 | blockout | 0.235 | 0.211 | 0.233 | +0.024 [+0.012, +0.038] | +0.002 [-0.008, +0.012] | +0.011 [-0.008, +0.036] | +0.002 [-0.003, +0.007] |

SFER, longer windows, P - A: retro -0.018 to -0.121 (siteout -0.121 [-0.165, -0.073]); retro1 -0.015 to -0.101;
retro3 -0.011 to -0.121; P - (A + phys) -0.011 to -0.104 throughout. P@nophys - A on SFER: -0.017 to +0.004
(except causal blockout -0.034). Fish: P - A retro -0.012, seasonal +0.007 [-0.045, +0.060].

Reading:
- **P fails the fixed decision rule on the primary test**: causal eDNA P - A siteout +0.000, blockout +0.006
  [-0.000, +0.012]; no seed spread is needed to see that this does not clear it.
- **Physics inside the encoder never beats physics added downstream to A** for eDNA: P - (A + phys) -0.022 to
  -0.032 causal, -0.007 to -0.017 at retro / retro1, a tie at retro3 (+0.002 to +0.010, intervals include 0).
  And P still gains from the downstream features (+0.005 to +0.018), so it does not use all the physics a
  ridge on the sample-day / 30-day values gets.
- **P's own gain over A grows with the window**: eDNA ~0 causal, +0.010 to +0.018 retro, +0.021 to +0.033
  retro1, +0.024 to +0.029 retro3. Physics context helps most when the encoder sees a long history, but
  A + downstream physics gets the same at every window.
- **P costs SFER clearly**: -0.020 on held-out years and random folds, -0.087 / -0.099 on held-out stations /
  blocks (causal), in every window; Chl too (-0.020 to -0.041). Without physics at evaluation (P@nophys) the
  loss mostly goes away (SFER -0.006 to -0.034 causal), so the physics input itself drives it. A + downstream
  physics also lost a little on SFER siteout (-0.022). Likely cause (not tested): the SFER stations are
  nearshore shelf sites where 9.6 km physics cells (GLORYS / altimetry / winds) are least accurate, and P
  builds those fields into E1 where the ridge cannot ignore them.
- **Modality dropout worked**: without physics P's E1 is about A's (eDNA -0.015 to +0.013), so a P encoder
  would still work where physics is missing.
- E1's effective rank is lower for P (93.8 vs 122.9); whether that relates to the SFER cost is not tested.
- Implication for the design (your decision): an optical-only encoder plus physics (incl. temperature)
  added at the probe matches or beats physics in pretraining for eDNA, does less harm to SFER, and is simpler.
  Temperature "in every model" can be met that way. For Bio-GO-SHIP (J4 / J5c), the same downstream physics
  features on the corridor samples would test whether temperature closes the gap to Granite.

### J5 (Florida + Bio-GO-SHIP corridors, share 0.5) evaluation (E1 jobs 120283 / 120284, E2 job 120285, 2026-12-14): corridor training doubles the Bio-GO-SHIP skill at a small Florida 18S cost; still below Granite and temperature

One seed each (j5_A_s1 vs v3_A_s1, both arm A, 30,000 steps, no physics). CSVs in
`eval_results/biogoship_j5/` (paired, split, extended) and `eval_results/stage2_j5/` (probes, robust,
`stage2_compare.csv`).

**Bio-GO-SHIP, paired (R71 bundle; % of non-technical variance; causal 1,162 tiles, retro 1,160; B / De
1,116).** Checks on all 1,215 tiles reproduce the Granite project exactly: Granite 16.86 / C 51.87;
temperature alone 11.17 / 47.51 (B 8.07 and De 19.94 vs 8.13 / 20.02, within the bundle tolerance);
Granite + T 16.60 / 51.22.

| set (causal) | all KOs | C | D | A | Dp | B | De |
|---|---|---|---|---|---|---|---|
| Granite | 13.99 | 44.16 | 11.63 | 10.70 | 13.17 | 9.55 | 18.08 |
| Granite + T | 13.80 | 43.07 | 11.38 | 10.77 | 13.18 | 9.44 | 18.13 |
| temperature alone | 8.06 | 39.07 | 3.79 | 4.20 | 4.07 | 7.30 | 18.57 |
| raw | 5.19 | 15.26 | 6.05 | 2.83 | 4.57 | 3.86 | 8.79 |
| raw + T | 12.34 | 39.39 | 9.91 | 8.23 | 10.71 | 8.90 | 20.35 |
| v3 E1 | 5.13 | 11.63 | 4.19 | 3.41 | 3.26 | 4.05 | 11.09 |
| v3 E1 (pcs 0) | 6.40 | 16.96 | 5.36 | 3.51 | 3.47 | 5.28 | 12.64 |
| v3 E1 + T | 9.64 | 34.30 | 6.26 | 6.41 | 6.04 | 7.46 | 19.20 |
| **j5 E1** | **7.82** | **27.15** | 6.58 | 4.28 | 4.25 | 5.64 | 15.75 |
| j5 E3 | 8.62 | 25.10 | 7.42 | 5.23 | 5.39 | 5.77 | 15.96 |
| j5 E1 (pcs 0) | 9.35 | 29.58 | 8.24 | 5.52 | 5.93 | 7.23 | 17.57 |
| j5 E1 + T | 11.66 | 39.56 | 8.47 | 8.19 | 9.40 | 7.62 | 19.69 |

Retro window: Granite 14.51 / C 45.19; v3 E1 7.06 / 21.94; j5 E1 8.08 / 27.82 (pcs 0 10.15 / 29.06);
v3 E1 + T 12.37 / 40.91; j5 E1 + T 13.00 / 39.86; raw + T 11.24 / 38.49; temperature 8.60 / 40.15.
Extended set (causal 1,628 tiles): j5 E1 9.51 / C 29.45 (E3 9.82 / 29.82) vs v3 7.71 / 21.72, raw 3.58 /
13.34. All-KO count ahead of Granite by >= 0.1 R^2 and in >= 9 cruises (retro; 3,933 KOs): raw 12, v3 20,
j5 44, j5 pcs 0 97, temperature 43, v3 + T 59, j5 + T 71.

- Training on the corridors raises the Florida-trained encoder's Bio-GO-SHIP skill by half (all KOs 5.13
  -> 7.82) and more than doubles C (11.63 -> 27.15); j5 now clearly beats raw reflectance (5.19 / 15.26).
- It is still well below Granite (13.99 / 44.16), and below temperature alone on C (39.07). With in-situ
  temperature added at the probe, j5 (11.66 / 39.56) is below raw + T (12.34 / 39.39 on C) on all KOs:
  much of j5's gain over v3 is temperature-like information that a thermometer gives directly.
- E3 and pcs 0 help j5 a little (all KOs 8.62 / 9.35), as for v3.

**Seen vs unseen places (`biogoship_split.csv`; J5 geographic labels of each benchmark tile; causal,
% explained within each group).** Labels: train 700 tiles (in J5's training blocks), geo_test 248
(held-out blocks, never trained on), buffer 229, none 38 (outside the corridors).

| set (causal) | all KOs train | geo_test | buffer | C train | geo_test | buffer |
|---|---|---|---|---|---|---|
| Granite | 13.98 | 15.53 | 12.33 | 40.02 | 53.13 | 47.50 |
| temperature | 8.66 | 8.58 | 5.56 | 39.54 | 43.38 | 31.49 |
| raw | 5.41 | 4.24 | 5.55 | 14.17 | 16.89 | 17.16 |
| v3 E1 | 5.31 | 5.47 | 4.17 | 11.69 | 16.48 | 4.84 |
| j5 E1 | 7.29 | 9.55 | 7.61 | 24.96 | 35.73 | 23.79 |
| j5 E1 + T | 11.21 | 14.55 | 9.89 | 36.37 | 52.25 | 34.39 |

- j5's gain holds on the held-out blocks (geo_test all KOs 9.55 vs v3 5.47; C 35.73 vs 16.48), so it is not
  memorisation of the training tiles. geo_test is easier for every set (Granite 15.53 vs 13.98 on train);
  relative to Granite j5 reaches 52 % on train and 61 % on geo_test.
- Era (2018 on 1,019-1,097 tiles vs pre-2018 92-118, P18 and I09N): j5 E1 2018 on 8.13 / C 26.78, pre-2018
  5.90 / 32.37; v3 fails before 2018 (1.68 / C -22.20). Pre-2018 has few tiles; read as indicative.

**Florida: what the corridors cost (eval stage2_j5; `scripts/stage2_compare.py`, 95 % intervals resample
test years; eDNA 70 cells, SFER 32 per split and window).** j5 E1 - v3 E1:

| window | rotate | randfold | siteout | blockout |
|---|---|---|---|---|
| eDNA causal | -0.013 [-0.018, -0.010] | -0.009 [-0.016, -0.002] | -0.006 [-0.012, -0.001] | -0.003 [-0.009, +0.003] |
| eDNA retro | -0.011 [-0.022, -0.002] | -0.008 [-0.016, -0.003] | -0.008 [-0.019, +0.002] | -0.001 [-0.008, +0.005] |
| eDNA retro1 | -0.017 [-0.022, -0.011] | -0.015 [-0.022, -0.009] | -0.015 [-0.025, -0.002] | -0.011 [-0.017, -0.004] |
| eDNA retro3 | -0.021 [-0.045, -0.004] | -0.024 [-0.063, -0.001] | -0.022 [-0.030, -0.012] | -0.025 [-0.036, -0.012] |
| SFER causal | -0.013 [-0.031, +0.002] | -0.015 [-0.036, +0.001] | +0.003 [-0.037, +0.041] | -0.022 [-0.041, -0.005] |
| SFER retro | +0.002 [-0.005, +0.009] | +0.003 [-0.005, +0.011] | +0.012 [-0.010, +0.036] | +0.001 [-0.009, +0.013] |

- The cost is in 18S (causal -0.013 to -0.021, every split below 0); 16S ties (causal -0.005 to +0.010;
  blockout +0.010 [+0.001, +0.021]). It grows at retro3 (eDNA -0.021 to -0.025). SFER mostly ties (Si
  siteout +0.059 [+0.021, +0.095] at retro).
- Physics added at the probe helps j5 as it helps v3: j5 + physics/all - j5 eDNA +0.024 to +0.042 on every
  split and window; SFER ~0 (siteout -0.017 to -0.038). j5 + physics - v3 + physics eDNA causal -0.006 to
  -0.011.
- j5 eDNA causal means: rotate 0.314, randfold 0.309, siteout 0.246, blockout 0.241 (+ physics 0.338 /
  0.333 / 0.274 / 0.264); j5 - site_season siteout +0.279 [+0.261, +0.298], blockout +0.299 [+0.283,
  +0.314]; rotate -0.023 [-0.056, +0.001] (station memorisation, as for A).
- Reading: J5 at share 0.5 buys a large Bio-GO-SHIP gain for a small, real Florida 18S cost
  (~0.01-0.02). T1 (natural share, Florida ~14.5 %) and T2 (corridors only) will show how the cost and gain
  move with the Florida share.

**Why E1 is below Granite on Bio-GO-SHIP: diagnosis (built 2026-12-14; D1 120395 ✅, D2 120396 ✅, D3 120397 running, D4 not run).**
Three candidate causes from your review: (1) temperature: Granite's input has an SST channel (OSTIA; its
embedding recovers SST, biogoship_granite_kegg FIGURES.md) and adding in-situ T to Granite changes nothing
(13.99 -> 13.80), while T closes ~60 % of the j5 - Granite gap (all KOs 7.82 -> 11.66 vs 13.99); (2) domain /
normalisation (v3 uses Florida input statistics; j5's are fitted on Florida + corridors); (3) the protocol's
32 PCs truncate a 512-dimension embedding (j5 pcs 0: 9.35). `--steps diagnose` scores Granite, raw, v3 and
j5 E1 (also pooled over 5 x 5 and 11 x 11 cells) at 32 PCs and pcs 0, alone, + in-situ T and + MUR SST.
First real number from the local test (C and De only, 1,202 tiles): Granite also gains from all dimensions,
C 51.93 -> 53.99, De 19.72 -> 21.36, so pcs 0 must be applied to both sides; in-situ T adds nothing to
Granite at pcs 0 either (C 53.98).

**Why is Bio-GO-SHIP so much worse than Florida? Tracker (2026-12-14).** G-fair settles that E1 beats Granite
in Florida under either protocol (+0.07 to +0.31), so the encoder is not broken; the question is what differs
on Bio-GO-SHIP. The sharpest clue: in Florida E1 is far above raw reflectance (G-fair 16S event date 0.63 vs
0.32), on Bio-GO-SHIP it is not (causal all KOs: j5 + T 11.66 vs raw + T 12.34). So on the open-ocean
corridors the encoder adds nothing beyond the reflectance it was given. Candidate causes, with the test for
each:

| # | Candidate cause | Test | Status |
|---|---|---|---|
| 1 | Granite's SST channel: Bio-GO-SHIP targets follow temperature (T alone 8.06, above j5 7.82) and our encoder is optical only | D3: + in-situ T and + MUR SST for every set; G-fair2 (Florida): + T for Granite and ours | ✅ D3 (2018+): MUR SST takes j5 from 7.48 to 10.98 (11 x 11: 11.43) vs Granite 12.77, and works as well as in-situ T; Granite gains nothing from T / SST. Main cause, with corridor training; G-fair2 ✅ (120422): T adds +0.01 to +0.04 to Granite and to ours alike, CatBoost or ridge; ours + T beats Granite + T by +0.08 to +0.23. Local test earlier (ridge, 1 repeat): in Florida T alone is weak (event date 16S 0.134, 18S 0.100) and adds little to Granite (16S 0.423 -> 0.445, 18S 0.374 -> 0.386; block +0.016 / +0.014, cruise +0.028 / +0.014). Temperature matters far less in Florida than on Bio-GO-SHIP, consistent with cause 5 |
| 2 | The protocol's 32 PCs truncate E1 | D3: pcs 0 for E1 and Granite | ✅ D3 (2018+): pcs 0 helps E1 alone (+1.5) and Granite (+0.2), but not once T / SST is added (one ridge penalty shrinks the spline columns): not the cause |
| 3 | Pooling scale: E1 3 x 3 cells (3.6 km) vs Granite 12.6 km | D3: e1r2 (5 x 5), e1r5 (11 x 11) | ✅ D3 (2018+): small help, 11 x 11 +0.45 with SST |
| 4 | Domain: encoder and input statistics fitted on Florida optics; clear open-ocean spectra sit in the tails | D4 (z-scores of Bio-GO-SHIP inputs under v3 and j5 statistics); T2 corridors-only model | D4 ✅: not in the tails but squeezed into a narrow band (below); T2 waiting for GPUs |
| 5 | Less optical signal to extract: open-ocean Rrs varies mostly with chlorophyll over a narrow range, while basin-scale community change follows temperature and nutrients that Rrs barely sees; Florida's coastal gradients (turbidity, CDOM, depth) are optically rich | If 1-4 leave E1 ~ raw while Granite + SST stays ahead, the residual is this; Granite + E1 concatenated in D3-style scoring would show whether E1 adds to SST | open |
| 6 | Hard test design: leave-one-cruise-out across basins on 1,215 tiles makes each held-out cruise an extrapolation | J5 split table (seen vs unseen places) | not the main cause: the gap is there on seen and unseen tiles alike (j5 reaches 52 % of Granite on train tiles, 61 % on geo_test) |
| 7 | Encoder concatenated with Granite: does Granite carry something E1 misses? | G-fair2 concat (Florida) | ✅ (120422): little. + Granite helps only on 12.6 km blocks (+0.005 to +0.029), ~0 across cruises / event dates, about the size of T's gain: Granite's extra over E1 looks like temperature. Bio-GO-SHIP version still open (D5 does not include it) |
| 8 | Optics x temperature interactions: Granite was pretrained on optics and SST jointly, so a colour can mean different things in warm and cold water; E1 + T in a ridge is additive and cannot form that | Bio-GO-SHIP: ridge with E1-PC x T interaction terms (cheap), CatBoost on [E1, T] for the summary targets (C, De); Florida: G-fair2 CatBoost rows already allow interactions | ✅ D5 (120428, all tiles): interactions help Granite (+0.7) but hurt E1 and raw (j5 + T x PC 10.46 vs + SST 11.82); test inside training = J5T. Local test with real Granite (C / De only, fake SST field): Granite + T x PC 52.78 / 20.22 vs Granite 51.93 / 19.72 |
| 9 | SST as a field, not a point: Granite sees SST over the 12.6 km tile (fronts, gradients); the probe gets one value | MUR over the tile: mean, standard deviation, mean gradient magnitude (scripts/biogoship_sst.py now writes sst_sd_c and sst_grad_c_per_km) | ✅ D5 (120428): no gain over plain SST (j5 11.62 vs 11.82); not the cause |
| 10 | Mixing and upwelling (the physical route to nutrient regime; N1's C gain hinted at it): MLD (sample day, 30-day max), wind speed / stress curl (Ekman pumping), SLA / ADT and geostrophic flow (eddies, fronts) | Florida: per-group ablation of the downstream physics already on disk (below); Bio-GO-SHIP: these fields at the corridor samples (needs a check of what the CMEMS / CCMP downloads cover outside Florida: CMEMS was subset to the pilot domain, so probably a new point extraction) | F1 ✅ (120429, Florida): SST +0.010 to +0.017, wind +0.005 to +0.008, sea level +0.009 on spatial splits, non-temperature drivers together +0.013 to +0.026 on held-out stations / blocks; MLD adds ~0 to E1 in Florida. On disk: CCMP global (102 GB, 2017-11 on); CMEMS sea level, currents and GLORYS MLD are Florida subsets, so Bio-GO-SHIP needs a point extraction (after F1) |
| 11 | Nutrient regime directly: an upper bound for what physics can proxy | Bio-GO-SHIP: GO-SHIP bottle nutrients by expocode (CCHDO, public) or a WOA monthly nutrient climatology at each sample | idea |
| 12 | Era / sensor: E1 loses to raw reflectance on the 2016 tiles (P18, I09N; MODIS + VIIRS era, no PACE, little OLCI), wins on 2018+ | D6: MODIS-only context (`--paces modis`), scored on all tiles and on 2018+ | ✅ D6 (120501-120503): supported. With MODIS only, E1's edge over raw reflectance disappears (2018+ causal, + SST: E1 7.78 vs raw 7.62, visible 10.98 vs 8.76), while raw loses less. E1 draws its open-ocean skill from OLCI / VIIRS contexts and handles MODIS-only contexts poorly; fix candidates: sensor dropout in training, more MODIS / VIIRS-only contexts |

**D4: where the inputs sit under each run's normalisation (scripts/input_zscores.py, 2026-12-14; causal
3 x 3 Rrs stored with the J5 embeddings: Bio-GO-SHIP 1,665 samples, Florida evaluation 9,991;
eval_results/biogoship_diag/input_zscores.csv).** Median z and spread (SD of z) per MODIS band:

| band (nm) | BGS median, v3 stats | BGS median, j5 | Florida median, v3 | Florida median, j5 | BGS SD, v3 | BGS SD, j5 | Florida SD, v3 | Florida SD, j5 |
|---|---|---|---|---|---|---|---|---|
| 412 | 0.21 | 0.20 | -0.39 | -0.21 | 1.05 | 0.70 | 1.25 | 0.83 |
| 443 | 0.05 | 0.19 | 0.01 | 0.15 | 0.86 | 0.67 | 1.21 | 0.94 |
| 469 | 0.17 | 0.40 | 0.51 | 0.72 | 0.65 | 0.62 | 1.19 | 1.13 |
| 488 | 0.26 | 0.58 | 0.96 | 1.34 | 0.47 | 0.51 | 1.17 | 1.27 |
| 531 | -0.03 | 0.35 | 1.38 | 2.21 | 0.28 | 0.37 | 1.25 | 1.64 |
| 547 | -0.19 | 0.15 | 1.54 | 2.47 | 0.28 | 0.38 | 1.34 | 1.81 |
| 555 | -0.29 | 0.02 | 1.61 | 2.58 | 0.30 | 0.41 | 1.40 | 1.89 |
| 645 | 0.07 | 0.26 | 1.26 | 1.62 | 0.36 | 0.41 | 1.17 | 1.33 |
| 667 | -0.05 | 0.04 | 0.69 | 0.86 | 0.44 | 0.49 | 1.21 | 1.34 |
| 678 | 0.12 | 0.18 | 0.77 | 0.89 | 0.40 | 0.49 | 1.15 | 1.27 |

Share |z| > 3: Bio-GO-SHIP 0.000-0.011 in every band under both statistics; Florida evaluation samples 0.03-0.22
(v3) and 0.01-0.45 (j5; 531-555 nm 0.38-0.45).

Reading:
- **Bio-GO-SHIP inputs are not out of range.** They sit at the centre of the normalised range (medians
  -0.3 to +0.6) with almost nothing beyond 3 SD, under either statistics. The normalisation is not
  clipping or saturating them, so cause 4 in its "tails" form is ruled out.
- **But their spread is small: SD 0.28-0.5 of a unit in the green and red bands (488-678 nm)**, against
  1.2-1.9 for the Florida evaluation samples. Clear-water spectra vary little in the bands that carry
  turbidity, CDOM and bottom signal, so the encoder sees only small input differences between open-ocean
  samples. This is the input-side version of cause 5 (less optical signal to extract) and fits E1 ~ raw there.
  Blue bands (412-443 nm, the chlorophyll signal) keep more spread (SD 0.7-1.05).
- **Florida evaluation samples sit well above the statistics' centre in the green** (median z +1.4 to +1.6
  under v3, +2.2 to +2.6 under j5): the statistics come from all training observations, mostly offshore
  water, while the eDNA stations are coastal and brighter. Under j5's statistics (fitted with the clear
  corridors) 38-45 % of Florida green values are beyond 3 SD, against 14-22 % under v3. **A possible cause
  of j5's small Florida cost**: the corridor-fitted statistics push coastal Florida spectra further into the
  tails. T3 (60k steps) tests the other explanation (fewer Florida steps); if T3 keeps the cost, the
  normalisation is the next suspect (for global training: statistics robust to the mix of water types).

**D3: diagnose on the 2018+ tiles (job 120397, 2026-12-15; eval_results/biogoship_diag/biogoship_diagnose_2018plus.csv).**
1,050 tiles (causal; 1,044 retro) with every set, in-situ T and MUR SST (MUR then started 2017-11; the
all-tile rerun is 120428). % of non-technical variance explained, causal:

| set | all KOs | C | De | A | B | D | Dp |
|---|---|---|---|---|---|---|---|
| temperature alone | 5.92 | 36.70 | 17.74 | 0.98 | 6.34 | 1.47 | 1.14 |
| MUR SST alone | 6.33 | 40.40 | 17.76 | 0.94 | 6.72 | 1.73 | 1.08 |
| Granite | 12.77 | 42.04 | 19.45 | 8.17 | 9.06 | 11.04 | 10.23 |
| Granite + SST | 12.74 | 43.17 | 19.59 | 7.86 | 9.08 | 10.79 | 10.14 |
| Granite pcs 0 | 12.96 | 45.77 | 19.89 | 7.67 | 9.54 | 10.94 | 10.00 |
| raw | 3.10 | 12.56 | 8.82 | 0.38 | 3.25 | 3.87 | 0.56 |
| raw + SST | 8.76 | 37.40 | 19.63 | 3.01 | 7.61 | 6.26 | 3.69 |
| v3 E1 | 4.79 | 14.65 | 12.23 | 2.17 | 4.44 | 3.93 | 1.50 |
| v3 E1 + SST | 8.52 | 38.71 | 19.55 | 3.29 | 7.14 | 5.04 | 2.85 |
| j5 E1 | 7.48 | 22.55 | 17.11 | 3.28 | 6.03 | 6.70 | 2.92 |
| j5 E1 + T | 10.70 | 37.24 | 19.74 | 5.86 | 7.08 | 7.96 | 6.80 |
| j5 E1 + SST | 10.98 | 39.78 | 19.69 | 6.12 | 7.25 | 8.10 | 7.37 |
| j5 E1 pcs 0 | 8.97 | 26.04 | 18.64 | 4.21 | 7.52 | 8.22 | 4.55 |
| j5 E1 pcs 0 + SST | 8.81 | 26.22 | 18.55 | 4.08 | 7.45 | 7.78 | 3.82 |
| j5 E1 5 x 5 + SST | 11.13 | 40.30 | 19.70 | 6.25 | 7.29 | 8.27 | 7.75 |
| j5 E1 11 x 11 | 8.01 | 24.08 | 17.48 | 3.55 | 6.18 | 7.20 | 3.44 |
| j5 E1 11 x 11 + T | 11.22 | 37.78 | 19.65 | 6.45 | 7.08 | 8.63 | 7.78 |
| j5 E1 11 x 11 + SST | 11.43 | 40.36 | 19.58 | 6.64 | 7.32 | 8.75 | 8.43 |
| j5 E1 11 x 11 pcs 0 | 9.34 | 27.93 | 19.01 | 4.40 | 7.67 | 8.46 | 4.92 |

Retro window, all KOs: Granite 12.75, j5 E1 + SST 10.77, j5 11 x 11 + SST 10.84, v3 E1 + SST 10.88 (v3 gains
much more from retro than j5: E1 alone 7.10 vs 4.79 causal). Full table in the CSV.

Reading (causal, 2018+ tiles):
- **The gap to Granite shrinks from 5.3 to 1.3 points of all KOs** with the probe-side fixes: j5 E1 7.48 ->
  + SST 10.98 -> 11 x 11 cells + SST 11.43, vs Granite 12.77 (90 % of Granite; j5 alone 59 %).
  C and De are at Granite's level (C 40.36 vs 42.04; De 19.58 vs 19.45). The remaining gap is in A, B, D, Dp
  (e.g. Dp 8.43 vs 10.23), the KO groups that temperature does not explain (T alone 1-2 %).
- **Satellite SST works as well as in-situ temperature, slightly better** (j5 + SST 10.98 vs + T 10.70; SST
  alone 6.33 vs T 5.92). The satellite-only model has what it needs. Granite gains nothing from T or SST:
  it already has SST.
- **Wider pooling helps a little**: 3 x 3 -> 11 x 11 cells +0.45 with SST (+0.53 alone); 5 x 5 halfway.
- **All dimensions (pcs 0) helps E1 alone (+1.5) but does not combine with T / SST** (j5 pcs 0 + SST 8.81 <
  32 PCs + SST 10.98). With 512 standardised columns and one ridge penalty, the ten temperature-spline
  columns are shrunk like the rest. So the protocol's 32 PCs are not what holds E1 back once T is in.
- **With SST on both sides, E1 is above raw** (j5 + SST 10.98 vs raw + SST 8.76; v3 8.52 ~ raw). On these
  tiles the encoder adds information beyond the reflectance, but only when trained on corridors.
- **Corridor training is the largest single gain**: v3 + SST 8.52 -> j5 + SST 10.98.

**D3 + D5 on all tiles (job 120428, 2026-12-16; eval_results/biogoship_diag/biogoship_diagnose.csv,
biogoship_diagnose2.csv).** MUR now covers every sample, so 1,162 tiles (causal; 1,160 retro), incl. the 118
tiles from 2016 (P18 64, I09N 54; the 2011-2014 cruises have no paired tiles). % of non-technical variance,
causal:

| set | all KOs | C | De | A | B | D | Dp |
|---|---|---|---|---|---|---|---|
| temperature alone | 8.06 | 39.07 | 18.57 | 4.20 | 7.30 | 3.79 | 4.07 |
| MUR SST alone | 8.56 | 42.08 | 18.42 | 4.31 | 7.70 | 4.14 | 4.27 |
| SST field alone (SST + box SD + gradient) | 8.10 | 41.02 | 18.01 | 4.00 | 7.40 | 3.77 | 3.85 |
| Granite | 13.99 | 44.16 | 18.08 | 10.70 | 9.55 | 11.63 | 13.17 |
| Granite + SST | 13.96 | 43.45 | 18.22 | 10.84 | 9.45 | 11.41 | 13.37 |
| Granite pcs 0 | 14.55 | 46.21 | 19.50 | 10.59 | 10.23 | 12.12 | 13.48 |
| Granite + T x PC | 14.70 | 43.79 | 18.84 | 11.79 | 10.04 | 12.50 | 14.73 |
| raw | 5.19 | 15.26 | 8.79 | 2.83 | 3.86 | 6.05 | 4.57 |
| raw + SST | 12.58 | 42.17 | 20.08 | 8.17 | 8.97 | 10.00 | 10.74 |
| v3 E1 + SST | 9.74 | 37.13 | 19.04 | 6.08 | 7.63 | 6.30 | 5.76 |
| j5 E1 | 7.82 | 27.15 | 15.75 | 4.28 | 5.64 | 6.58 | 4.25 |
| j5 E1 + SST | 11.82 | 41.58 | 19.58 | 8.21 | 7.82 | 8.48 | 9.71 |
| j5 E1 + SST field | 11.62 | 41.58 | 19.42 | 8.04 | 7.66 | 8.18 | 9.34 |
| j5 E1 + T x PC | 10.46 | 35.33 | 19.07 | 6.97 | 7.23 | 7.65 | 6.56 |
| j5 E1 11 x 11 + SST | 12.19 | 41.49 | 19.32 | 8.46 | 7.68 | 8.94 | 9.95 |
| j5 E1 11 x 11 pcs 0 + SST | 10.10 | 29.56 | 17.75 | 6.81 | 7.13 | 8.49 | 7.11 |

Reading:
- **On all tiles raw reflectance + SST (12.58) beats j5 E1 + SST (11.82) and even 11 x 11 + SST (12.19)**;
  on the 2018+ tiles it was the other way round (j5 + SST 10.98, 11 x 11 + SST 11.43 vs raw + SST 8.76).
  The 118 tiles from the two 2016 cruises (P18 eastern Pacific, I09N Indian Ocean) flip it: there E1 loses to
  the plain reflectance. **New lead: E1 is weak in 2016.** 2016 had MODIS-Aqua and VIIRS-SNPP but no PACE and
  little or no OLCI (OLCI-A data from mid / late 2016), while training and the 2018+ tiles are dominated by
  OLCI and VIIRS. Either the encoder handles MODIS / VIIRS-only contexts poorly in the open ocean, or the 2016
  corridor tiles differ (processing, QC). Test D6 (cluster_instructions.md): embed with MODIS-only context
  and score all tiles and 2018+ tiles.
- **The gap to Granite on all tiles: 1.8 points (12.19 vs 13.99, 87 %)**, from 6.2 for j5 alone.
- **SST field adds nothing beyond plain SST** (j5 + SST field 11.62 vs + SST 11.82; alone 8.10 vs 8.56).
  Tracker cause 9: not the cause.
- **Optics x T interactions in the ridge help Granite (+0.7: 14.70) but hurt ours and raw** (j5 10.46 vs
  11.82 with plain SST). Granite's leading PCs carry structure that interacts with temperature; ours do not,
  at least not linearly. Cause 8: the probe cannot add it for E1; J5T (trained with SST) is the test.
- **pcs 0 again fails with SST** (j5 11 x 11 pcs 0 + SST 10.10 vs 32 PCs 12.19).

**Physics added downstream in Florida, per assay (stage2_p robust_rotate.csv, causal, year rotation, mean of
family medians; computed 2026-12-14).** physics/all = the 13 variables (sample day + 30-day mean) + 30-day max
MLD; not yet split by variable group.

| | physics alone | E1 (v3_A_s1) | E1 + physics | gain | raw |
|---|---|---|---|---|---|
| 16S | 0.204 | 0.383 | 0.403 | +0.020 | 0.178 |
| 18S | 0.155 | 0.271 | 0.290 | +0.019 | 0.110 |

16S by family, gain: nmf_k10 +0.060, pc +0.057, taxon +0.017, nmf_k20 +0.011, nmf_k15 +0.006, phyto +0.001,
nmf_k5 -0.009. 18S: nmf_k5 +0.044, pc +0.034, nmf_k15 +0.020, nmf_k20 +0.015, phyto +0.014, nmf_k10 +0.010,
taxon 0.000. So downstream physics does help 16S a little (mostly NMF k10 and PCs); what did not help was
physics inside the encoder (P). Which variables carry the gain: F1 below.

**F1: which downstream physics carries the gain in Florida (job 120429, 2026-12-15; eval_results/physgroups/,
summary of gains in physgroups_gain.csv).** v3_A_s1 E1 + each driver group (sample-day and 30-day values),
causal, eDNA with sequencing covariates, mean over family x test year cells; 95 % interval resamples test
years. Gain over E1 (E1 alone: 16S 0.383, 18S 0.271, SFER 0.238):

| group | 16S rotate | 16S siteout | 16S blockout | 18S rotate | 18S siteout | 18S blockout | SFER rotate | SFER siteout |
|---|---|---|---|---|---|---|---|---|
| all physics | +0.020 [+0.013, +0.027] | +0.034 [+0.018, +0.049] | +0.036 [+0.026, +0.046] | +0.019 [+0.013, +0.026] | +0.031 [+0.017, +0.041] | +0.021 [+0.014, +0.027] | +0.004 | -0.022 [-0.047, -0.002] |
| SST | +0.011 [+0.005, +0.016] | +0.013 | +0.017 [+0.014, +0.021] | +0.012 [+0.005, +0.019] | +0.015 | +0.010 | -0.000 | -0.009 |
| wind | +0.007 [+0.003, +0.012] | +0.007 | +0.008 | +0.008 [+0.005, +0.012] | +0.008 | +0.005 | +0.006 | +0.006 |
| MLD | +0.001 | -0.001 | +0.000 | +0.002 | +0.000 | +0.001 | +0.001 | -0.001 |
| mix (MLD + wind) | +0.009 [+0.005, +0.013] | +0.008 | +0.009 | +0.009 | +0.009 | +0.007 | +0.005 | +0.006 |
| SSH (ADT, SLA, geostrophic) | +0.004 [-0.004, +0.012] | +0.009 [+0.002, +0.013] | +0.009 [+0.002, +0.014] | +0.004 | +0.009 [+0.001, +0.016] | +0.005 | -0.001 | -0.008 |
| currents | +0.001 | +0.004 | +0.003 | +0.003 | +0.009 [+0.007, +0.010] | -0.000 | +0.001 | +0.001 |
| precipitation | +0.001 | -0.000 | +0.004 | -0.000 | +0.000 | +0.001 | -0.001 | -0.002 |
| all non-temperature (dyn) | +0.008 [-0.003, +0.016] | +0.026 [+0.012, +0.038] | +0.022 [+0.016, +0.029] | +0.010 | +0.017 [+0.005, +0.029] | +0.013 [+0.005, +0.022] | +0.007 [+0.001, +0.012] | -0.008 |
| all but SST (nosst) | +0.010 | +0.022 [-0.000, +0.040] | +0.024 [+0.016, +0.033] | +0.009 | +0.017 [+0.005, +0.027] | +0.014 [+0.005, +0.022] | +0.006 | -0.009 |

Each group alone (no E1), rotate, 16S / 18S / SFER: all 0.204 / 0.155 / 0.139; MLD 0.081 / 0.058 / 0.099;
SSH 0.048 / 0.029 / 0.072; SST 0.039 / 0.020 / -0.036; wind 0.023 / 0.006 / -0.023; currents 0.012 / -0.005 /
-0.017; precipitation -0.045 / -0.034 / -0.054; mix 0.125 / 0.094 / 0.101; dyn 0.167 / 0.118 / 0.138.

Reading:
- **SST is the largest single add-on for eDNA** (+0.010 to +0.017), then wind (+0.005 to +0.008). Together
  the non-temperature drivers add as much as SST, and more on held-out stations and blocks (dyn +0.013 to
  +0.026): sea level (+0.009 on the spatial splits), wind and currents carry it. The groups roughly add up to
  "all physics" (+0.020 to +0.036), so temperature and the dynamical drivers carry different information.
- **MLD is the best single group alone but adds nothing to E1** (+0.000 to +0.002): E1 already holds what MLD
  carries in Florida (largely the seasonal cycle). Mixing via wind does add.
- **Precipitation and currents add ~0.** SFER gains from nothing, and all physics costs it on held-out
  stations (-0.022), as in the P section.
- For Bio-GO-SHIP: SST is in hand (MUR, all years); wind next (CCMP on disk from 2017-11, needs 2011-2017);
  sea level / geostrophic flow next (Copernicus, needs a point extraction). MLD may matter more in the open
  ocean, where it sets nutrient supply, than in Florida where E1 already has it.


Reading order once D3 and D4 are back: if pcs 0 + SST + wider pooling brings j5 to Granite, causes 1-3
explain it and the fix is an SST input (or downstream SST); if a gap remains and D4 shows Bio-GO-SHIP inputs in
the tails, cause 4 (T2 and global training address it); otherwise cause 5.

**Temperature in training (2026-12-15, your decision): J5T first, other physics later.** G-fair2 and D3 make
the case for T in the model. J5T = J5 with MUR SST (+ error) as its only physics input, queued after T1 and
ahead of T2 / T3 (cluster_instructions.md, J5T). Compare on Bio-GO-SHIP: J5T (with its SST) vs J5 + SST
downstream vs Granite; J5T without SST (nophys) shows what the optics part learned. P (Florida) found
physics inside the encoder no better than downstream; the open ocean may differ, since an encoder trained on
optics and SST jointly can learn what a colour means in warm vs cold water, as Granite does. More physics
(wind, sea level, MLD) after that, chosen from F1 and a Bio-GO-SHIP physics test.

**Other things that could make Bio-GO-SHIP worse than Florida, not yet tested (2026-12-15).** For after
J5T, or sooner if J5T does not close the gap. Code / config: the effective J5 and Florida configs differ only
in phases and domain share, and the trained runs' train_config.json files differ only in fields J5 records
(statistics path, config, domain share, stage-2 defaults: physics and nutrients off), so training was set up the same (checked 2026-12-15).
1. Pixel position in the corridor tiles: the corridors use per-zone LAEA projections, Florida one projection.
   A geolocation error there would hit Bio-GO-SHIP only. Check: for the benchmark samples, the lat / lon of
   the chosen cell centre (from the tile's own geolocation, not the projection code) vs the sample position.
2. Observation recency: E1 uses up to 16 valid observations within the causal window (the oldest one used
   is a median 10.1 days before the sample, 90th percentile 25 days); Granite uses one matched scene (granite_match_day_gap in
   samples.csv). Open-ocean conditions may decorrelate faster. Check: the gap to Granite by recency class.
3. Coverage by latitude and season: high-latitude corridor samples (Southern Ocean, sub-polar Atlantic) have
   low sun, ice and cloud; Florida has none of that. Check: the gap by latitude band.
4. Sensor mix: corridor tiles may lean on different sensors than Florida (more MODIS / VIIRS, less OLCI or
   PACE). Check: the share of observations per sensor in the benchmark samples vs Florida.
5. Tile QC on clear water: the deferred flag policy was tuned on Florida; flags that fire on very clear or
   glinty open water (e.g. straylight, high glint, low Lw) could drop or keep the wrong pixels. Check: flag
   rates and valid fractions per corridor vs Florida.
Items 2-4 need per-tile predictions from the benchmark (it reports aggregates); a small change to
biogoship.py to keep them.


**D6: E1 with a MODIS-only context (embed 120501, diagnose 120502 all tiles / 120503 2018+, 2026-12-17;
eval_results/biogoship_diag/biogoship_diagnose_modis*.csv).** Same j5 embeddings, but each sample's context
keeps only MODIS-Aqua observations. Valid samples: causal 1,597 of 1,800 (visible 1,627 in retro), retro
1,549. % of non-technical variance, all KOs, 32 PCs; tiles scored: visible 1,162 / 1,160, MODIS 1,115 / 1,116
(all), visible 1,050 / 1,044, MODIS 1,010 / 1,003 (2018+); Granite and raw are rescored on each tile set:

| set | all, visible, causal | all, MODIS, causal | all, visible, retro | all, MODIS, retro | 2018+, visible, causal | 2018+, MODIS, causal | 2018+, visible, retro | 2018+, MODIS, retro |
|---|---|---|---|---|---|---|---|---|
| Granite | 13.99 | 13.60 | 14.51 | 12.83 | 12.77 | 13.02 | 12.75 | 11.61 |
| j5 E1 | 7.82 | 6.55 | 8.08 | 6.47 | 7.48 | 5.65 | 7.40 | 5.97 |
| j5 E1 + SST | 11.82 | 9.73 | 13.20 | 9.37 | 10.98 | 7.78 | 10.77 | 7.78 |
| j5 E1 + T | 11.66 | 9.68 | 13.00 | 9.21 | 10.70 | 7.67 | 10.57 | 7.63 |
| j5 E1 5 x 5 + SST | 11.89 | 9.68 | 13.21 | 9.44 | 11.13 | 7.74 | 10.78 | 8.00 |
| j5 E1 11 x 11 + SST | 12.19 | 9.48 | 13.16 | 9.07 | 11.43 | 7.75 | 10.84 | 7.84 |
| raw | 5.19 | 6.00 | 3.53 | 7.66 | 3.10 | 4.11 | 1.86 | 5.56 |
| raw + SST | 12.58 | 12.33 | 11.43 | 11.86 | 8.76 | 7.62 | 7.32 | 6.88 |
| raw + T | 12.34 | 11.79 | 11.24 | 11.51 | 8.43 | 7.50 | 7.00 | 6.83 |
| SST alone | 8.56 | 7.68 | 9.10 | 7.18 | 6.33 | 5.79 | 6.26 | 4.51 |

Reading:
- **With MODIS only, E1 loses its edge over raw reflectance.** 2018+ causal: E1 + SST minus raw + SST is
  +2.22 visible but +0.16 MODIS-only; all tiles -0.76 visible, -2.60 MODIS-only. E1 + SST drops 2.1 (all) /
  3.2 (2018+) points when restricted to MODIS; raw + SST drops 0.25 / 1.1, and raw alone even rises (5.19 ->
  6.00, retro 3.53 -> 7.66).
- So the encoder draws its open-ocean skill from OLCI / VIIRS contexts and turns a MODIS-only context into
  little more than the reflectance it was given. That matches the 2016 weakness (P18, I09N: MODIS + VIIRS,
  little OLCI). Tracker cause 12: supported. In Florida the MODIS-only transfer test (eval_transfer7) found
  the encoder harmonises sensors; on the open-ocean corridors it does not.
- MODIS-only contexts are also thinner: fewer observations, so the oldest one used sits near the window start
  (span median 26.0 d, 90th percentile 29.2 in the 30-day causal window; retro 13.1 / 14.7) where the visible
  context fills its 16 observations sooner (causal 10.1 / 25.2, retro 5.1 / 12.7). This is the sequence
  length cap, not a date error. Part of the drop is less data, not only the sensor.
- Wider pooling does not help with MODIS only (11 x 11 + SST 9.48 vs 3 x 3 9.73, all tiles).
- **Why Granite and raw change between columns.** Each column is scored on the tiles where every set has a
  value. Granite's embedding is fixed, so it moves only because the tile set moves: with MODIS only, 47
  (causal) to 44 (retro) tiles have no valid MODIS observation and drop out of all sets, and 2018+ is a
  different subset again (13.99 -> 13.60 all tiles; 12.77 -> 13.02 on 2018+). Raw reflectance moves for two
  reasons: the tile set, and its input, because raw is the mean reflectance of the observations in the
  context, so in the MODIS columns it is MODIS reflectance only. Compare sets within a column, not across.
- **Less data, not missing data.** All MODIS-Aqua observations are already in the tile store; a MODIS-only
  context is thinner because MODIS-Aqua is one sensor with one daytime pass, while the full context draws on
  seven (MODIS-Aqua, three VIIRS, two OLCI, PACE) and fills its 16 slots within days. More MODIS data could
  only come from MODIS-Terra (not in our sensor list; its ocean-colour calibration is weaker). The real
  issue is earlier years: in 2016 only MODIS-Aqua, VIIRS-SNPP and (from mid-2016) OLCI-A existed, so those
  contexts are thinner and MODIS-heavy by necessity, and E1 handles that kind of context poorly.
- **Sensor proportions (next).** The share of each sensor in the contexts matters: at the evaluation points
  (Florida and Bio-GO-SHIP) the embedding log now prints observations by sensor (from the J5T evaluation
  on); the share in the training sequences, Florida vs corridors by year, is a separate count (to build).
- **Sensor mix at the evaluation points (J5T embeds 120533 / 120539, 2026-12-18; observations in the
  samples' 3 x 3 cells, causal window).** Bio-GO-SHIP (1,665 of 1,800 samples with an observation): VIIRS-SNPP
  29.4 %, MODIS 20.7, VIIRS-J1 19.0, OLCI-A 13.6, OLCI-B 10.0, VIIRS-J2 6.4, PACE 0.9 (retro nearly the same).
  Florida (9,992 of 10,725): VIIRS-J1 24.3 %, VIIRS-SNPP 23.4, MODIS 14.7, OLCI-B 13.5, OLCI-A 13.0, VIIRS-J2
  7.8, PACE 3.3. Pooled over all years the two mixes are close: Bio-GO-SHIP leans a little more on MODIS
  (+6 points) and VIIRS-SNPP (+6) and has less PACE; OLCI is similar (23.6 vs 26.5 %). So the overall mix does
  not by itself explain the open-ocean gap; the D6 effect sits in the thinner MODIS-heavy contexts of the
  early cruises, which a per-year breakdown will show. The share in the training sequences is still to count.
- **Plan (your decision, 2026-12-17):** repeat the MODIS-only test on J5T (queued with its evaluation), in
  case training with SST changes this. Sensor dropout stays a candidate, after we reach or pass Granite;
  robustness comes second.
- Fix candidates for a later run: sensor dropout in training (whole-sensor removal from a sequence), or a
  higher share of MODIS / VIIRS-only contexts on the corridors. Not started.

### T1 evaluation: j5n (natural proportions, Florida ~14.5 %) vs j5 (share 0.5) (E1n embed 120498 + bench 120499, E2n 120500, 2026-12-17)

Training record (120431): 30,000 steps in 33.29 h, 32.1 seq/s; effective rank of E1 at the end 101.2 (J5
112.2); at the benchmark samples E1 rank 99.5 vs 109.1 (11 x 11 92.8 vs 97.4, E3 261.0 vs 290.9). One seed
each. eval_results/biogoship_j5n/, eval_results/stage2_j5n/ (stage2_compare.csv).

**Bio-GO-SHIP, paired split (leave one cruise out, 32 PCs), % of non-technical variance:**

| set | all KOs | C | De | A | B | D | Dp |
|---|---|---|---|---|---|---|---|
| Granite (causal tiles) | 13.99 | 44.16 | 18.08 | 10.70 | 9.55 | 11.63 | 13.17 |
| Granite + T (causal tiles) | 13.80 | 43.07 | 18.13 | 10.77 | 9.44 | 11.38 | 13.18 |
| j5 E1 causal | 7.82 | 27.15 | 15.75 | 4.28 | 5.64 | 6.58 | 4.25 |
| j5n E1 causal | 8.15 | 26.35 | 16.61 | 4.32 | 6.10 | 7.01 | 4.47 |
| j5 E1 retro | 8.08 | 27.82 | 16.23 | 4.18 | 6.03 | 7.23 | 4.70 |
| j5n E1 retro | 8.77 | 28.42 | 17.09 | 4.35 | 6.43 | 7.79 | 4.96 |
| j5 E1 causal pcs 0 | 9.35 | 29.58 | 17.57 | 5.52 | 7.23 | 8.24 | 5.93 |
| j5n E1 causal pcs 0 | 10.08 | 27.36 | 18.19 | 6.17 | 7.61 | 9.05 | 6.99 |
| j5 E1 + T causal | 11.66 | 39.56 | 19.69 | 8.19 | 7.62 | 8.47 | 9.40 |
| j5n E1 + T causal | 12.30 | 39.20 | 19.81 | 8.94 | 7.86 | 9.21 | 11.35 |
| j5 E1 + T retro | 13.00 | 39.86 | 19.73 | 10.07 | 7.84 | 10.25 | 12.70 |
| j5n E1 + T retro | 13.76 | 43.13 | 19.89 | 10.23 | 7.96 | 11.01 | 13.27 |
| raw + T causal | 12.34 | 39.39 | 20.35 | 8.23 | 8.90 | 9.91 | 10.71 |
| j5 E1 11 x 11 causal | 8.36 | 28.04 | 15.92 | 4.67 | 5.69 | 7.23 | 4.98 |
| j5n E1 11 x 11 causal | 8.16 | 25.53 | 16.87 | 4.45 | 5.99 | 7.13 | 4.68 |
| j5 E3 causal | 8.62 | 25.10 | 15.96 | 5.23 | 5.77 | 7.42 | 5.39 |
| j5n E3 causal | 8.68 | 23.29 | 16.25 | 4.98 | 6.10 | 7.93 | 5.61 |

Diagnose (all tiles, all KOs, causal / retro): j5n E1 + SST 12.56 / 13.92 vs j5 11.82 / 13.20, Granite
13.99 / 14.51, raw + SST 12.58 / 11.43; j5n 11 x 11 + SST 12.34 / 13.92; j5n pcs 0 + SST 10.07 / 11.28.
Extended split (all 1,628 causal tiles, all KOs): j5n E1 9.48 vs j5 9.51 causal, 8.35 vs 9.53 retro; E3
9.95 vs 9.82.

**Florida (E2n; `scripts/stage2_compare.py`, causal, 95 % intervals resample test years).** j5n E1 - j5 E1:

| set | rotate | randfold | siteout | blockout |
|---|---|---|---|---|
| eDNA | -0.002 [-0.014, +0.012] | -0.006 [-0.018, +0.010] | -0.000 [-0.012, +0.013] | -0.011 [-0.022, +0.000] |
| 16S | -0.010 [-0.024, +0.004] | -0.017 [-0.035, -0.000] | -0.008 [-0.023, +0.008] | -0.020 [-0.030, -0.010] |
| 18S | +0.006 [-0.003, +0.019] | +0.006 [-0.003, +0.019] | +0.007 [-0.003, +0.022] | -0.001 [-0.013, +0.012] |
| SFER | +0.008 [-0.013, +0.034] | +0.008 [-0.015, +0.036] | +0.008 [-0.034, +0.060] | +0.020 [-0.004, +0.051] |
| fish (MaxN) | -0.022 [-0.040, -0.005] | | | |

j5n E1 - v3 E1 (Florida-only model): eDNA -0.015 [-0.028, +0.001] rotate, -0.014 randfold, -0.006 siteout,
-0.013 [-0.028, +0.001] blockout; 18S blockout -0.016 [-0.030, -0.002]; fish MaxN -0.035 [-0.061, -0.013];
SFER Si rotate -0.027 [-0.048, -0.007]. With physics/all added downstream, j5n - j5: eDNA -0.001 to
-0.007, 16S -0.008 to -0.018, 18S -0.000 to +0.006, SFER blockout +0.018 [+0.003, +0.034]. j5n eDNA means
(causal): rotate 0.312, randfold 0.304, siteout 0.246, blockout 0.230.

Reading:
- **Natural proportions about tie share 0.5.** On Bio-GO-SHIP j5n is a little ahead on the paired split
  (all KOs +0.3 to +0.7, + T +0.6 to +0.8; retro + T 13.76 vs Granite + T 14.47), and level on the extended
  split (causal 9.48 vs 9.51; retro behind, 8.35 vs 9.53). In Florida it moves the corridor cost from 18S to
  16S: 18S slightly better than j5 (+0.006), 16S worse (-0.008 to -0.020, blockout interval below 0), fish
  MaxN worse (-0.022). Overall against v3 the Florida cost stays ~0.01-0.015.
- Lower effective rank (99.5 vs 109.1) did not cost Bio-GO-SHIP skill.
- With one seed each, none of the Bio-GO-SHIP differences is clearly beyond seed noise. The Florida share
  is not the lever for the open-ocean gap; T is (j5n + SST still 1.4 below Granite on all tiles, causal),
  and D6 points to the sensor mix.
- What T1 teaches: the mix of training data moves where the Florida cost lands (18S at share 0.5, 16S at
  the natural share) more than it moves the open-ocean score. The 16S / 18S swap suggests the two assays
  lean on different parts of the embedding, and that which tiles fill the sequences (and with which
  sensors) is a lever worth measuring. Sensor proportions in the training sequences come next to this.

### Coastal check (a): PISCES vs measured SFER nutrients by bottom depth (2026-12-08)

`scripts/pisces_vs_sfer.py` on `eval_results/stage2_n1/` (pisces_v3.npz from job 118948, the matched SFER
set, ETOPO1 depth at the station). PISCES = normalised log at the sample's 9.6 km coarse cell and UTC day;
measured log-transformed (floor 0.01 uM). Correlations do not depend on PISCES's normalisation.

| Variable | Bottom depth | Samples | With PISCES | Share | Spearman | Pearson (log) | R^2 (log, linear) | Median measured (uM) |
|---|---|---|---|---|---|---|---|---|
| po4 | all | 3172 | 1992 | 63% | 0.028 | 0.044 | 0.002 | 0.050 |
| po4 | <10 m (incl. land cells) | 1595 | 843 | 53% | 0.035 | 0.055 | 0.003 | 0.060 |
| po4 | 10-20 m | 624 | 331 | 53% | 0.043 | 0.052 | 0.003 | 0.047 |
| po4 | 20-50 m | 767 | 706 | 92% | -0.035 | 0.022 | 0.000 | 0.040 |
| po4 | 50-200 m | 184 | 110 | 60% | 0.118 | 0.173 | 0.030 | 0.044 |
| po4 | >200 m | 2 | 2 | 100% | - | - | - | 0.035 |
| no3 | all | 3153 | 1984 | 63% | -0.164 | -0.153 | 0.023 | 0.040 |
| no3 | <10 m (incl. land cells) | 1588 | 840 | 53% | -0.112 | -0.104 | 0.011 | 0.046 |
| no3 | 10-20 m | 622 | 331 | 53% | -0.182 | -0.186 | 0.034 | 0.046 |
| no3 | 20-50 m | 761 | 703 | 92% | -0.169 | -0.155 | 0.024 | 0.030 |
| no3 | 50-200 m | 180 | 108 | 60% | -0.164 | -0.197 | 0.039 | 0.040 |
| no3 | >200 m | 2 | 2 | 100% | - | - | - | 0.010 |

Measured surface nutrients are near detection: PO4 median 0.050 uM (quartiles 0.028-0.088), 32 % <= 0.03;
NO3 median 0.040 uM (quartiles 0.010-0.129), 56 % <= 0.05. SFER is entirely shelf (2 of 3,174 samples over
> 200 m), so it cannot test the open-ocean side of your note.

Reading:
- **PISCES carries no information about the measured SFER nutrients, at any shelf depth**: PO4 Spearman
  0.03 overall (-0.04 to 0.12 by class), NO3 Spearman -0.16 (slightly inverse in every class). 37 % of SFER
  samples have no PISCES value (coarse cell < 50 % ocean), most of them nearshore (47 % missing < 20 m).
- This explains the stage-2 nutrient result: N teaches E1 PISCES, which on this shelf does not track
  measured PO4 / NO3, so N cannot make them predictable. It also says nothing predicts them here
  (site_season R^2 < 0 too): most values sit at the detection limit.
- Consistent with your note (modeled ~ measured offshore, poor at the coast); the offshore half needs an
  offshore dataset (Bio-GO-SHIP, or GO-SHIP bottle nutrients) to check.

### Bio-GO-SHIP benchmark on the R71 bundle, v3_A_s1 and v3_N1 (rescore 119157 + extended rerun, eval v3_n1, 2026-12-09)

Current bundle (R71: depth covariate log10 read pairs sequenced). Granite check reproduced the R71 values
exactly: all KOs 16.86, C 51.87, D 13.18, A 13.01, Dp 15.57, B 10.68, De 20.01. Same embeddings as the pre-R71
run below; only the scoring bundle changed. CSVs: `eval_results/biogoship_v3_n1_r71/`.

% of non-technical variance explained (leave-one-cruise-out ridge); paired = benchmark tiles with features
(causal 1,162, retro 1,160 of 1,215); pcs0 = all standardised dimensions instead of the first 32 PCs.

| Features | Tiles | clr_all | C | D | A | Dp | B | De |
|---|---|---|---|---|---|---|---|---|
| granite_check | 1215 | 16.86 | 51.87 | 13.18 | 13.01 | 15.57 | 10.68 | 20.01 |
| granite_on_causal | 1162 | 13.99 | 44.16 | 11.63 | 10.70 | 13.17 | 9.55 | 18.08 |
| raw_causal | 1162 | 5.19 | 15.26 | 6.05 | 2.83 | 4.57 | 3.86 | 8.79 |
| v3_A_s1_e1_causal | 1162 | 5.13 | 11.63 | 4.19 | 3.41 | 3.26 | 4.05 | 11.09 |
| v3_A_s1_e1_causal_pcs0 | 1162 | 6.40 | 16.96 | 5.36 | 3.51 | 3.47 | 5.28 | 12.64 |
| v3_A_s1_e3_causal | 1162 | 5.14 | 12.99 | 4.40 | 3.22 | 3.14 | 4.01 | 10.94 |
| v3_N1_e1_causal | 1162 | 5.19 | 24.50 | 3.67 | 1.68 | 0.96 | 4.15 | 10.96 |
| v3_N1_e1_causal_pcs0 | 1162 | 6.32 | 25.69 | 5.10 | 2.80 | 2.24 | 5.20 | 11.97 |
| v3_N1_e3_causal | 1162 | 5.44 | 22.40 | 4.23 | 2.25 | 1.79 | 4.22 | 11.45 |
| granite_on_retro | 1160 | 14.51 | 45.19 | 11.90 | 11.20 | 13.80 | 9.68 | 18.16 |
| raw_retro | 1160 | 3.53 | 12.00 | 4.46 | 1.61 | 2.90 | 2.71 | 6.34 |
| v3_A_s1_e1_retro | 1160 | 7.06 | 21.94 | 6.01 | 4.01 | 4.43 | 4.86 | 11.81 |
| v3_A_s1_e1_retro_pcs0 | 1160 | 7.68 | 23.59 | 6.99 | 3.98 | 4.65 | 6.06 | 13.57 |
| v3_N1_e1_retro | 1160 | 4.58 | 27.50 | 2.75 | 0.29 | -0.81 | 4.48 | 12.10 |
| v3_N1_e1_retro_pcs0 | 1160 | 6.27 | 29.36 | 4.93 | 2.11 | 1.51 | 5.49 | 13.66 |

% of reproducible non-technical variance (clr_all / C) and median per-column R^2 x100 (clr_all):

| Features | clr_all | C | median col R^2 |
|---|---|---|---|
| granite_check | 23.92 | 55.93 | 10.54 |
| granite_on_causal | 20.16 | 48.16 | 9.36 |
| raw_causal | 7.48 | 16.65 | 4.48 |
| v3_A_s1_e1_causal | 7.39 | 12.68 | 2.28 |
| v3_A_s1_e1_causal_pcs0 | 9.22 | 18.50 | 4.27 |
| v3_A_s1_e3_causal | 7.40 | 14.17 | 2.94 |
| v3_N1_e1_causal | 7.48 | 26.72 | 3.03 |
| v3_N1_e1_causal_pcs0 | 9.11 | 28.02 | 4.06 |
| v3_N1_e3_causal | 7.84 | 24.43 | 3.51 |
| granite_on_retro | 20.80 | 49.18 | 9.37 |
| raw_retro | 5.06 | 13.06 | 2.69 |
| v3_A_s1_e1_retro | 10.13 | 23.87 | 4.55 |
| v3_A_s1_e1_retro_pcs0 | 11.02 | 25.68 | 6.46 |
| v3_N1_e1_retro | 6.57 | 29.93 | 2.49 |
| v3_N1_e1_retro_pcs0 | 9.00 | 31.95 | 4.47 |

Technical share and raw explained share of C, causal (pre-R71 -> R71): technical 0.2061 -> 0.1602; explained
Granite 0.3653 -> 0.3708, raw 0.1629 -> 0.1282, A e1 0.1848 -> 0.0976, N1 e1 0.2428 -> 0.2058. All KOs:
technical 0.0994 -> 0.0903; explained A 0.0464 -> 0.0467, N1 0.0457 -> 0.0472, Granite 0.1299 -> 0.1273.

Extended set (all samples grouped by cruise, 1.2 km cell, day and platform; causal 1,628, retro 1,595 tiles,
2 fewer than pre-R71: the HiSeq I9N2016_014 / _015 samples without read pairs are left out; no Granite):

| Features | Tiles | clr_all | C | D | A | Dp | B | De |
|---|---|---|---|---|---|---|---|---|
| raw_causal | 1628 | 3.58 | 13.34 | 4.53 | 2.58 | 3.55 | 2.24 | 4.32 |
| v3_A_s1_e1_causal | 1628 | 7.71 | 21.72 | 6.20 | 5.12 | 5.48 | 5.85 | 13.39 |
| v3_A_s1_e3_causal | 1628 | 7.34 | 19.06 | 6.11 | 4.78 | 5.13 | 5.92 | 13.61 |
| v3_N1_e1_causal | 1628 | 6.32 | 23.47 | 4.97 | 3.25 | 3.00 | 5.35 | 12.22 |
| v3_N1_e3_causal | 1628 | 6.17 | 18.94 | 5.45 | 3.43 | 3.48 | 5.15 | 12.14 |
| raw_retro | 1595 | 3.84 | 15.58 | 4.43 | 2.02 | 2.83 | 2.38 | 5.54 |
| v3_A_s1_e1_retro | 1595 | 9.15 | 26.76 | 7.34 | 5.68 | 6.36 | 6.80 | 15.07 |
| v3_N1_e1_retro | 1595 | 5.40 | 27.67 | 3.62 | 1.09 | 0.37 | 5.14 | 12.67 |

PACE subset: still degenerate (~ -1e30, same cause as below); not readable.

Reading (R71; these replace the pre-R71 numbers):
- **The gap to Granite stands**: all KOs A 5.13, N1 5.19 vs Granite 13.99 on the same 1,162 tiles, and E1 is
  at the level of raw reflectance (5.19). All-KO scores barely moved with the bundle (A 5.15 -> 5.13).
- **A's C skill halved with the new depth covariate**: C 23.27 -> 11.63 (pcs0 26.68 -> 16.96), now *below* raw
  reflectance (15.26). Granite's C did not fall (explained 0.365 -> 0.371 of total variance), so the change is
  specific to E1: about half of A's apparent C skill pre-R71 rode on the KO-assigned-reads covariate (which
  tracks the eukaryote fraction) rather than on real signal.
- **N1's C advantage is real and larger on R71**: C N1 24.50 vs A 11.63 (+12.9; pre-R71 +7.3); pcs0 25.69 vs
  16.96; retro 27.50 vs 21.94; extended causal 23.47 vs 21.72 (smaller there). N1 still lowers the prokaryote
  targets (A 3.41 -> 1.68, Dp 3.26 -> 0.96) and leaves all KOs unchanged (5.13 vs 5.19), so it reshuffles what
  E1 encodes (eukaryote : prokaryote balance up, prokaryote functions down) rather than adding information.
  This matches your Bio-GO-SHIP experience with nutrients. N stays dropped (decision 2026-12-09); the C gain is
  noted in case a nutrient-like target comes back in another form (e.g. physics that drives the same
  eukaryote : prokaryote gradient).
- Retro windows help A (all KOs 7.06 vs 5.13 causal) but not N1 (4.58), as pre-R71.
- On the extended set (more samples, no Granite) A leads N1 on all KOs (7.71 vs 6.32 causal, 9.15 vs 5.40 retro)
  and both are ~2x raw (3.58).
- Baseline for the J5 comparison (florida -> biogoship): v3_A_s1 e1 causal all KOs 5.13, C 11.63; Granite 13.99,
  44.16.

### Bio-GO-SHIP benchmark, v3_A_s1 and v3_N1, pre-R71 bundle (superseded by the R71 section above; jobs bgs embed + bench, eval v3_n1, 2026-12-08)

**Caveat: run with the pre-R71 bundle on the cluster** (depth covariate log10 KO-assigned reads; the Granite
check reproduced that bundle's values exactly: all KOs 17.60, C 53.80, D 13.96, A 13.71, Dp 16.36, B 10.33,
De 18.89). The current bundle (R71, 2026-11-24) uses log10 read pairs sequenced and gives Granite 16.86 / 51.87
/ 13.18 / 13.01 / 15.57 / 10.68 / 20.01. KO-assigned reads partly track the eukaryote fraction, so C is the
target most affected. Comparisons below are within one bundle (Granite rerun on the same tiles), so they are
internally fair; rerun with the current bundle before quoting numbers.

% of non-technical variance explained (leave-one-cruise-out ridge, the bundle's protocol); paired = the
benchmark tiles with features (causal 1,162, retro 1,160 of 1,215); pcs0 = all standardised dimensions
instead of the first 32 PCs.

| Features | Tiles | clr_all | C | D | A | Dp | B | De |
|---|---|---|---|---|---|---|---|---|
| granite_check | 1215 | 17.60 | 53.80 | 13.96 | 13.71 | 16.36 | 10.33 | 18.89 |
| granite_on_causal | 1162 | 14.42 | 46.02 | 12.22 | 11.19 | 13.73 | 9.00 | 16.48 |
| raw_causal | 1162 | 5.10 | 20.52 | 6.10 | 2.68 | 4.42 | 3.30 | 6.88 |
| v3_A_s1_e1_causal | 1162 | 5.15 | 23.27 | 4.35 | 3.03 | 2.70 | 3.44 | 9.27 |
| v3_A_s1_e1_causal_pcs0 | 1162 | 6.24 | 26.68 | 5.43 | 3.16 | 3.08 | 4.54 | 10.73 |
| v3_A_s1_e3_causal | 1162 | 5.22 | 23.49 | 4.60 | 2.99 | 2.70 | 3.45 | 9.44 |
| v3_N1_e1_causal | 1162 | 5.07 | 30.58 | 3.61 | 1.27 | 0.37 | 3.58 | 9.75 |
| v3_N1_e1_causal_pcs0 | 1162 | 6.22 | 32.79 | 4.91 | 2.34 | 1.60 | 4.47 | 10.51 |
| v3_N1_e3_causal | 1162 | 5.29 | 29.67 | 4.14 | 1.79 | 1.10 | 3.67 | 10.31 |
| granite_on_retro | 1160 | 14.91 | 47.08 | 12.47 | 11.63 | 14.28 | 9.10 | 16.47 |
| raw_retro | 1160 | 3.29 | 16.02 | 4.38 | 1.31 | 2.50 | 2.15 | 4.50 |
| v3_A_s1_e1_retro | 1160 | 7.08 | 30.71 | 6.09 | 3.52 | 3.86 | 4.43 | 10.65 |
| v3_A_s1_e1_retro_pcs0 | 1160 | 7.39 | 31.06 | 6.91 | 3.27 | 3.95 | 5.48 | 11.97 |
| v3_N1_e1_retro | 1160 | 4.11 | 31.98 | 2.44 | -0.34 | -1.60 | 3.74 | 10.53 |
| v3_N1_e1_retro_pcs0 | 1160 | 5.79 | 33.28 | 4.61 | 1.45 | 0.78 | 4.64 | 11.54 |

% of reproducible non-technical variance, causal: Granite (same tiles) clr_all 20.87, C 50.40; A e1 7.45, 25.49;
N1 e1 7.34, 33.50. Median per-column R^2 (x100), causal: Granite clr_all 10.42; A e1 1.93; N1 e1 2.77; raw 4.70.

Extended set (all samples grouped by cruise, 1.2 km cell, day and platform; categorical platform; causal
1,630, retro 1,597 tiles; no Granite on these):

| Features | Tiles | clr_all | C | D | A | Dp | B | De |
|---|---|---|---|---|---|---|---|---|
| raw_causal | 1630 | 3.03 | 12.30 | 4.49 | 2.32 | 3.34 | 1.68 | 2.44 |
| v3_A_s1_e1_causal | 1630 | 7.44 | 29.76 | 6.18 | 4.85 | 5.19 | 5.32 | 12.07 |
| v3_A_s1_e3_causal | 1630 | 7.01 | 28.28 | 6.06 | 4.50 | 4.75 | 5.32 | 12.14 |
| v3_N1_e1_causal | 1630 | 5.94 | 27.67 | 4.91 | 3.01 | 2.65 | 4.78 | 10.90 |
| v3_N1_e3_causal | 1630 | 5.91 | 25.37 | 5.41 | 3.20 | 3.07 | 4.64 | 10.92 |
| raw_retro | 1597 | 3.17 | 16.46 | 4.26 | 1.66 | 2.45 | 1.79 | 3.70 |
| v3_A_s1_e1_retro | 1597 | 9.00 | 35.42 | 7.43 | 5.25 | 5.91 | 6.32 | 14.07 |
| v3_N1_e1_retro | 1597 | 4.82 | 31.02 | 3.50 | 0.53 | -0.29 | 4.54 | 11.34 |

PACE subset (87 / 91 tiles, 2-3 cruises): the explained shares are ~ -1e28 to -1e31 for every set including
Granite, i.e. the non-technical variance is ~ 0 after technical removal on so few tiles; this step is broken
at this size and not readable. Cause: the leave-one-cruise-out fit has only 2-3 cruises, so each fold
trains on 1-2 cruises and the technical and cruise-offset terms (the cruise_offsets column is also ~1e28)
are extrapolated to a cruise they were never fitted on; the predictions blow up. A tile-level
cross-validation within cruises, or more PACE-era cruises, would be needed to read PACE here. To be reassessed once a
corridor-trained model (J5) exists (your decision 2026-12-08).

Reading:
- **Out of its training domain, the Florida-trained encoder is far below Granite**: all KOs 5.2 (A) vs 14.4
  (Granite, same tiles), C 23.3 vs 46.0; about the level of raw reflectance (5.1). In Florida A beat Granite by
  +0.12-0.14 R^2 (headline 6). Expected before J5 (training on the Bio-GO-SHIP corridors).
- **Temperature is likely most of the gap**: in the Bio-GO-SHIP project, in-situ temperature alone explained
  11.17 % of all KOs and raw OLCI + SST 13.61 % (current bundle), while our E1 is optical only. P (physics
  incl. SST, MLD) and the downstream physics control should be run on Bio-GO-SHIP.
- **N1 vs A matches your Bio-GO-SHIP experience**: N1 raises C (eukaryote : prokaryote reads) 23.3 -> 30.6
  (pcs0 26.7 -> 32.8) and lowers the prokaryote targets A 3.0 -> 1.3 and Dp 2.7 -> 0.4 (pcs0 3.2 -> 2.3,
  3.1 -> 1.6); all KOs unchanged (5.15 vs 5.07). C is the target most affected by the depth covariate,
  so this needs the R71 rerun before it counts.
- Retro windows help A (all KOs 7.08 vs 5.15 causal) but not N1 (4.11).
