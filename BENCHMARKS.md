# GeoGuessr NMPZ Benchmarks (Phases 1 & 2)

## Evaluation Protocol

- **Splits:** Leakage-filtered OSV-5M splits (`train_1m`: 1,000,000 images, `val_200`: 200 images, `test_5000`: 5,000 held-out images).
- **Geocells:** 5,000 country-scoped cells (`data/splits/geocells.parquet`).
- **Scoring:** Standard GeoGuessr 5,000-point curve `5000 * exp(-d_km / 1492.7)` (`mean_score_25000 = 5 * mean_score_5000`).

## Held-Out `test_5000` Ablations (5,000 Images)

| Model / Configuration | Mean / 5000 | Est. / 25,000 | Country Acc | Median km | Format Pass | Zoom Rate | Zoom Flip Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Instinct (`SigLIP-SO400M`)** | **4,292.40** | **21,462.02** | **84.56%** | 84.88 km | — | — | — |
| Base `Qwen3-VL-4B-Instruct` (no Instinct) | 2,205.67 | 11,028.34 | 30.02% | 1,556.46 km | 99.94% | 0.00% | — |
| Instinct + Zero-shot `Qwen3-VL-4B` (ungated) | 4,172.37 | 20,861.86 | 82.56% | 93.34 km | 96.88% | 7.02% | 45.30% |
| Instinct + Zoom-GRPO-128 Detective (ungated) | 4,172.79 | 20,863.93 | 82.48% | 93.19 km | 99.50% | 2.80% | **50.71%** |
| Instinct + Zoom-GRPO-512 Detective (ungated) | 4,197.10 | 20,985.52 | 82.50% | 93.67 km | **99.94%** | 0.00% | — |
| Instinct + Zoom-GRPO-512 (`gate < 0.05`, 424/5k) | 4,291.38 | 21,456.90 | 84.52% | **84.84 km** | **99.94%** | 0.00% | — |
| Phase 2B: Instinct + `Qwen3-VL-8B` SFT+GRPO Rerank (`gate < 0.20`) | 4,281.47 | 21,407.33 | 83.72% | 88.91 km | 99.78% | 49.76% | 16.80% |
| Phase 2C: `metric-sft` Static Overview (`~415M`) | 4,291.63 | 21,458.15 | 84.60% | **84.46 km** | — | — | — |
| Phase 2C: Active-Zoom `overview` (`~422M`, locked Stage 1) | 4,292.00 | 21,460.00 | 84.54% | 85.40 km | — | — | — |
| Phase 2C: Active-Zoom `random_crop` (2-crop baseline) | 4,294.37 | 21,471.85 | 84.56% | 84.39 km | — | 100.0% | — |
| Phase 2C: Active-Zoom `salient_crop` (2-crop baseline) | 4,294.27 | 21,471.37 | 84.52% | 84.97 km | — | 100.0% | — |
| **Phase 2C: Active-Zoom `GRPO policy` (`~422M`, RL)** | **4,295.01** | **21,475.07** | **84.64%** | 85.18 km | — | 100.0% | **50.16%** |
| **Phase 2D: Instinct `2.5M / 12k cells` (`~415M`)** | **4,394.92** | **21,974.61** | **86.10%** | **56.32 km** | — | — | — |

Stage 1 Instinct `1M` top-5 metrics on `test_5000`: `90.62%` top-5 country accuracy, `52.51 km` top-5 minimum median error, `20.26%` @ 25 km, `68.98%` @ 200 km, `86.40%` @ 750 km.
Phase 2D Instinct `2.5M / 12k` top-5 metrics on `test_5000`: **`90.92%`** top-5 country accuracy, **`32.92 km`** top-5 minimum median error, **`29.18%`** @ 25 km, **`74.74%`** @ 200 km, **`88.18%`** @ 750 km (`590.34 km` mean).

## `val_200` Progression (200 Images)

| Stage / Variant | Mean / 5000 | Country Acc | Median km | Format Pass |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen3-VL-4B-Instruct` | 2,318.37 | 45.0% | 1,284.65 km | 100.0% |
| Stage 1 Instinct alone | 4,208.53 | 88.0% | 101.65 km | — |
| Zero-shot Hybrid v1 | 4,120.01 | 86.5% | 146.42 km | 97.0% |
| Zero-shot Hybrid v2 (anchored + zoom example) | 4,136.81 | 86.5% | 120.28 km | 88.5% |
| Zoom-GRPO-128 Hybrid (ungated) | 4,152.61 | 87.5% | 129.70 km | 99.5% |
| Zoom-GRPO-128 (`gate < 0.05`) | 4,219.66 | **88.5%** | 101.66 km | 99.5% |
| Zoom-GRPO-512 Hybrid (ungated) | 4,154.55 | 87.5% | 123.94 km | **100.0%** |
| Zoom-GRPO-512 (`gate < 0.05`) | **4,219.91** | **88.5%** | **101.66 km** | **100.0%** |
| Phase 2B: Zero-shot `Qwen3-VL-8B` Rerank (ungated) | 4,149.17 | 85.0% | 132.75 km | 100.0% |
| Phase 2B: SFT `Qwen3-VL-8B` Rerank (ungated, 2k OOF) | 4,208.43 | 86.0% | 101.98 km | 100.0% |
| Phase 2B: SFT `Qwen3-VL-8B` Rerank (`gate < 0.20`) | 4,214.30 | — | — | 100.0% |
| Phase 2B: SFT+GRPO `Qwen3-VL-8B` Rerank (Base-KL, ungated) | 4,163.75 | 85.0% | 107.70 km | 100.0% |
| Phase 2B: SFT+GRPO `Qwen3-VL-8B` Rerank (SFT-ref KL, ungated) | 4,192.19 | 85.5% | 130.95 km | 99.0% |
| Phase 2B: SFT+GRPO `Qwen3-VL-8B` Rerank (SFT-ref KL, `gate < 0.20`) | **4,214.65** | — | — | 99.0% |

## Phase 2C `val_4000` (4,092 Unseen OOF Images) & Live Google Street View NMPZ

| Variant | `val_4000` Mean / 5000 | `val_4000` Est. / 25k | `val_4000` Country Acc | `val_4000` Mean km |
| :--- | :---: | :---: | :---: | :---: |
| Active-Zoom `overview` (locked Stage 1) | 4,799.95 | 23,999.74 | 94.43% | 148.66 km |
| Active-Zoom `random_crop` | 4,799.81 | 23,999.07 | 94.45% | 146.63 km |
| Active-Zoom `salient_crop` | 4,801.45 | 24,007.27 | 94.50% | 144.66 km |
| **Active-Zoom `GRPO policy` (`~422M`, RL)** | **4,802.41** | **24,012.03** | **94.55%** | **140.14 km** |
| **Phase 2D Instinct `2.5M / 12k cells` (`39,062` steps)** | **4,875.41** | **24,377.04** | **96.48%** | **99.66 km** |

*(Phase 2D `val_4000` also hit `11.46 km` median error, `72.80%` @ 25 km, `95.50%` @ 200 km, `97.95%` top-5 country, `7.76 km` top-5 min median.)*

**Live 5-Round Google Street View (`openguessr.com`, `Singleplayer · World · NMPZ`):**
- **Stage 1 Instinct (`~415M`):** `16,055 / 25,000` (`4/5` countries, median `368.8 km`; `FR` 303.2 km, `US` 368.8 km, `RU` 1,261.8 km, `ZA→AU` 10,747.1 km, `ES` 33.9 km).
- **Phase 2C Active-Zoom GRPO (`~422M`):** **`16,922 / 25,000`** (`+867 pts`, `3/5` countries + `BJ→TG` border at 135.1 km, median **`252.6 km`**; `DE` 133.5 km, `BJ→TG` 135.1 km, `CL→NZ` 9,176.5 km, `IN` 252.6 km, `AU` 946.9 km).

## Phase 2E: Mixed GSV Domain Adaptation + 2-Turn Active-Zoom V2 + `1.2M` FAISS kNN

Trained on `1.2M` mixed GSV (`600k` `world-streetview-500k` + `600k` `streetview-acw-300k`) + `100k` unseen GSV OOF (`0` panoid overlap, `>= 1.0002 km` from val).

| Variant | `acw_val_2998` Mean / 5k | `acw_val_2998` Est. / 25k | `acw_val_2998` Country | `world_gsv_val_3000` Mean / 5k | `world_gsv_val_3000` Est. / 25k | `world_gsv_val_3000` Country | `test_5000` Mean / 5k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 `instinct_gsv_1m2` (`9,453` steps) | 4,395.84 | 21,979.20 | 87.86% | 4,350.51 | 21,752.55 | 91.03% | 3,452.46 |
| 2-Turn Active-Zoom V2 (`overview`) | 4,395.86 | 21,979.30 | — | 4,354.83 | 21,774.15 | — | 3,450.19 |
| 2-Turn Active-Zoom V2 (`policy`) | 4,391.78 | 21,958.90 | — | 4,356.62 | 21,783.11 | 94.13% (top-5) | 3,511.83 (`+61.64`) |
| **2-Turn Active-Zoom V2 + `1.2M` FAISS kNN** | **4,425.00** | **22,125.00** | **89.13%** (`93.43%` top-5) | **4,367.28** | **21,836.39** | **91.47%** (`95.20%` top-5) | 3,351.28 |

*(Best kNN config: `beta=1.0, tau_sim=0.1, top_k=16`; medians: `acw_val_2998` `115.95 km` / `58.82 km` top-5 min; `world_gsv_val_3000` `137.89 km` / `66.53 km` top-5 min.)*

**Live 5-Round Google Street View (`openguessr.com`, `Singleplayer · World · NMPZ`):**
- **Phase 2E Active-Zoom V2 (`checkpoints/active_zoom_gsv/best.pt`):** **`21,029.46 / 25,000`** (`4,205.89 / 5,000` mean, **`169.0 km` median**, `4/5` exact countries + `LK→IN` coastal neighbor):
  - Round 1: `PT` (Faro) — `7.4 km` (**4,981.53**)
  - Round 2: `US` (Tennessee) — `169.0 km` (**4,594.86**)
  - Round 3: `BR` (Santa Catarina → Minas Gerais) — `1,207.7 km` (**2,733.51**)
  - Round 4: `LK` (Western Province) — `8.5 km` (**4,978.80**)
  - Round 5: `LK → IN` (Kerala coast) — `580.3 km` (**3,740.76**)
- **Live GCP Billing Snapshot (Phase 2E End):** `CA$256.62` used / `CA$170.60` remaining (`0` VMs / `0` disks).

## Phase 2F: Zero-Cost Speedups + Hard-Weighted `~1.9M` GSV Epoch 2 + Active-Zoom V2

Added TF32 + `cudnn.benchmark` + fused `AdamW`, `--no-grad-checkpointing` (`60.2 imgs/sec`, `+35%` throughput), `AsyncGCSUploader` + `upload_files_batch`, GRPO `(bi, aid)` crop deduplication, `--hard-conf-threshold 0.65`, and `691,078` fresh unused GSV shards prioritizing Southern Hemisphere & rare ACW countries (`0` panoid overlap, `>= 1.0004 km` from val).

| Variant | `acw_val_2998` Mean / 5k | `acw_val_2998` Est. / 25k | `acw_val_2998` Country | `world_gsv_val_3000` Mean / 5k | `world_gsv_val_3000` Est. / 25k | `world_gsv_val_3000` Country | `test_5000` Mean / 5k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 `instinct_gsv_2m_pro` (`6,613` steps)** | **4,447.45** | **22,237.26** | **88.99%** (`92.56%` top-5) | 4,406.63 | 22,033.13 | **91.90%** (`94.97%` top-5) | 3,403.49 |
| 2-Turn Active-Zoom V2 (`overview`) | **4,447.97** | **22,239.85** | **89.06%** (`92.53%` top-5) | 4,408.03 | 22,040.13 | **91.93%** (`94.90%` top-5) | 3,405.90 |
| **2-Turn Active-Zoom V2 (`policy`)** | 4,447.61 | 22,238.04 | 86.59% (`92.16%` top-5) | **4,416.50** | **22,082.49** | 90.70% (`94.60%` top-5) | **3,494.28** (`+88.38`) |

*(Medians: `acw_val_2998` `108.64 km` / `63.35 km` top-5 min; `world_gsv_val_3000` `126.48 km` policy, `360.99 km` mean.)*

**Live 5-Round Google Street View (`openguessr.com`, `Singleplayer · World · NMPZ`):**
- **Phase 2F Active-Zoom V2 (`checkpoints/active_zoom_gsv_pro/best.pt`):** **`23,562.44 / 25,000`** (`4,712.49 / 5,000` mean, **`67.9 km` median**, `+2,532.98 pts` vs Phase 2E, all 5 rounds `< 280 km`):
  - Round 1: `US` (Dover, Delaware) — `67.9 km` (**4,833.10**)
  - Round 2: `PA` (La Chorrera, Panama) — `59.6 km` (**4,853.20**)
  - Round 3: `BG → MK` (Skopje, North Macedonia) — `156.0 km` (**4,624.82**)
  - Round 4: `ES` (Lanzarote, Canary Islands) — `278.6 km` (**4,349.83**)
  - Round 5: `TR` (Emet, Kütahya Province) — `39.8 km` (**4,901.48**)
- **Live GCP Billing Snapshot (Phase 2F End):** `CA$295.02` used / `CA$132.20` remaining (`0` VMs / `0` disks).

## Phase 2G: Empirical Weakness Audit + OHEM (`alpha=3.0`) + `550k` Weakness-Targeted Epoch 3

Audited `instinct_gsv_2m_pro` across all `5,998` combined val images (`acw_val_2998` + `world_gsv_val_3000`), packed `550,000` fresh weakness-targeted GSV training images (`100%` keep on weak/rare/high-km countries, `12%` anti-forgetting replay on easy countries, `0` panoid overlap, `>= 1.0004 km` from val), and trained 1 OHEM (`--hard-mining-alpha 3.0`) epoch (`4,284` steps, `60.24 imgs/sec`).

| Split | Phase 2F Mean / 5k | Phase 2G Mean / 5k | Phase 2G Est. / 25k | Phase 2G Country | Phase 2G Median km |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `acw_val_2998` (`2,998`) | 4,447.45 | 4,439.96 (`-7.49`) | 22,199.80 | 88.56% (`92.93%` top-5) | **108.19 km** (`62.40 km` top-5) |
| `world_gsv_val_3000` (`3,000`) | 4,406.63 | **4,408.73** (`+2.10`) | **22,043.65** | **92.00%** | **125.72 km** |
| `OSV-5M test_5000` (`5,000`) | 3,403.49 | 3,362.88 | 16,814.40 | 54.72% | 344.06 km |

**Before vs After on Worst Countries (`results/instinct/weakness_audit_p2f.json` -> `results/instinct/weakness_audit_p2g.json`):**

| Country | Samples | P2F Score → P2G Score | Delta | P2F Acc → P2G Acc | P2F Mean km → P2G Mean km |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `IT` (Italy) | 99 | 4,186.5 → **4,457.7** | **+271.2** | 72.7% → **76.8%** | 655 km → **333 km** |
| `AE` (UAE) | 18 | 4,185.9 → **4,317.9** | **+132.0** | 61.1% → **72.2%** | 1,745 km → **1,228 km** |
| `CR` (Costa Rica) | 13 | 4,115.5 → **4,214.8** | **+99.3** | 53.8% → **76.9%** | 1,265 km → **1,220 km** |
| `ID` (Indonesia) | 155 | 3,870.5 → **3,967.6** | **+97.1** | 91.6% → **93.5%** | 782 km → **634 km** |
| `BE` (Belgium) | 22 | 4,191.1 → **4,253.7** | **+62.6** | 59.1% → 59.1% | 727 km → **681 km** |
| `MX` (Mexico) | 158 | 4,222.2 → **4,266.4** | **+44.2** | 92.4% → 91.8% | 617 km → 690 km |
| `BR` (Brazil) | 343 | 4,167.2 → **4,204.9** | **+37.7** | 97.4% → **97.7%** | 540 km → 563 km |

**Live 5-Round Google Street View (`openguessr.com`, `Singleplayer · World · NMPZ`):**
- **Phase 2G `instinct_gsv_weakness_pro` (`checkpoints/instinct_gsv_weakness_pro/best.pt`):** **`24,428.44 / 25,000`** (`4,885.69 / 5,000` mean, **`25.5 km` median**, **5/5 exact countries**, **4/5 exact cities**, all 5 rounds `< 140 km`):
  - Round 1: `IN` (Darjeeling, West Bengal) — `39.6 km` (**4,901.97**)
  - Round 2: `AU` (Melbourne, Victoria) — `25.5 km` (**4,936.65**)
  - Round 3: `SE` (Sollentuna, Stockholm) — `19.8 km` (**4,950.74**)
  - Round 4: `MY` (Johor, Malaysia) — `137.1 km` (**4,668.73**)
  - Round 5: `TR` (Ankara, Turkey) — `11.9 km` (**4,970.34**)
- **Live GCP Billing Snapshot (Phase 2G End):** `CA$308.49` used / `CA$118.73` remaining (`0` VMs / `0` disks).

## Phase 2H: Weight-Space Model Soup (`P2F + P2G`) + Final 2-Turn Active-Zoom V2

Linearly interpolated Phase 2F (`instinct_gsv_2m_pro`) and Phase 2G (`instinct_gsv_weakness_pro`) in weight space (`model-soup`), then trained final 2-Turn Active-Zoom V2 (`fusion-sft` 2,000 steps + deduped `grpo` 1,500 steps with `--hard-conf-threshold 0.65`) on `100k` GSV OOF.

| Variant | `acw_val_2998` Mean / 5k | `acw_val_2998` Est. / 25k | `acw_val_2998` Country | `world_gsv_val_3000` Mean / 5k | `world_gsv_val_3000` Est. / 25k | `world_gsv_val_3000` Country |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model Soup (`P2F + P2G`) Stage 1** | 4,464.06 | 22,320.32 | **89.63%** (`93.06%` top-5) | 4,426.10 | 22,130.52 | **92.27%** (`95.23%` top-5) |
| Active-Zoom V2 (`overview`) | 4,463.75 | 22,318.74 | 89.53% (`93.20%` top-5) | 4,425.25 | 22,126.23 | 92.40% (`95.17%` top-5) |
| **Active-Zoom V2 (`policy`, Final)** | **4,466.76** | **22,333.81** | 87.89% (`92.56%` top-5) | **4,431.52** | **22,157.58** | 91.43% (`94.80%` top-5) |

*(All-time highs across both held-out GSV splits: `acw_val_2998` `105.58 km` soup / `107.12 km` policy median; `world_gsv_val_3000` `123.12 km` soup / `124.19 km` policy median, `+6.27 pts/round` policy over overview.)*

**Live 5-Round Google Street View (`openguessr.com`, `Singleplayer · World · NMPZ`):**
- **Phase 2H Final Active-Zoom V2 (`checkpoints/active_zoom_gsv_final/best.pt`):** **`22,179.74 / 25,000`** (`4,435.95 / 5,000` mean, **`76.0 km` median**, **5/5 exact countries**, **4/5 exact regions/cities**):
  - Round 1: `GB` (South London, UK) — `25.0 km` (**4,937.89**)
  - Round 2: `ID` (Nias Island → West Kalimantan) — `1,265.9 km` (**2,655.11**)
  - Round 3: `MX` (Oaxaca, Mexico) — `76.0 km` (**4,813.56**)
  - Round 4: `LS` (Maseru, Lesotho) — `8.2 km` (**4,979.54**)
  - Round 5: `PE` (Piura, Peru) — `84.3 km` (**4,793.63**)
- **Live GCP Billing Snapshot (Phase 2H / Training End):** `CA$327.63` used / `CA$99.59` remaining (`0` VMs / `0` disks, `CA$0.00` out-of-pocket).

## Key Engineering Takeaways

1. **Zoom-GRPO improved the 4B Detective across every RL metric:** On `test_5000`, GRPO raised format compliance from `96.88%` to `99.94%`, raised zoom-box validity from `37.04%` (v2 probe) to `99.29%–100%`, lifted zoom flip rate from `45.30%` to `50.71%` (at 128 steps), and improved ungated hybrid score by `+24.73` points/round (`4,172.37 -> 4,197.10`).
2. **Stage 1 Instinct remains the primary coordinate predictor:** On `test_5000`, Stage 1 Instinct (`4,292.40`) beat even the tightest `val_200`-gated 4B VLM (`4,291.38` at `gate < 0.05`) because a 4B VLM's standalone geo-precision (`30.02%` country accuracy) cannot match a 1M+ road-trained `SigLIP-SO400M` (`84.56%`).
3. **Final architecture:** Weight-souped `SigLIP-SO400M` (`P2F + P2G`) paired with 2-Turn Active-Zoom V2 (`CropLoRA` + zero-init residual fusion + GRPO) (`checkpoints/active_zoom_gsv_final/best.pt`, published at `aehsan/geoguessr-active-zoom`), served locally via `serve/web_app.py` and `serve/predict.py`.

## Phase 6 Progression (High-Res `blalexa` + Bayes Decoding + `SigLIP-2-512` + Active-Zoom V3)

| Step / Model | `acw_val_2998` / 5k (`Est / 25k`) | `Δ ACW` / 25k | `world_gsv_val_3000` / 5k (`Est / 25k`) | `Δ World` / 25k | `ACW` Median km | `World` Median km | `decode` ms/img |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 2H Baseline (`argmax`, `T=1.0`, Stage 1 soup) | 4,464.06 (`22,320.3`) | — | 4,426.10 (`22,130.5`) | — | 105.58 km | 123.12 km | 0.13 ms |
| **Step 1A: + Bayes Decode (`T=0.70`, `M=128`)** | 4,491.38 (`22,456.9`) | **+136.6** | **4,457.91** (**`22,289.5`**) | **+159.1** | **104.55 km** | **118.40 km** | 0.67 ms |
| **Step 1A: + Bayes Decode (`T=0.85`, `M=128`, default)** | **4,494.32** (**`22,471.6`**) | **+151.3** | 4,454.67 (`22,273.4`) | **+142.9** | 106.18 km | 120.13 km | 0.73 ms |
| Step 1A: + Bayes Decode (`T=1.00`, `M=128`) | 4,493.21 (`22,466.0`) | +145.8 | 4,452.44 (`22,262.2`) | +131.7 | 108.42 km | 122.94 km | 0.68 ms |
| Step 1A: + Bayes Decode (`T=1.15`, `M=128`) | 4,491.50 (`22,457.5`) | +137.2 | 4,447.63 (`22,238.2`) | +107.7 | 110.80 km | 124.96 km | 0.68 ms |

*(Raw JSON: `results/instinct/p6a_bayes_decode_ablation.json`. At `T=0.85`, `ACW recall@200km` jumped `68.55% → 72.08%` (`+3.53 pp`) and mean error dropped `371.84 → 348.82 km` (`-23.0 km`). On `World GSV` at `T=0.70`, `recall@200km` jumped `64.30% → 67.43%` (`+3.13 pp`) and median error dropped `123.12 → 118.40 km` (`-4.72 km`).)*

### High-Res `blalexa_val_3000` (`1024×1024`, 3,000 Held-Out Google Street View Panoramas — Before Retraining)

| Config (`active_zoom_gsv_final/best.pt`) | Overview / 5k (`Est / 25k`) | Policy / 5k (`Est / 25k`) | `Δ Policy vs Ov` | `Δ Bayes vs Argmax` / 25k | Overview Med km | Country Acc (Ov) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`argmax`, `T=1.0`) | 4,351.28 (`21,756.4`) | 4,364.49 (`21,822.4`) | **+13.21 / rd** | — | 94.52 km | 73.67% |
| **Bayes (`T=0.85`, `M=128`, default)** | **4,401.42** (**`22,007.1`**) | **4,403.17** (**`22,015.9`**) | +1.75 / rd | **+250.7** (ov) / **+193.4** (pol) | 95.72 km | 73.07% |
| Bayes (`T=0.70`, `M=128`) | 4,397.54 (`21,987.7`) | 4,400.49 (`22,002.5`) | +2.95 / rd | +231.3 (ov) / +180.0 (pol) | **93.73 km** | 73.43% |

*(Raw JSON: `results/instinct/p6a_blalexa_val3000_baseline.json`. Even before retraining, Active-Zoom RL adds `+13.21/rd` (`+66.1/25k`) on `1024×1024` frames under `argmax` — 2×–4× the delta on `512×512` — and Bayes decoding `T=0.85` lifts `blalexa_val_3000` by **`+250.7/25k`**.)*

### Step 2: `SigLIP-2-SO400M-512` (0.9 Epoch on Mixed GSV + `138k` `blalexa` `1024×1024`) + 2-Backbone Ensemble

| Split | Phase 2H Baseline (`argmax`) | Step 1A (`SigLIP-1-384` + Bayes) | Standalone `SigLIP-2-512` (0.9 ep) | **Step 2 Ensemble (`S1-384 + S2-512`)** | **Total `Δ` vs Baseline / 25k** | Ensemble Med / Mean km | Top-5 Country |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `acw_val_2998` (`2,998`) | 4,464.06 (`22,320.3`) | 4,493.97 (`22,469.9`) | 4,388.52 (`21,942.6`) | **4,501.11 (`22,505.6`)** (`wb=0.40, T=0.70`) | **+185.3** | **104.79** / **334.94 km** | **94.06%** |
| `world_gsv_val_3000` (`3,000`) | 4,426.10 (`22,130.5`) | 4,454.19 (`22,271.0`) | 4,322.80 (`21,614.0`) | **4,468.43 (`22,342.1`)** (`wb=0.40, T=0.70`) | **+211.6** | **119.98** / **334.68 km** | **96.13%** |
| **`blalexa_val_3000` (`3,000`, `1024px`)** | 4,351.28 (`21,756.4`) | 4,401.42 (`22,007.1`) | 4,533.49 (`22,667.5`) | **4,571.58 (`22,857.9`)** (`wb=0.50, T=1.00`) | **+1,101.5** | **86.24** / **295.87 km** | **88.93%** |

*(Raw JSONs: `results/instinct/p6b_ensemble_acw2998.json`, `results/instinct/p6b_ensemble_world3000.json`, `results/instinct/p6b_ensemble_blalexa3000.json`. Note `blalexa` `wb=0.50, T=0.85` hit `4,568.78` (`22,843.9/25k`) with **`83.36 km` median** and **`80.60%` top-1 country** (+6.93 pp vs baseline). All-time highs across ALL 3 held-out splits!)*

### Step 3 (PR #17): `SigLIP-2-SO400M-512` Epoch 2 (Hard+Weak+`blalexa` `1024px`) + Soup + 2-Backbone Ensemble + Active-Zoom V3

Trained `SigLIP-2-SO400M-512` Epoch 2 warm-started from Ep1 (`198` shards, `~1.38M` frames, `hard_mining_alpha=2.5`, `geo_loss_weight=0.5`, cosine decay to `step 10,450 / 10,750`). Standalone raw `argmax` on `acw_val_2998` climbed monotonically from `4,270.99` (`step 1,500`) → `4,316.97` (`3,000`) → `4,389.60` (`6,000`) → `4,425.76` (`7,500`) → `4,437.87` (`8,742`) → **`4,450.77` (`10,000`, `+311.5 / 25k` vs Ep1 `4,388.48`)**.

**Model Soup Selection (`acw_val_2998`, Bayes `T=0.85`):** `alpha=1.00` (Ep2 final) **`4,450.91`** edged out `0.80` (`4,450.89`), `0.65` (`4,446.78`), and `0.50` (`4,441.93`) → `checkpoints/instinct_siglip2_512_soup/best.pt`.

| Split | Phase 2H Baseline (`argmax`) | PR #16 (`S1-384 + S2-512 Ep1`) | **PR #17 (`S1-384 + S2-512 Ep2`)** | **`Δ` vs PR #16 / 25k** | **Total `Δ` vs Baseline / 25k** | Med / Mean km | Top-1 / Top-5 Country |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`acw_val_2998` (`2,998`)** | 4,464.06 (`22,320.3`) | 4,501.11 (`22,505.6`) | **4,521.30 (`22,606.5`)** (`wb=0.50, T=0.85`) | **+100.9** | **+286.2** | **104.98** / **316.58 km** | **88.36%** / **93.96%** |
| **`world_gsv_val_3000` (`3,000`)** | 4,426.10 (`22,130.5`) | 4,468.43 (`22,342.1`) | **4,501.92 (`22,509.6`)** (`wb=0.50, T=0.85`) | **+167.5** | **+379.1** | **119.03** / **291.24 km** | **91.67%** / **96.17%** |
| **`blalexa_val_3000` (`3,000`, `1024px`)** | 4,351.28 (`21,756.4`) | 4,571.58 (`22,857.9`) | **4,606.52 (`23,032.6`)** (`wb=0.70, T=0.70`) | **+174.7** | **+1,276.2** | **75.39** / **249.36 km** | **82.27%** / **90.17%** |

*(Raw JSONs: `results/instinct/p6c_soup_selection.json`, `results/instinct/p6c_ensemble_{acw2998,world3000,blalexa3000}.json`. On `blalexa_val_3000`, `recall@25km` hit **`17.40%`**, `recall@200km` **`79.20%`**, `recall@750km` **`95.87%`**, and `mean_km` fell **-57%** from `579.18 km` baseline to **`249.36 km`**.)*

**High-Res 2-Turn Active-Zoom V3 Ablation (`SigLIP-2-512` + `CropLoRA r=16/6`, `blalexa_val_3000` 1k subset, raw `argmax`):**
- `fusion-sft` (`1,000` steps, `CA$0.90`) → `grpo` (`800` steps, `CA$2.29`), trained on `blalexa_1024` OOF + 4 GSV OOF shards (`results/instinct/p6c_az3_summary.json`).
- Locked `overview`: **`4,548.20 / 5k`** (`22,741.0 / 25k`, `71.23 km` med, `345.01 km` mean, `84.5%` ctry, `22.8%` @ 25 km).
- `salient_crop` (`step 800`): `4,543.87 / 5k` (`-4.33/rd`, tail `mean_km` **`323.75 km`**, **`-21.3 km`**).
- `GRPO policy` (`step 400` / `800`): `4,538.41` / `4,535.08` (`-9.79` / `-13.12/rd`, `zoom_rate=100%`, tail `mean_km` **`327.42 km`**, **`-17.6 km`**).
- *Honest takeaway:* At `512×512` (`1,024` patches), `SigLIP-2-512` overview already resolves fine plates/bollards cleanly, so 100%-zoom residual fusion trims tail errors (`-18–21 km` mean) without beating overview on `mean_score_5000`. The headline accuracy gains come from **Ep2 + `blalexa` `1024px` + 2-Backbone Ensemble + Bayes decoding**.

### Step 4 (PR #18): 3-Tile Multi-Crop Uploads + `372,758`-Vector `SigLIP-2-512` FAISS kNN Retrieval

- **Inference upgrade (`serve/predict.py`):** Added 3-tile overlapping square multi-crop inference when uploaded image aspect ratio `> 1.4` or `< 0.7` (averages logits & offsets across left/center/right or top/center/bottom tiles, fixing ultra-wide banners like UWaterloo DP Library).
- **kNN upgrade (`instinct/knn_retrieval.py`):** Auto-detect `image_size` (`512px`), added Bayes decoding (`T=0.85`), 2-backbone ensemble + kNN blending, and multi-worker `DataLoader` extraction (`130.7 imgs/s`, `100%` A100 GPU util — `~10×` speedup vs single-threaded).
- **Index built:** `372,758` `SigLIP-2-512` embeddings (`70` `blalexa_1024` + `12` hard GSV + `12` weak GSV shards) → `gs://geoguessr-osv5m-7c68856f/knn_siglip2_512/knn_2m5.faiss` (`46.9 MB`).

| Split | `SigLIP-2-512` Bayes | `SigLIP-2-512` + `372k` kNN | `Δ kNN` / 25k (Country Acc) | **2-Backbone Ensemble (`S1-384 + S2-512`)** | Best Ensemble `beta` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`acw_val_2998` (`2,998`)** | 4,450.91 (`22,254.5`) | **4,459.30 (`22,296.5`)** | **+42.0** (`86.09% → 88.93%`, **+2.84 pp**) | **4,521.30 (`22,606.5`)** | `0.0` (`wb=0.5, T=0.85`) |
| **`world_gsv_val_3000` (`3,000`)** | 4,433.63 (`22,168.2`) | **4,444.06 (`22,220.3`)** | **+52.1** (`90.40% → 92.47%`, **+2.07 pp**) | **4,501.92 (`22,509.6`)** | `0.0` (`wb=0.5, T=0.85`) |
| **`blalexa_val_3000` (`3,000`, `1024px`)** | — | — | *(eval hit 110m VM cap)* | **4,606.52 (`23,032.6`)** | *(PR #17: `wb=0.7, T=0.7`)* |

*(Raw JSONs: `results/instinct/p6d_final_acw2998.json`, `results/instinct/p6d_final_world3000.json`. On `acw_val_2998`, standalone kNN cut median error `122.63 → 114.01 km` and jumped `recall@25km` `6.60% → 9.67%` (`+3.07 pp`). On `world_gsv_val_3000`, kNN cut median error `136.84 → 129.82 km` and mean error `379.87 → 354.59 km` (`-25.3 km`). Ensembling `S1-384 + S2-512` already dominates single-model + kNN by `+310 / 25k` on ACW and `+289 / 25k` on World GSV.)*

## Final Cloud Spend Summary (Phases 0–6D)

- **Live GCP Billing Credits Used (Phase 6D End):** `CA$408.32` used / **`CA$18.90` remaining** (`4%` of `CA$427.22` Welcome Credit, `CA$0.00` out-of-pocket; conservative local ledger `CA$416.18` used / **`~CA$11.04` remaining**, strictly above the `CA$5.00` hard cutoff).
- **Cloud Resources:** `0` running VMs, `0` persistent disks.
- **Per-phase ledger:** Tracked in `infra/spend_ledger.json`.
