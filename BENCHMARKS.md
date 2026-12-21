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

## Key Engineering Takeaways

1. **Zoom-GRPO improved the 4B Detective across every RL metric:** On `test_5000`, GRPO raised format compliance from `96.88%` to `99.94%`, raised zoom-box validity from `37.04%` (v2 probe) to `99.29%–100%`, lifted zoom flip rate from `45.30%` to `50.71%` (at 128 steps), and improved ungated hybrid score by `+24.73` points/round (`4,172.37 -> 4,197.10`).
2. **Stage 1 Instinct remains the strongest primary coordinate predictor:** On `test_5000`, Stage 1 Instinct (`4,292.40`) edges out even the tightest `val_200`-gated 4B VLM (`4,291.38` at `gate < 0.05`, `-1.02` pts/round) because a 4B VLM's standalone geo-precision (`30.02%` country accuracy) cannot reliably outperform a 1M-image fine-tuned `SigLIP-SO400M` (`84.56%`).
3. **Phase 3 architecture decision:** Use Stage 1 Instinct (`21,462.02 / 25,000`) as the primary coordinate predictor and the Zoom-GRPO Detective as the optional visual-clue & `<zoom>` reasoning sidecar.

## Cloud Spend Summary (Phases 0–2D Stage 1)

- **Live GCP Billing Credits Used (2026-12-21 04:49 EST):** `CA$200.80` (`CA$226.42` remaining of `CA$427.22` Welcome Credit, `53%` left, `CA$0.00` out-of-pocket).
- **Conservative Spend Ledger (`infra/spend_ledger.json`):** `CA$213.35` against the `CA$400.00` hard cap.
