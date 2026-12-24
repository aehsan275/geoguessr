# GeoGuessr Active-Zoom AI

A ~422M parameter vision geolocation model (`SigLIP-SO400M` + 2-Turn Active-Zoom V2 RL) trained to predict coordinates anywhere on Earth from a single static Street View image ("No Move, No Pan, No Zoom" / NMPZ).

Weights and the 12,000-cell geocell table live on Hugging Face at [`aehsan/geoguessr-active-zoom`](https://huggingface.co/aehsan/geoguessr-active-zoom) and download automatically on first launch.

## Run Locally in 3 Commands

```bash
git clone https://github.com/aehsan275/geoguessr.git
cd geoguessr
pip install -r requirements-inference.txt
```

Start the local web app (`http://127.0.0.1:8000`):

```bash
python main.py serve
```

Or run single-image prediction from the command line:

```bash
python main.py predict --image path/to/photo.jpg
```

Both commands auto-download `best.pt` and `geocells_12k.parquet` from [`aehsan/geoguessr-active-zoom`](https://huggingface.co/aehsan/geoguessr-active-zoom) into `checkpoints/` and `data/splits/` if they are not already present locally.

- **Upload Photo tab:** Works out of the box. Validates file size, format (JPEG/PNG/WEBP), dimensions, aspect ratio, pixel variance, and strips EXIF/GPS metadata before inference, then plots top-1 and top-5 predictions on a Leaflet map.
- **Play vs AI tab:** Plays 5-round duels against the model when you supply a local WebDataset `.tar` round pack via `--round-tar path/to/val.tar`.

## Benchmarks

All held-out Street View splits enforce zero `panoid` overlap and at least `1.0 km` spatial exclusion from every training image. See [BENCHMARKS.md](BENCHMARKS.md) for full ablations and per-round logs.

| Evaluation Split | Mean / 5,000 | Est. / 25,000 | Country Acc | Median Error |
| :--- | :---: | :---: | :---: | :---: |
| `acw_val_2998` (2,998 unseen GSV images) | **4,466.76** | **22,333.81** | 87.89% (92.56% top-5) | 107.12 km |
| `world_gsv_val_3000` (3,000 unseen GSV images) | **4,431.52** | **22,157.58** | 91.43% (94.80% top-5) | 124.19 km |
| Out-of-domain `OSV-5M test_5000` (dashcam/Mapillary) | ~3,400–3,500 | ~17,000–17,500 | ~55% | ~344 km |
| Live OpenGuessr World NMPZ (Phase 2H) | 4,435.95 | **22,179.74** | 5/5 (100%) | 76.0 km |

Across four live 5-round OpenGuessr `Singleplayer · World · NMPZ` games (Phases 2E through 2H), the model scored `21,029.46`, `23,562.44`, `24,428.44`, and `22,179.74 / 25,000` (19/20 exact countries).

## How It Works

1. **12,000 Spherical Geocells + Offset Head (`instinct/geo_targets.py`, `instinct/model.py`):** Predicting `(lat, lon)` directly with MSE averages ambiguous locations into the ocean. Instead, the model predicts a probability distribution over 12,000 country-scoped spherical geocells plus a clipped continuous offset `(dlat, dlon)` inside the winning cell.
2. **Geography-Aware Losses (`instinct/model.py`, `instinct/active_zoom.py`):** Combines Haversine-smoothed sparse cross-entropy (`tau = 75 km`), auxiliary country cross-entropy, SmoothL1 offset regression, and a closed-form differentiable expected GeoGuessr score loss (`5000 * exp(-d_km / 1492.7)`).
3. **GSV Domain Adaptation, OHEM, and Weight Souping (`instinct/train_instinct.py`, `instinct/model_soup.py`):** Trains `SigLIP-SO400M` on ~2.45M+ Google Street View panoramas, targets weak countries via Online Hard Example Mining (`alpha = 3.0`), and averages the Phase 2F and Phase 2G checkpoints in weight space.
4. **2-Turn Active-Zoom V2 (`instinct/active_zoom.py`, `instinct/train_active_zoom.py`):** Adds a spatial zoom policy over 99 discrete crop boxes (`NO_ZOOM` + two 7x7 native-resolution grids), toggleable `CropLoRA` adapters (disabled on the overview pass, enabled only on crops), and zero-initialized residual fusion trained with `fusion-sft` and GRPO on 100k unseen out-of-fold GSV images.

## Known Limitations

- **Region precision in large countries and archipelagos:** Country accuracy is high in Brazil (98.0%), Russia (96.7%), Indonesia (93.6%), and Mexico (91.1%), yet regional misses inside those countries still produce 200 to 750 km mean error.
- **European border lookalikes at 384px:** Fine cues such as road-sign fonts, bollards, and plate edges blur at 384x384 resolution in countries like Latvia (50.0%), Belgium (59.1%), and Estonia (66.7%).
- **Street View specialization:** Domain-adapting to Google Street View reduced accuracy on Mapillary/dashcam `OSV-5M test_5000`. Handheld tourist photos and non-road scenes are less reliable than Street View frames.
- **No OCR or map lookup:** Predictions rely purely on visual cues rather than reading place names and querying a gazetteer.
- **RL lift vs Stage 1:** On GSV splits, the 2-turn Active-Zoom RL policy adds +3.0 to +6.3 pts/round over the locked Stage 1 overview; most performance comes from Stage 1 `SigLIP-SO400M` and dataset curation.

## Repository Structure

- `serve/` - Local HTTP server (`web_app.py`), CLI inference (`predict.py`), pre-inference photo validation (`validate_photo.py`), and Hugging Face weight resolver (`hf_weights.py`).
- `web/` - Single-page Leaflet UI for Play vs AI and Upload Photo.
- `instinct/` - Stage 1 `SigLIP-SO400M` model, 12k geocells, OHEM training, model souping, and 2-Turn Active-Zoom V2 (`CropLoRA` + GRPO).
- `data/` - Leakage-filtered dataset splits, geocell construction, and WebDataset `.tar` packing.
- `detective/` - Early VLM SFT/GRPO experiments (`Qwen3-VL-4B` / `8B`) and native-resolution crop environment.
- `eval/` - Per-country weakness auditing and duel-pack export tools.
- `infra/` - GCP VM provisioning, GCS async uploaders, and budget watchdog (`CA$327.63` total credit spend, `CA$0.00` out-of-pocket).
- `results/` - Tracked JSON evaluation and weakness-audit reports across Phases 1 through 2H.
- `tests/` - Unit and HTTP integration test suite (`pytest -q`).

## License & Data

Trained model weights (`aehsan/geoguessr-active-zoom`) are released under **CC-BY-NC-4.0** for research and non-commercial use. No raw Google Street View images are distributed in this repository or on Hugging Face.
