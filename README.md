# SHAHEEN: code, configuration and results (3 December 2026)

SHAHEEN is a local web application. A user uploads a traffic video, asks questions, and SAMA-8B answers in a multi-turn conversation: which violation occurs, which vehicle, and the penalty (fine, black points, impoundment and Arabic name). It can also draw vehicle masks.

The final model is **SAMA-8B + LoRA adapter V11**. In the app it is listed as "SHAHEEN AI · SAMA-8B v11", and it is the default for new uploads.


## Contents of this ZIP

| Folder | What it holds |
|---|---|
| `code/SAMA/` | SAMA source (upstream git revision 88bb314), plus the project's own code |
| `code/SAMA/cctvgpt/` | SHAHEEN interface (Flask back end, HTML/JS front end, model worker, tests) |
| `code/SAMA/scripts/sdp/` | Project scripts: data preparation and splitting, masks, fine-tuning V1–V11, evaluation, packaging |
| `code/mask_tools/` | `generate_box_masks.py`: SAM3 masks from the CVAT boxes |
| `environment/` | Exact package versions (`pip freeze`) of the ML and UI environments |
| `data/SDP-caption.xlsx` | Original video captions used to prepare the multi-turn question-and-answer annotations for SAMA. |
| `data/SDP-videos-boxing/` | CVAT bounding-box annotations identifying the vehicles involved in each violation, used to generate segmentation masks. |
| `data/Violations.xlsx` | Traffic violation reference table with English and Arabic names, fines, black points, and additional penalties where applicable. |
| `data/SAMA_MultiTurn_Annotations-2.jsonl` | Multi-turn annotations prepared for SAMA fine-tuning, with one question-and-answer conversation per video. |
| `data/splits/` | Fixed video split (train/validation/development/test), `split_assignment.csv` (every video ID with its split and the reason), `check_split_rule.py`, and ground-truth preparation checks |
| `results/v6/` | Handover adapter V6: design, data summary, training result, loss history, evaluation |
| `results/v9/`, `v10/`, `v11/` | Final line of adapters: design, training logs, raw evaluation answers, scores |
| `results/base_sama/` | Base SAMA-8B (no fine-tuning), same evaluation as V11, plus GPU power log |
| `evidence/` | Handover test evidence (`evaluation_summary.json`, mask inventory, `browser_acceptance.json`, tests), and today's test log |


**Not included:**
- ## Dataset confidentiality
The traffic videos used in SHAHEEN were provided by the Security Media Department of Abu Dhabi Police. To protect the confidentiality of the footage, the videos are not included in this repository.

## Hardware and software used

| Item | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 2080 Ti, 11 GB VRAM. One GPU only (physical GPU 1), power capped at 200 W |
| CPU / RAM | Intel Core i9-9900K, 32 GB RAM |
| OS / driver | Ubuntu 22.04.5 LTS, kernel 6.8; NVIDIA driver 535.288.01 (CUDA 12.2) |
| ML environment (`.envs/sama`) | Python 3.11.17, PyTorch 2.1.2+cu121 (CUDA 12.1), transformers 4.42.3, peft 0.11.1, bitsandbytes 0.43.1, accelerate 0.30.1, numpy 1.26.4, opencv-python-headless 4.10 |
| UI environment (`.envs/cctvgpt`) | Python 3.11.17, Flask 3.1.2, ReportLab 4.4.5, Pillow 11.3.0, arabic-reshaper 3.0.0, python-bidi 0.6.7; tests use Playwright 1.56.0 |
| Model | SAMA-8B, Hugging Face `Sunye2311/SAMA_8B` at revision `27839f36cb2111a45beae1047684eb95bacb5b93`, loaded in 4-bit NF4 with fp16 compute |
| Masks (first pass) | SAM3 (`sam3.pt`) with the CVAT boxes as prompts |

`.envs/sama` is a Python venv built on `.envs/videoglamm` (system site packages enabled). Keep both. The full lists are in `environment/`.

## Paths the scripts expect

- Project root: `/home/basit/Downloads/SDP`. The code is in `SAMA/`, results in `SDP-sama/`, annotations in `Annotations/`, and videos in `SDP-Dataset/`.
- `.checkpoints/SAMA_8B` points to `/media/basit/Backup Plus/SDP-models/SAMA_8B`.
- Adapters and visual-token caches are in `/media/basit/Backup Plus/SDP-training/`. V11 is in `SAMA_8B_SHAHEEN_V11/adapter`.
- On another machine, change these constants at the top of `scripts/sdp/v9_common.py` (`SDP`, `TRAINING`) and `cctvgpt/models.py`.

## Rules for running GPU work

GPU work is meant to run only through `v9_controller.py`. The controller:
- pins one GPU by its UUID;
- takes the shared lock `logs/.pipeline.lock`, so only one model job runs at a time;
- needs the fan service (100% fans during compute);
- stops at 75 °C;
- pauses if system memory gets tight.

Start long jobs as their own systemd unit (`systemd-run --user ...`), so the desktop's memory manager does not kill the editor.

## Fine-tuning (V9 → V10 → V11)

Each run continues from the previous adapter, and V9 starts from V6. All commands are run from `SAMA/scripts/sdp`, with `PY=/home/basit/Downloads/SDP/.envs/sama/bin/python`.

```bash
# 1. Design and plan check (CPU only). This writes SDP-sama/multiturn_8b_v11/design.json.
SDP_RUN=v11 $PY v11_design.py            # v9_prepare.py makes V9; v10_design.py makes V10

# 2. Visual tokens for new clips, 2 training epochs, then development evaluation (GPU 1)
systemd-run --user --unit=sdp-v11 --collect --setenv=SDP_RUN=v11 --working-directory=$PWD \
  $PY -u v9_controller.py features train "eval=v11,v11-e1@dev"

# 3. Score the development set (35 videos)
SDP_RUN=v11 $PY v9_score.py dev v11 v11-e1 v10
```

- The controller log is `SDP-sama/multiturn_8b_v11/controller.log`.
- Per-step losses go to `history.jsonl`, and per-epoch losses to `epochs.json`.

## Evaluation

```bash
# Multi-turn evaluation on a split (dev = validation + development, 35 videos; test = 14 videos)
systemd-run --user --unit=sdp-eval --collect --setenv=SDP_RUN=v11 --working-directory=$PWD \
  $PY -u v9_controller.py "eval=v11@test"
SDP_RUN=v11 $PY v9_score.py test v11      # writes score_test.json and prints the table

# Base SAMA with the same pipeline: the adapter "base" has every lora_B weight set to zero
... v9_controller.py "eval=base@dev" "eval=base@test"
```

- Raw answers go to `eval/NAME.SPLIT.json` and scores to `score_SPLIT.json`.
- V1–V8 have their own scripts (`prepare_8b_v6.py`, `finetune_8b_v6.py`, `evaluate_8b_*.py`, `run_8b_finetuning.py --v6`).

## Runtime check and adding a model to SHAHEEN

1. Add an entry to `cctvgpt/models.py` (see the `sama-8b-shaheen-v11` entry).
2. Run `SDP_RUN=v11 v9_controller.py runtime`. This writes `adapter_release.json` and runs the real app worker: a 16-frame analysis plus two follow-up questions with history.
3. Restart the app.

## Launching the interface

```bash
cd /home/basit/Downloads/SDP/SAMA
./cctvgpt/run.sh                         # then open http://127.0.0.1:8787 (this PC only)
systemctl --user stop sdp-cctvgpt        # stop the app
```

Tests:
- Application tests, CPU only: `/home/basit/Downloads/SDP/.envs/cctvgpt/bin/python -m unittest discover -s cctvgpt/tests -p 'test_*.py' -q`
- Browser acceptance: `cctvgpt/tests/browser_final_acceptance.py`. It uses a separate database on port 8788 and runs 3 real GPU jobs.

## Masks

- **SAM3 masks from the boxes:**
  - Command: `python generate_box_masks.py` (in `code/mask_tools/`).
  - Output: `SDP-masks/<video>/track_<id>/frame_<n>.png`, plus `manifest.csv` with boxes and SAM scores.
- **SAMA native masks, 4B and 8B:**
  - Command: `scripts/sdp/batch_sama_masks.py`.
  - The box marks the target on one frame, and SAMA's SAM2 decoder follows it through the whole video.
  - Output: `SDP-sama/full_masks_4b`, `full_masks_8b`.
