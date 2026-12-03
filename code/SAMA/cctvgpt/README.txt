SHAHEEN — local SAMA video research workspace
Delivered 1 December 2026

Open http://127.0.0.1:8787
Start from /home/basit/Downloads/SDP/SAMA:
  ./cctvgpt/run.sh
Demo account: demo@cctvgpt.local (or demo)
Demo password: DemoCCTV2026!

CURRENT BEHAVIOR
SAMA-8B is the default for new uploads; SAMA-4B is also available. Follow-ups use
that analysis's model and genuine previous model replies. Each neural reply saves
its raw text, model/adapter identity, frame samples and history-message IDs.
Historical lookup replies and supplied-reference messages are excluded from the
neural history. No external AI API, Node build or CDN is required.

For a file matching supplied video bytes, the assistant displays the supplied
category, English/Arabic catalog information, fine, black points and annotated
interval. Select "Supplied annotation lookup · no GPU" above chat to answer type,
fine and timing questions directly from those files. The default remains "SAMA
video model". Answers show the requested facts without an appended catalog block or inline
lookup label. Retrieval provenance remains in answer_source and generation metadata. Normal-driving references have no violation interval.

The references come from ../Annotations/Violations.xlsx and
ViolationTimestamps.xlsx, using the numbered video-to-category mapping. Matching
uses the entire source video's SHA256; renamed identical copies match, different
files with similar names do not. Source and annotation bytes are rechecked when
used. Changed inputs disable stale lookups. Rebuild the interface index after an
intentional annotation update:
  /home/basit/Downloads/SDP/.envs/sama/bin/python scripts/sdp/prepare_supplied_reference.py
This updates the interface index only. Historical experiment data and supplied
workbooks remain unchanged; retraining data needs a separate deliberate update.

EVIDENCE, MASKS AND REPORTS
"Open annotated interval" opens the real source frame at the supplied start.
Previous/Next frame and Load exact frame decode the original video on CPU.
Variable-frame-rate sources use their actual presentation timestamps; rendered
constant-frame-rate overlays use a separate playback clock. Derived interval
preview frames are identified as such: the workbooks contain no single exact
keyframe. Existing reviewer-selected evidence remains available independently.

All 171 available annotated videos have completed native 4B and 8B masks:
403 targets and 104,823 mask PNGs per model. These are file-coverage counts,
not accuracy against human pixel masks. The extra unboxed 15.4 video also has a
235-frame native mask result. For new uploads, an optional text target requests
native model masks without manual boxes. Mask and bounding-box views can be
rendered on demand using a single CPU encoder thread.

Reviewers can save multiple events, source intervals, a keyframe and an existing
track. Supplied references, research suggestions and reviewer assessments retain
separate provenance. Reports are immutable snapshots and include the source of
categories/timing/fees; HTML and PDF use the same saved content. Existing reports
keep their original content. The catalog reflects the supplied workbook; no
external legal verification is claimed.

MODEL RESULTS AND LIMITS
About System -> Model evaluation shows the measured comparisons. The same
15-video validation set (only two normal clips) has been reused for development,
so these are NOT independent deployment-accuracy estimates.
  Base 8B: 3/15 category matches; normal category false positives 2/2.
  V3:      6/15; normal false positives 1/2.
  V4:      6/15; normal false positives 0/2.
  V6:      6/15; normal false positives 1/2; event temporal IoU 31.7%.
  V7:      4/15; normal false positives 0/2; temporal IoU 0%; rejected.
  V8:      4/15; normal false positives 2/2; no timing training; rejected.
V8 stopped at update 122 of 244 after all 122 training sources/tasks were exposed.
It repeated phone distraction on 12/15 direct questions and was not deployed.
The evaluation page includes the raw answers and failed quality gate.
Full-clip timing on the same events scores 50.5% IoU, higher than V6 timing.
A separate CPU event head and detector-guided dialogue experiment were evaluated
and not promoted. Binary event detection, category decoding and free dialogue
are different tasks. Fluent descriptions do not establish correct categories.

V3, V4 and V6 can be explicitly selected as research tests after adapter checksum,
base-revision and actual video/mask/chat runtime checks. V6's native runtime
check produced 16/16 nonempty mask frames and a real follow-up using its generated
history. Native segmentation is frozen; language fine-tuning does not itself
improve masks. No fine-tuned adapter is approved for automatic violation decisions.
V7 and the auxiliary probes remain research artifacts rather than app defaults.

DATA AND TRAINING ARTIFACTS
173 annotation IDs exist, 171 source videos are available. Missing sources 5.14
and 14.11 were not found in the archive either. Training keeps the fixed,
video-separated split: train 122, validation 15, test 14, development 20.
Fees are retrieved, not memorized as visual training targets. Original supplied
labels/timestamps and previous versions are preserved. Source-reported causes
such as tire condition or phone use may need information beyond visible footage.

Ground truth: ../SDP-sama/temporal_groundtruth_v1
Experiments: ../SDP-sama/multiturn_8b_v3, _v4, _v6, _v7, _v8
CPU head: ../SDP-sama/event_head_cpu_v1
Dialogue diagnostic: ../SDP-sama/detector_guided_dialogue_v1
4B/8B comparison: ../SDP-sama/comparison_4b_8b/index.html
Final checks and handover: ../reports/shaheen/final_delivery_20261201
The fixed validation set cannot serve as a new unbiased final test. Additional
quality claims require independent videos and suitable human evidence/mask labels.

ONE-GPU OPERATION AND RECOVERY
Keep the external disk connected: .checkpoints/SAMA_8B points to
/media/basit/Backup Plus/SDP-models/SAMA_8B. Adapters and training caches also live
on that disk. The UI environment is ../.envs/cctvgpt; ML uses ../.envs/sama.

Only physical GPU 1 (UUID GPU-9ba92468-f5ae-abef-6a6a-603681f67102) runs models.
The shared ../logs/.pipeline.lock serializes ML operations. The UI service limits
its whole process tree to 14 GiB RAM, no swap, two CPU cores and nice 19.
GPU power is capped at 200 W and jobs stop at 75 C. The runtime cooling helper
sets GPU-1 fan targets to 100% during compute and restores automatic control at
idle. Actual reported RPM percentages may be below the requested target. GPU 0
is left available for the desktop and other user work.

run.sh starts/reuses a temporary root cooling service. After a reboot, launching
from a terminal may request administrator authentication for fan control. No
password is saved, and no permanent sudoers or boot-service change is installed.
If the helper is unavailable, historical results and annotation lookup work;
GPU jobs are blocked with a recovery message. Check:
  systemctl --user status sdp-cctvgpt
  systemctl status shaheen-gpu1-runtime-fans
  nvidia-smi -i GPU-9ba92468-f5ae-abef-6a6a-603681f67102

Stop the UI: systemctl --user stop sdp-cctvgpt
Restart after source changes, when no job is active:
  systemctl --user restart sdp-cctvgpt
The fan helper remains available for future jobs and returns the GPU to automatic
fan mode at idle. Services are not enabled automatically at boot. Opening saved
results or reference chat does not initialize CUDA. Batch resumption is optional:
  ./cctvgpt/run.sh --batch
All available annotated video batches are already complete; no batch is needed
for normal use. Do not launch unguarded training alongside interactive inference.

ACCOUNTS AND BACKUPS
The server binds to localhost. cctvgpt/var contains private SQLite state, uploads,
reports, jobs, local recovery mail and the session secret; do not package it in
source archives. Use SQLite's online backup API for a running database. Accounts
are local; recovery writes a single-use 30-minute reset link into var/outbox for
the workstation administrator. No external email service is configured.
CCTVGPT_DATA_DIR selects an isolated test workspace. Keep QA on a separate port.

VERIFICATION
CPU API tests (no CUDA):
  /home/basit/Downloads/SDP/.envs/cctvgpt/bin/python -m unittest discover -s cctvgpt/tests -p 'test_*.py' -q
Full browser acceptance uses an isolated database on port 8788:
  /home/basit/Downloads/SDP/.envs/cctvgpt/bin/python cctvgpt/tests/browser_final_acceptance.py
That script runs THREE real, serialized GPU-1 operations; do not point it at a
production workspace. --reuse-analysis ID repeats interface checks against its
already-completed QA V6 result. The final delivery records 61 API/unit tests,
59 data/training-safety tests, real V6 masks/chat and browser acceptance.

2 December 2026 — Fixed V6/V8 audit of all 171 available sources: V8 5/20 versus V6 4/20 on the previously reserved development set; both models falsely name violations on all 11 normal sources in natural answers. The 20-source holdout is consumed by this audit, without training or checkpoint selection. V8 remains unavailable for inference. See /model-evaluation/overview for the split table, all 342 model/video records, and CSV. Full findings: /home/basit/Downloads/SDP/SDP-sama/all_examples_8b_v8/findings.txt.

REVIEWING A POSSIBLE HARD-SHOULDER PASS
Open the shoulder check from a video's evidence page. New uploads matching a saved
calibration run the CPU vehicle-mask and tracking check automatically. For new
footage, mark the shoulder boundaries and travel direction on frame zero and run
the check. Mark painted islands separately. Each tracked sequence links to frames
showing the vehicles' relative positions. A vehicle can occupy the shoulder
without overtaking another vehicle.

Ask SAMA about a sequence to use those exact frames. The measurement checkbox
controls whether SAMA also receives the tracked vehicles' relative positions.
In ordinary chat, a general violation-type or fine question can use an
unambiguous measured pass. The possible category comes from the tracked
maneuver and the penalty comes from the project's Violations.xlsx. Model
generation records retain the evidence job, visual samples and catalog source.

The shoulder motion report at /model-evaluation/shoulder-pass-motion/report.html
compares results with the project's actor and time annotations. Of 15 shoulder
cases, 13 matched the annotated vehicle on the shoulder and six showed measured
passing motion. Four ordinary clips were assessable and clear, and two had
insufficient coverage. These videos were used during development.
