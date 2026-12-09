# Implementation status

## Implemented

- Four pages, no sidebar: 1 · Learn, 2 · Explore, 3 · Experiment (the three Bloom's levels) and How it's built.
- Learn: the task, a static heatmap beside the questions it cannot answer, design goals, six CLIP ideas with a pipeline diagram, a live attention versus Grad-CAM pair, colour-reading notes, and a four-question quiz in a collapsed section.
- Explore: frame picker with optional upload, ground-truth switch, ranking chart with click-to-target, one hoverable map (Grad-CAM or attention), display options.
- Experiment: prompt presets and editor, live scoring on the 24 frames with chance level and a sign-test verdict, per-class and per-frame details, conclusion log with download.
- How it's built: stack diagram, timings measured live, the benchmark finding, limitations.
- Developer view on every figure: live source, live data, reproduction snippet.
- 24 bundled sample frames with ground truth.
- Real OpenCLIP RN50 `openai` checkpoint loading and local ignored cache.

## Out of scope

- Fine-tuning and any fine-tuned comparison. The checkpoint validator and its tests remain in the code but are not used by the interface.

## Not verified

- MPS and CUDA paths. CPU is the verified path.
- Hosted deployment. The site has only been run locally; see the README for what was checked towards deployment.
- The colour palettes have not been run through an automated colour-vision check.

## Verification record

Verified on 2026-10-31 in Conda environment `vlm`:

- Python 3.10.20; PyTorch 2.11.0; OpenCLIP 3.3.0; Streamlit 1.65.0.
- MPS unavailable and CUDA unavailable on this host; selected device: CPU.
- Dataset scan: 8,080 valid CholecSeg8k originals; mask patterns excluded.
- Unit/frontend-initial-state suite: 8 passed. One third-party `anyio` warning concerns a future pytest 10 rename; no project test failed.
- Real model smoke test: official cached OpenAI RN50 loaded, 11 finite scores returned, and Top-3 ranking validated.
- First-process measured timing on the selected frame: model plus prompt load 4,037.0 ms, preprocessing 2.9 ms, image inference 29.5 ms.
- Real liver CAM: target score 0.277491, activation/gradient shape `(1, 2048, 7, 7)`, 65.2 ms.
- Real grasper CAM: target score 0.265969, activation/gradient shape `(1, 2048, 7, 7)`, 62.6 ms.
- Both CAM scalar scores matched the corresponding ordinary inference scores within the smoke-test tolerance; mean absolute map difference was 0.124064.
- Streamlit upload integration via `AppTest`: no exceptions or warnings; prediction, chart, default liver CAM, and timing metrics rendered.
- Live Streamlit server: startup succeeded and `/_stcore/health` returned `ok`.
- Existing parent checkpoint plus exact metadata: compatibility validator returned `(True, "compatible")`; it is not enabled by default or copied into this project.

Timings are one measured run on this host, not real-time performance claims.

Verified on 2026-12-09 in Conda environment `vlm` (CPU), after the teaching levels were added:

- Plotly 7.2.0 added; other versions unchanged.
- Test suite: 30 passed, including Streamlit `AppTest` runs of all three levels with the real model.
- `scripts/smoke_test.py --with-gradcam` reproduced the 2026-10-31 values exactly: liver 0.277491, grasper 0.265969, mean absolute map difference 0.124064.
- Attention-pool read-out: weights sum to 1 and the recomputed embedding matches the encoder output.
- Browser check in headless Chrome: all three levels render, hovering a map shows the tooltip, and clicking a class in the score chart retargets the map.
- Benchmark with default prompts on the 24 sample frames: mean AP 0.44 (random 0.56), top-1 present 12% (random 45%), heatmap pointing 32% (random cell 28%).

Verified on 2026-12-09, towards deployment (before the interface was simplified):

- Test suite: 32 passed.
- Pinned requirements resolve for Linux x86-64, Python 3.10, with `torch 2.11.0+cpu`.
- A fresh weight download from the Hugging Face Hub (396 MB) loads and reproduces the cached checkpoint's scores.
- Peak memory with freshly downloaded weights: about 1.2 GB.
- Across the 24 sample frames, the Grad-CAM peak relative to the frame's strongest class averages 0.74 for present structures and 0.74 for absent ones.
- Descriptive wordings: mean AP 0.50, 17 frames better and 7 worse than the default prompts (sign test p = 0.06).

Verified on 2026-12-09 after the interface was simplified to four pages:

- Test suite: 32 passed, including `AppTest` runs of all four pages with the real model.
- Headless Chrome: each page renders; clicking a class row retargets the map; hovering shows the tooltip; the next-frame button updates scores and map.
- Descriptive wordings with the offset removed: mean AP 0.67, 22 frames better and 2 worse than the default prompts.
