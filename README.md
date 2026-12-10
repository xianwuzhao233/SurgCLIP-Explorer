# SurgCLIP Explorer

**A small interactive site for learning how a vision-language model reads a surgical scene**

SurgCLIP Explorer is a Streamlit application that teaches zero-shot surgical scene recognition with pretrained CLIP RN50. It has four pages and no sidebar: learn the ideas, use the tool on real frames, test your own prompts against ground truth, and see how the site is built. Every map can be hovered for the numbers behind its colours.

The model is used zero-shot only. Nothing is trained or fine-tuned.

> [!CAUTION]
> This software is a research prototype. It is not a medical device and must not be used for clinical diagnosis, treatment, or decision-making.

## The four pages

| Page | Bloom's stages | What you do there |
|---|---|---|
| 1 · Learn (beginner) | Remember, Understand | Read the task, why one static heatmap is not enough, the design goals and six key ideas about CLIP. Switch the class under two live maps to see how attention differs from Grad-CAM. Four quiz questions are tucked into a collapsed section. |
| 2 · Explore (intermediate) | Apply, Analyze | Pick a frame, click a class in the ranking, and hover its map. Toggle between Grad-CAM and CLIP's own attention, and switch the ground truth on or off. |
| 3 · Experiment (advanced) | Create, Evaluate | Choose a starting point or edit the prompts. The scores on 24 labelled frames update by themselves, with chance level and a "could it be luck?" verdict. Save your conclusion to a downloadable log. |
| How it's built | | The stack, timings measured live on the server, one finding from the benchmark, and the limitations. |

## Key features

- **Hover for values.** Hovering a map shows the colour's value, the 7×7 cell behind it, its raw Grad-CAM value and rank, the attention share on that cell, the true label at that spot, and a plain-language reading.
- **A labelled colour scale under every map.** A single-hue palette and a 7×7 grid overlay are available under *Options*.
- **Two kinds of map.** Class-specific Grad-CAM, and the real attention weights of CLIP RN50's final pooling layer, which ignore the text prompt.
- **Click to retarget.** Clicking any class in the ranking redraws the map for it without rerunning the model.
- **Ground truth next to every result** for the 24 bundled frames. You can also use your own image.
- **Live prompt experiments**, scored against the default prompts and against a random ranking, with a sign test for noise.
- **Developer view**, a switch at the top right: the source of the functions behind each figure, the live tensors, and a snippet that reproduces the numbers.
- **Opening screen.** A plain visit starts on a title screen with the project name and the team; **Start** opens page 1. Start links skip it.
- **Start links** for demonstrations, for example `?level=explore&sample=sample_11&class=grasper&map=attention`. Parameters: `level` (`learn`, `explore`, `experiment`, `built`), `sample`, `class`, `map` (`attention`), `preset` (`default`, `bare`, `photo`, `descriptive`), `dev`.

## What the benchmark shows

Measured on the 24 bundled frames with the default prompts (CPU, 2026-12-09):

- Ranking quality (mean average precision) is 0.44. A random ranking scores 0.56 on the same frames.
- The top-ranked class is actually present in 12% of frames. A random pick would be right 45% of the time.
- The hottest Grad-CAM cell lies on the named structure in 32% of cases. A random cell would in 28%.

Zero-shot CLIP is therefore a weak recogniser of these structures, and its heatmaps are close to chance as localisers: across the frames, a heatmap is on average exactly as strong for an absent structure as for a present one. The site is built to let learners find this out and test remedies. Descriptive class wordings raise ranking quality to 0.50, removing each class's constant score offset raises the default prompts to 0.58, and the two together reach 0.67.

## System architecture

```text
User image
    │
    ▼
OpenCLIP RN50 preprocessing (resize, centre crop to 224 × 224)
    │
    ▼
CLIP RN50 image encoder ── cosine comparison with prompt ensemble
    │        │                             │
    │        │                             ▼
    │        │                     11 ranked class scores
    │        │
    │        └── attention-pool weights (7 × 7, class-agnostic)
    │
    └── each class score ── backward gradients ── layer4[-1] Grad-CAM (7 × 7, signed)
                                                   │
                                                   ▼
                              Plotly figures with a hover layer, in Streamlit
```

One forward pass and one backward pass per class give the signed 7×7 Grad-CAM grids for all 11 classes, so switching the class does not rerun the model. Only detached arrays are cached. Maps are drawn on the exact 224×224 centre-cropped view that CLIP receives.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the modules.

## Requirements

- Python 3.10.20
- PyTorch 2.11.0
- `open_clip_torch` 3.3.0
- Streamlit 1.65.0
- Plotly 7.2.0
- Network access on the first model load, unless the official RN50 checkpoint is already cached

The baseline was verified on CPU. CUDA remains supported through PyTorch. The shared adapter conservatively falls back to CPU when MPS is selected because CPU is the verified Grad-CAM path. RN50 inference and attribution do not require a discrete GPU, but CPU latency varies by machine.

## Installation

### Option A: Conda environment

```bash
git clone https://github.com/xianwuzhao233/SurgCLIP-Explorer.git
cd SurgCLIP-Explorer
conda env create -f environment.yml
conda activate surgclip-explorer
```

### Option B: Existing Python 3.10 environment

```bash
git clone https://github.com/xianwuzhao233/SurgCLIP-Explorer.git
cd SurgCLIP-Explorer
python -m pip install -r requirements.txt
```

The dependency list is intentionally limited to packages used by the application and tests; it is not an export of the larger research environment.

## Quick start

No dataset is needed. The bundled sample frames cover all three levels:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit and start at Level 1, or jump to any level from the bar at the top.

## Sample frames

`assets/samples/` holds 24 frames from 15 CholecSeg8k videos, each with a 224×224 label map of the view CLIP sees. Ground truth is computed on that view: a class counts as present when it covers at least 0.5% of it. The set was chosen by `scripts/build_samples.py` so that presence varies across frames; rerun that script against an external CholecSeg8k copy to rebuild it.

CholecSeg8k (Hong et al., arXiv:2012.12453) is distributed under CC BY-NC-SA 4.0. Confirm the terms on the dataset page before redistributing these frames.

## Deployment

The app is a single Streamlit process with the model inside it, so any host that runs Streamlit on CPU will do. On Streamlit Community Cloud:

1. Push the repository, including `assets/`, to GitHub.
2. At share.streamlit.io choose **Create app**, select the repository, branch `main` and file `app.py`.
3. Under **Advanced settings** choose Python 3.10, then deploy.

The first start downloads the CLIP weights (about 400 MB) from the Hugging Face Hub into `model_cache/`; later starts reuse them while the container lives. `requirements.txt` points pip at the CPU-only PyTorch wheels, which keeps the Linux install small.

Checked locally on 2026-12-09: the pinned requirements resolve for Linux x86-64 and Python 3.10 with `torch 2.11.0+cpu`; a fresh weight download gives the same scores as the cached checkpoint; peak memory after loading the model and analysing frames was about 1.2 GB. Streamlit's documentation listed a 2.7 GB memory limit per app as of February 2024 and says limits can change, so confirm the current figure. The deployment itself has not been tested.

## Dataset configuration

The full CholecSeg8k dataset is not needed to run the site. It is only needed to rebuild the bundled samples or to run the smoke test, and it stays outside this repository:

```bash
export SURGCLIP_DATASET_PATH=/absolute/path/to/CholecSeg8k
python scripts/build_samples.py
```

The default relative lookup is `../Data/CholecSeg8k`. The scripts never write into the dataset.

## Model weights

Model weights are not distributed in this repository. On first use, OpenCLIP downloads the official OpenAI RN50 checkpoint into the ignored `model_cache/` directory. Later runs reuse that cache. If an official legacy `RN50.pt` is already placed in `model_cache/`, the loader uses it directly with the OpenAI preprocessing metadata.

The first download requires network access and takes from seconds to a few minutes depending on the connection. The application never substitutes random or mock weights when loading fails.

## Usage

1. Start the application with `streamlit run app.py`. It opens on **1 · Learn**.
2. **2 · Explore:** step through the frames with the arrows, click a class in the ranking, and hover the map. Switch the map between Grad-CAM and Attention.
3. **3 · Experiment:** choose a starting point under *Start from*, or edit the templates and class wordings. Read the result on the right, then save your conclusion.
4. **How it's built:** the stack, live timings, the main finding and the limits.
5. Turn on **Developer view** at the top right to see the code and data behind each figure.

CLIP values are cosine similarities, not probabilities. A high rank does not establish that a structure is present, and a red area on a map means "strongest in this map", not "the structure is here".

## Reproducibility and tests

Run the automated suite:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python -m pytest -q
```

Inspect the environment and external dataset discovery:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/check_environment.py
```

Run real pretrained-model verification on one externally configured CholecSeg8k frame:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/smoke_test.py
KMP_DUPLICATE_LIB_OK=TRUE python scripts/smoke_test.py --with-gradcam
```

The smoke test checks real RN50 weight loading, exactly 11 finite scores, ordering, and independent liver/grasper gradient passes. It does not copy the selected image into the repository.

The verified development environment contains duplicate OpenMP runtimes, so the scripts set or document `KMP_DUPLICATE_LIB_OK=TRUE`, matching the parent research workflow. A clean environment containing one OpenMP runtime is preferable for extended experiments.

## Scope

Fine-tuning is out of scope for this project. `FineTunedCLIPAdapter` remains in the code as a checkpoint-compatibility validator with tests, but the interface does not load or mention it.

## Limitations

- Zero-shot CLIP ranks these structures no better than chance on the bundled benchmark (see above).
- The benchmark has 24 frames, and Level 3 tunes and tests on the same frames, so small differences are noise.
- CLIP cosine similarity is not a calibrated probability.
- Top-ranked classes are not guaranteed to be present in the image.
- The fixed ontology does not support open-ended surgical questions.
- RN50's final 7×7 spatial feature map limits CAM resolution.
- Center-crop preprocessing may omit structures near image boundaries.
- Grad-CAM is a diagnostic visualization, not a segmentation mask or causal explanation.
- The attention map is averaged over 32 heads and is often concentrated on one or two cells.
- Performance and failure modes have not been validated for clinical use.

## Project layout

```text
SurgCLIP-Explorer/
├── app.py                         # Streamlit entry point: title, page bar, dispatch
├── assets/samples/                # 24 sample frames with ground-truth label maps
├── configs/                       # Portable application and metadata configuration
├── src/surgclip_explorer/         # Inference, Grad-CAM, attention, metrics, figures
│   └── ui/                        # The four pages, shared state, teaching text
├── scripts/                       # Environment check, smoke test, sample and figure builders
├── tests/                         # Unit and Streamlit integration tests
├── docs/                          # Architecture, status, and demonstration guide
├── requirements.txt               # Verified minimal Python dependencies
└── environment.yml                # Reproducible Python 3.10 Conda environment
```

## License and citation

No software license has been selected for this repository. No `LICENSE` file is included, and reuse permissions should not be inferred. Third-party packages and pretrained weights remain subject to their own licenses and terms.

No DOI or archival software citation is available for this baseline. If citing the project in coursework, reference the repository URL and the commit SHA used for the experiment.
