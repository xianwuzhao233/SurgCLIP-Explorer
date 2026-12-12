# SurgCLIP Explorer

**An interactive explainer for zero-shot CLIP and Grad-CAM in surgical scenes**

ECE 525 final project (instructor: Jyotikrishna Dass)

**Team:** Xianwu Zhao, Yameng Ge, TzuChun Lin

| | |
|---|---|
| **Live website** | https://surgclip-explorer-7knu4ajvsvaksn5e3gwyj9.streamlit.app/ |
| **Demo video** | _link to be added_ |
| **Final report** | [report/surgclip_report.pdf](report/surgclip_report.pdf) |

![SurgCLIP Explorer, Explore page: the ranking of eleven classes with ground-truth marks (left) and a Grad-CAM map with an open hover tooltip (right)](report/figures/teaser.png)

*The Explore page on a CholecSeg8k frame. (A) page tabs; (B) frame controls; (C) CLIP's ranking with ground-truth marks; (D) map controls; (E) Grad-CAM map with a hover tooltip; (F) developer view.*

> [!CAUTION]
> A teaching and research prototype. It is not a medical device and must not be used for clinical decisions.

## Overview

CLIP can rank the organs and instruments in a surgical image without any surgical training, but its output is easy to misread: its scores look like probabilities and its heatmaps have no scale. SurgCLIP Explorer lets a newcomer use the pretrained CLIP RN50 model, zero-shot and unmodified, on laparoscopic cholecystectomy frames from CholecSeg8k and check every result against ground truth and chance. It has three levels, which follow Bloom's taxonomy, plus a page on how the site is built:

| Page | Bloom's stages | What you do |
|---|---|---|
| 1 · Learn | Remember, Understand | Learn the task, CLIP, and the difference between Grad-CAM and CLIP's attention pooling; answer four self-check questions. |
| 2 · Explore | Apply, Analyze | Pick one of 24 labelled frames or upload an image, click a class in the ranking, and hover its map for values, grid cell, rank, and the true structure. |
| 3 · Experiment | Evaluate, Create | Write your own prompts; they are scored on the 24 frames against the default prompts, a random ranking, and a sign test. Save a conclusion to a downloadable log. |
| How it's built | | The stack, latency measured live on the server, the main finding, and the limitations. |

A **Developer view** switch (top right) shows, under every figure, the source code that produced it, the live tensors, and a snippet that reproduces the numbers.

**What a user finds.** With the default prompts, CLIP ranks the structures below chance (mean average precision 0.44 against 0.56 for a random ranking), and a Grad-CAM map is as strong for an absent structure as for a present one. Each prompt carries a fixed score offset; removing it without labels brings the default prompts to 0.58, and descriptive class wordings then reach 0.67.

## Run it locally

These steps were tested on 2026-12-12 from a fresh clone with the Conda route on macOS (Apple silicon, CPU); the live deployment installs with the pip route on Linux. No GPU and no dataset download are needed; the 24 sample frames are in the repository.

1. Clone the repository.

   ```bash
   git clone https://github.com/xianwuzhao233/SurgCLIP-Explorer.git
   cd SurgCLIP-Explorer
   ```

2. Create the environment (Python 3.10). With Conda:

   ```bash
   conda env create -f environment.yml
   conda activate surgclip-explorer
   ```

   Or, in an existing Python 3.10 environment:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Start the app.

   ```bash
   streamlit run app.py
   ```

4. Open http://localhost:8501 in a browser and press **Start**.

The first start downloads the OpenAI CLIP RN50 weights (about 400 MB) into `model_cache/`, which needs network access and takes up to a few minutes; later starts reuse them. Opening a frame takes about half a second on a laptop CPU.

To run the test suite (33 tests, including end-to-end runs of all four pages with the real model):

```bash
python -m pytest -q
```

The seven end-to-end tests are skipped until the weights are in `model_cache/`, that is, until the app has been opened in a browser once.

If Python aborts with an OpenMP error (`libomp` / `OMP: Error #15`, seen in some Conda setups on macOS), prefix the command with `KMP_DUPLICATE_LIB_OK=TRUE`.

### Start links

Query parameters open a given state directly, for example
`/?level=explore&sample=sample_05&class=liver` or `/?level=experiment&preset=descriptive`.
Parameters: `level` (`learn`, `explore`, `experiment`, `built`), `sample` (`sample_01` to `sample_24`), `class`, `map=attention`, `preset` (`default`, `bare`, `photo`, `descriptive`), `dev=1`.

## How it works

```text
Frame ──► resize, centre crop 224×224 ──► CLIP RN50 image encoder ──► attention pool ──► image embedding
                                              │ layer4 activations          │ weights (7×7)         │
                                              ▼                             ▼                       ▼
                               Grad-CAM, one backward pass per class   attention map     cosine similarity with
                               (signed 7×7 grid for all 11 classes)                      11 prompt-ensemble embeddings
                                              │                             │                       │
                                              └─────────────► Plotly figures with hover values ◄────┘
                                                              in Streamlit (one Python process, CPU)
```

All model computation runs on the server in PyTorch; each map figure carries its hover values, so hovering needs no server call. Scores, all eleven Grad-CAM maps, and the attention weights are computed once per frame and cached, so switching class or map type does not rerun the model. Module-level details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Reproducing the report.** `python scripts/report_numbers.py` prints every number in the final report from the 24 bundled frames. The report source is in [report/](report/).

## Repository layout

```text
app.py                     Streamlit entry point
src/surgclip_explorer/     Model loading, Grad-CAM, attention read-out, metrics, figures
src/surgclip_explorer/ui/  The four pages and the teaching text
assets/samples/            24 CholecSeg8k frames with label maps
scripts/                   Report numbers, environment check, smoke test, sample builder
tests/                     Unit and Streamlit integration tests
report/                    Final report (LaTeX source, figures, PDF)
docs/                      Architecture notes and the demo-video guide
```

The full CholecSeg8k dataset is needed only to rebuild the samples (`SURGCLIP_DATASET_PATH=/path/to/CholecSeg8k python scripts/build_samples.py`); it is never written to.

## Limitations

- Zero-shot only: nothing is trained or fine-tuned, and CLIP RN50 ranks these structures near chance.
- The benchmark is 24 frames from 15 videos, and the preset prompts were written with these frames in view, so small differences are noise.
- Scores are cosine similarities, not probabilities; a red map region means "strongest in this map", not "the structure is here".
- The maps have 7×7 resolution, and the centre crop shows the model only the middle 56% of the frame width.

## Acknowledgments

**Model.** OpenAI CLIP RN50 ([Radford et al., 2021](https://arxiv.org/abs/2103.00020); weights released under the MIT license), loaded through [OpenCLIP](https://github.com/mlfoundations/open_clip) (MIT).

**Dataset.** The sample frames and label maps are from [CholecSeg8k](https://arxiv.org/abs/2012.12453) (Hong et al., 2020), which is built on [Cholec80](https://doi.org/10.1109/TMI.2016.2593957) (Twinanda et al., 2017) and distributed under CC BY-NC-SA 4.0. They are included here for non-commercial education only.

**Methods.** Grad-CAM ([Selvaraju et al., 2017](https://doi.org/10.1109/ICCV.2017.74)), implemented in this repository.

**Open-source libraries.** [PyTorch](https://pytorch.org) (BSD-3-Clause), [Streamlit](https://streamlit.io) (Apache-2.0), [Plotly](https://plotly.com/python/) (MIT), [NumPy](https://numpy.org) (BSD-3-Clause), [pandas](https://pandas.pydata.org) (BSD-3-Clause), [Pillow](https://python-pillow.org) (MIT-CMU), [Matplotlib](https://matplotlib.org) (colormaps; Matplotlib license), [PyYAML](https://pyyaml.org) (MIT), and [pytest](https://pytest.org) (MIT). Exact versions are pinned in [requirements.txt](requirements.txt).

**AI assistance.** Parts of the code and documentation were written with the help of Anthropic's Claude through Claude Code; the team reviewed and tested all of it.

We thank the course instructor and teaching assistants for their feedback on the midterm prototype.

## License

No software license has been chosen, so reuse permissions should not be inferred. Third-party models, data, and libraries remain under their own licenses, listed above.
