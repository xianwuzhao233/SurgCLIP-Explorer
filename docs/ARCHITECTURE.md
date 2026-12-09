# Architecture

## Components

Core (`src/surgclip_explorer/`):

- `config.py`: canonical 11-class ontology, default prompt templates, environment-aware paths.
- `data_loader.py`: safe upload decoding and exact CholecSeg8k frame discovery.
- `model_loader.py`: device selection and OpenCLIP RN50 loading.
- `classifiers.py`: `PromptSet` and `TextBank` (the text side), the zero-shot adapter, and the fine-tuned checkpoint validator (not used by the interface).
- `gradcam.py`: one forward pass and one backward pass per target, signed 7×7 grids, scaling and upsampling.
- `attention.py`: reads the weights of the final attention-pooling layer.
- `preprocessing.py`: CLIP's centre-crop geometry for images and label masks.
- `samples.py`: the bundled sample frames and their ground truth.
- `evaluation.py`: average precision, its exact chance level, AUC, sign test, and the heatmap pointing check.
- `explain.py`: turns map values into hover numbers and plain-language lines.
- `figures.py`: Plotly builders. Each figure carries its hover layer and scale legend.
- `visualization.py`: static PIL overlay, kept for scripted exports.

Interface (`src/surgclip_explorer/ui/`):

- `content.py`: all teaching text, glossary and quiz, kept short.
- `common.py`: session state, caches, the frame picker, the developer-view panel.
- `learn.py`, `explore.py`, `experiment.py`: one module per level.
- `built.py`: stack diagram, live timing, the benchmark finding, limitations.

Every page module exposes one `render` function. `app.py` draws the title, the Developer view switch and the four-page bar, then calls the current page. There is no sidebar.

## Model contract

`ZeroShotCLIPAdapter` uses OpenCLIP RN50 with the OpenAI checkpoint. `encode_prompt_set` embeds every prompt, averages per class and renormalises. `embed_image` returns a unit-length image embedding, so scores are plain cosine similarities. Ordinary inference runs under `torch.no_grad()`.

## Maps

**Grad-CAM.** A temporary forward hook on `visual.layer4[-1]` stores the activation and a tensor hook collects one gradient per backward pass. The scalar for each class is its cosine similarity. The raw map is the channel sum of activations weighted by spatially averaged gradients, and is kept signed. For display, negative cells are clipped to zero and the rest are divided by a peak: the map's own, or the largest peak among the 11 classes when the shared scale is selected. A map with no positive cell raises an error instead of being drawn.

**Attention pool.** CLIP RN50 ends with one multi-head attention layer whose query is the mean of the 49 spatial features. `attention.py` captures that layer's input, repeats its computation with `need_weights=True`, and checks that the recomputed output equals the encoder's embedding. The 49 spatial weights plus the mean-token weight sum to 1.

Both maps are 7×7. They are upsampled bilinearly to 224×224 and drawn over the same centre-cropped view the model received.

## Hover layer

Each image figure is a Plotly `Image` trace under a `Heatmap` trace of 56×56 blocks (4×4 pixels each). The heatmap carries the colour, the colour bar, and per-block `customdata` for the tooltip. On the plain view its colour scale is transparent, so it supplies hover text only. Map opacity is a trace property, so changing it does not touch the model.

## Caching

`st.cache_resource` owns the loaded adapter, the sample manifest and the benchmark image embeddings. A session cache keyed by image SHA-256 and model identity holds the analysis for each image: scores, raw Grad-CAM for all classes, and attention. Encoded prompt sets are cached by their hash. Widget values that must survive a change of level are listed in `PERSISTENT_KEYS`.

## Ground truth and benchmark

`scripts/build_samples.py` crops each CholecSeg8k watershed mask with the model-view geometry and stores a 224×224 class-index map. Presence means at least 0.5% of that view. Level 3 re-scores all 24 frames from cached image embeddings whenever the prompts change, so only the text has to be re-encoded.
