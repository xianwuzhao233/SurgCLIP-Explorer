"""Recompute every number quoted in report/surgclip_report.tex from the bundled frames.

Run from the project root:

    KMP_DUPLICATE_LIB_OK=TRUE python scripts/report_numbers.py

It needs the cached RN50 weights and the 24 sample frames, uses only functions from
``src/surgclip_explorer`` and writes nothing. Timings depend on the machine.
"""
from __future__ import annotations

import os
import platform
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image

from surgclip_explorer import evaluation, explain
from surgclip_explorer.classifiers import PromptSet, ZeroShotCLIPAdapter
from surgclip_explorer.config import PROMPT_TEMPLATES, SURGICAL_CLASSES, load_config
from surgclip_explorer.samples import load_sample_set
from surgclip_explorer.ui.content import DESCRIPTIVE_WORDINGS

REPEATS = 5
PRESETS = {
    "default": (PROMPT_TEMPLATES, SURGICAL_CLASSES),
    "bare class name": (["{}"], SURGICAL_CLASSES),
    "a photo of {}": (["a photo of {}"], SURGICAL_CLASSES),
    "descriptive": (PROMPT_TEMPLATES, DESCRIPTIVE_WORDINGS),
}


def spread(values: list[float]) -> str:
    return f"median {statistics.median(values):.2f} (min {min(values):.2f}, max {max(values):.2f})"


def main() -> None:
    config = load_config()
    start = time.perf_counter()
    adapter = ZeroShotCLIPAdapter(config.model_name, config.pretrained, config.device, config.model_cache_dir)
    first_load = time.perf_counter() - start
    samples = load_sample_set()
    images = [Image.open(sample.image_path).convert("RGB") for sample in samples.samples]
    presence = np.stack([sample.present_mask for sample in samples.samples])
    videos = [sample.source.split("/")[0] for sample in samples.samples]

    import open_clip
    import plotly
    import streamlit
    import torch

    print("== Environment ==")
    print(f"python {platform.python_version()} · torch {torch.__version__} · open_clip {open_clip.__version__} · "
          f"streamlit {streamlit.__version__} · plotly {plotly.__version__}")
    print(f"machine {platform.machine()} · {os.cpu_count()} logical cores · device {adapter.device}")
    total = sum(p.numel() for p in adapter.model.parameters()) / 1e6
    visual = sum(p.numel() for p in adapter.model.visual.parameters()) / 1e6
    print(f"parameters: {total:.1f} M in total, {visual:.1f} M in the image encoder")
    print(f"frames {len(images)} from {len(set(videos))} videos · classes present per frame: "
          f"min {presence.sum(1).min()}, mean {presence.sum(1).mean():.2f}, max {presence.sum(1).max()}")
    print("frames in which each class is present:", dict(zip(SURGICAL_CLASSES, presence.sum(0).tolist())))

    # --- Scenario 1: Sample 05 ---------------------------------------------------------------
    print("\n== Scenario 1 · Sample 05 ==")
    index = [sample.sample_id for sample in samples.samples].index("sample_05")
    sample, image = samples.samples[index], images[index]
    bank = adapter.default_bank.class_embeddings.cpu().numpy()
    scores = adapter.embed_image(image).cpu().numpy() @ bank.T
    order = np.argsort(-scores)
    for rank, c in enumerate(order, start=1):
        print(f"  {rank:2d} {SURGICAL_CLASSES[c]:24s} {scores[c]:.4f} {'present' if presence[index, c] else 'ABSENT'}")
    count = int(presence[index].sum())
    print(f"  spread {scores.max() - scores.min():.4f} · present {count} · in top {count}: "
          f"{int(presence[index, order[:count]].sum())} · random {count * count / len(SURGICAL_CLASSES):.1f}")
    cams = adapter.gradcam_multi(image, adapter.text_embeddings).raw_cams
    liver, ligament = SURGICAL_CLASSES.index("liver"), SURGICAL_CLASSES.index("liver ligament")
    print(f"  hottest cell: liver {explain.hottest_cell(cams[liver])}, liver ligament {explain.hottest_cell(cams[ligament])} · "
          f"correlation of the two signed grids r = {np.corrcoef(cams[liver].ravel(), cams[ligament].ravel())[0, 1]:.2f}")
    attention = adapter.attention_pool(image)
    row, col = explain.hottest_cell(attention.weights)
    print(f"  attention: {100 * attention.weights[row, col]:.0f}% on cell (row {row + 1}, col {col + 1}); cells above the "
          f"even split: {int((attention.weights > attention.uniform_weight).sum())}; heads {attention.num_heads}; "
          f"reproduces embedding: {attention.reproduces_embedding}")

    # --- Map statistics over the 24 frames ---------------------------------------------------
    print("\n== Map statistics · 24 frames ==")
    hits, chance, peak_present, peak_absent, correlations, attention_peaks, attention_cells = [], [], [], [], [], [], []
    for sample, image, present in zip(samples.samples, images, presence):
        cams = adapter.gradcam_multi(image, adapter.text_embeddings).raw_cams
        labels = sample.load_labels()
        peaks = np.clip(cams, 0.0, None).reshape(len(SURGICAL_CLASSES), -1).max(axis=1)
        relative = peaks / peaks.max()
        for c, is_present in enumerate(present):
            (peak_present if is_present else peak_absent).append(float(relative[c]))
            if is_present:
                hit, base = evaluation.pointing_check(cams[c], labels, c)
                hits.append(hit)
                chance.append(base)
        matrix = np.corrcoef(cams.reshape(len(SURGICAL_CLASSES), -1))
        correlations.append(float(matrix[np.triu_indices(len(SURGICAL_CLASSES), k=1)].mean()))
        weights = adapter.attention_pool(image).weights
        attention_peaks.append(float(weights.max()))
        attention_cells.append(explain.hottest_cell(weights))
    print(f"  pointing: hit {np.mean(hits):.3f} vs random cell {np.mean(chance):.3f} (n = {len(hits)} present pairs)")
    print(f"  peak relative to the frame's strongest map: present {np.mean(peak_present):.3f} (n = {len(peak_present)}), "
          f"absent {np.mean(peak_absent):.3f} (n = {len(peak_absent)})")
    print(f"  mean pairwise correlation between class maps: {np.mean(correlations):.2f} "
          f"(range {min(correlations):.2f} to {max(correlations):.2f})")
    print(f"  attention peak: {100 * min(attention_peaks):.0f}% to {100 * max(attention_peaks):.0f}% · "
          f"distinct peak cells: {sorted(set(attention_cells))}")

    # --- Scenario 2: prompt presets ----------------------------------------------------------
    print("\n== Scenario 2 · prompt presets ==")
    embeddings = np.stack([adapter.embed_image(image).cpu().numpy() for image in images])

    def score(class_embeddings: np.ndarray, centre: bool) -> np.ndarray:
        raw = embeddings @ class_embeddings.T
        return raw - raw.mean(axis=0) if centre else raw

    def score_held_out(class_embeddings: np.ndarray) -> np.ndarray:
        """Offsets for each frame estimated only from frames of the other videos."""
        raw = embeddings @ class_embeddings.T
        result = np.empty_like(raw)
        for n, video in enumerate(videos):
            others = [m for m, other in enumerate(videos) if other != video]
            result[n] = raw[n] - raw[others].mean(axis=0)
        return result

    baseline = evaluation.evaluate_scores(score(bank, False), presence)
    frame_chance = np.array([evaluation.chance_average_precision(int(p.sum()), len(p)) for p in presence])
    print(f"  random ranking: AP {baseline.chance_ap:.3f} · top pick present {baseline.chance_top1:.3f} "
          f"({baseline.chance_top1 * len(images):.1f} of {len(images)} frames)")
    for name, (templates, wordings) in PRESETS.items():
        encoded = adapter.encode_prompt_set(PromptSet(name, tuple(templates), tuple(wordings))).class_embeddings.cpu().numpy()
        for label, values in (("as scored", score(encoded, False)), ("offsets removed", score(encoded, True)),
                              ("offsets from other videos", score_held_out(encoded))):
            result = evaluation.evaluate_scores(values, presence)
            versus = evaluation.compare(baseline, result)
            margin = result.frame_ap - frame_chance
            above, below = int((margin > 1e-9).sum()), int((margin < -1e-9).sum())
            print(f"  {name:16s} {label:26s} AP {result.mean_ap:.3f} · top pick present {int(result.frame_top1.sum()):2d}/24 · "
                  f"vs default: better/worse/same {versus.wins}/{versus.losses}/{versus.ties} (p = {versus.p_value:.4f}) · "
                  f"vs the frame's chance AP: above/below {above}/{below} (p = {evaluation.sign_test_p(above, below):.4f})")
    raw = score(bank, False)
    means = raw.mean(axis=0)
    high, low = int(np.argmax(means)), int(np.argmin(means))
    print(f"  class averages: highest {SURGICAL_CLASSES[high]} {means[high]:.3f}, lowest {SURGICAL_CLASSES[low]} {means[low]:.3f}, "
          f"gap {means[high] - means[low]:.3f} · mean spread within a frame {(raw.max(1) - raw.min(1)).mean():.3f}")
    top = raw.argmax(axis=1)
    print("  top pick with the default prompts:", {SURGICAL_CLASSES[c]: int(n) for c, n in zip(*np.unique(top, return_counts=True))},
          f"· {SURGICAL_CLASSES[high]} is present in {int(presence[:, high].sum())} frames")

    # --- Latency -----------------------------------------------------------------------------
    print(f"\n== Latency · {REPEATS} repetitions each ==")
    from surgclip_explorer.ui import built
    from surgclip_explorer.ui.common import compute_analysis

    loads = [first_load]
    for _ in range(REPEATS - 1):
        start = time.perf_counter()
        ZeroShotCLIPAdapter(config.model_name, config.pretrained, config.device, config.model_cache_dir)
        loads.append(time.perf_counter() - start)
    print(f"  start-up (load weights, encode 55 sentences), s: {spread(loads)}")
    frame, stages = [], {}
    compute_analysis(adapter, images[index], adapter.default_bank)  # warm-up
    for _ in range(REPEATS):
        analysis = compute_analysis(adapter, images[index], adapter.default_bank)
        frame.append(sum(analysis.timings_ms.values()) / 1000.0)
        for stage, value in analysis.timings_ms.items():
            stages.setdefault(stage, []).append(value)
    print(f"  open a frame, s: {spread(frame)}")
    print("   ", " · ".join(f"{stage}: {statistics.median(values):.0f} ms" for stage, values in stages.items()))
    prompts = []
    for repeat in range(REPEATS):
        variant = PromptSet(f"timing {repeat}", tuple(PROMPT_TEMPLATES), tuple(DESCRIPTIVE_WORDINGS))
        start = time.perf_counter()
        encoded = adapter.encode_prompt_set(variant).class_embeddings.cpu().numpy()
        evaluation.evaluate_scores(score(encoded, False), presence)
        prompts.append(time.perf_counter() - start)
    print(f"  test a new prompt set (encode 55 sentences, score 24 frames), s: {spread(prompts)}")
    start = time.perf_counter()
    np.stack([adapter.embed_image(image).cpu().numpy() for image in images])
    print(f"  embed the 24 benchmark frames (once per server), s: {time.perf_counter() - start:.2f}")
    try:
        payload = built.measure(adapter, samples)
        print(f"  one map figure with its hover values: {payload['payload_kb']:.0f} KB")
    except Exception as exc:  # the size is informative only
        print(f"  map figure size not measured ({type(exc).__name__}: {exc})")

if __name__ == "__main__":
    main()
