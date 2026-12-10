"""All teaching text for the site, kept short on purpose."""
from __future__ import annotations

PROJECT_NAME = "SurgCLIP Explorer"
PROJECT_SUBTITLE = "Interactive Surgical Scene Recognition and Class-Specific Grad-CAM"
TEAM = ("Xianwu Zhao", "Yameng Ge", "TzuChun Lin")

PAGES = ("learn", "explore", "experiment", "built")

PAGE_META = {
    "learn": {
        "label": "1 · Learn",
        "strip": "**Level 1 · Beginner** — *Remember & Understand.* Define the task and the key ideas, and explain what the two maps show.",
    },
    "explore": {
        "label": "2 · Explore",
        "strip": "**Level 2 · Intermediate** — *Apply & Analyze.* Use the tool on real frames: compare what CLIP ranks, where it looks, and what is really there.",
    },
    "experiment": {
        "label": "3 · Experiment",
        "strip": "**Level 3 · Advanced** — *Create & Evaluate.* Write your own prompts and judge them against ground truth.",
    },
    "built": {
        "label": "How it's built",
        "strip": "The technical stack, how fast it is and why, one thing we learned, and what it cannot do.",
    },
}

# --- Level 1 -------------------------------------------------------------------------------

TASK_TEXT = """
In keyhole surgery the team sees the patient only through a camera. **Surgical scene recognition**
asks a model which organs and instruments are in each frame.

**CLIP** is a vision-language model that can attempt this *zero-shot*: you describe a structure in a
sentence, and it scores how well the image matches, with no surgical training at all.

Getting this right is the first building block for software that supports surgeons, helps trainees
review operations, and spares researchers from labelling thousands of frames by hand. Can CLIP's
scores and heatmaps be trusted? This site lets you check.
"""

STATIC_QUESTIONS = [
    ("How much is “red”?", "Hover any map for the number behind the colour."),
    ("Is the structure really there?", "Switch on the ground truth for every sample frame."),
    ("Would another class light up the same spot?", "Click a class and the map redraws at once."),
    ("Is this better than chance, and could different words do better?", "Test your own prompts on 24 labelled frames."),
]

DESIGN_GOALS = [
    ("Every colour has a number", "A labelled scale under each map, and values on hover."),
    ("You drive", "Pick the frame, the class and the prompts. The model answers live."),
    ("Honest by construction", "Ground truth and chance level sit next to every result."),
    ("Three levels", "Learn the ideas, use the tool, then run your own experiment."),
]

CLIP_IDEAS = [
    ("Two encoders, one space", "An image encoder (ResNet-50) and a text encoder each output 1,024 numbers: an arrow in the same space."),
    ("Contrastive pre-training", "CLIP saw about 400 million web images with captions and learned to point each image and its caption the same way."),
    ("Cosine similarity", "The score is the cosine of the angle between the image arrow and the text arrow. It is not a probability."),
    ("Zero-shot with prompts", "Write a sentence per class and rank the classes by score. Each class here uses five wordings, averaged."),
    ("Attention pooling", "The image becomes a 7×7 grid of features. One attention layer decides how much each of the 49 cells counts."),
    ("Domain gap", "Web photos rarely show the inside of an abdomen, so expect close scores and mistakes."),
]

PIPELINE_DOT = """
digraph clip {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#F3F7F9", color="#c2c2c2", fontname="Helvetica", fontsize=11, margin="0.14,0.08"];
  edge [color="#666666", arrowsize=0.7];
  frame [label="Surgical frame\\n(centre crop 224 × 224)"];
  resnet [label="Image encoder\\n7 × 7 grid of features"];
  pool [label="Attention pool\\n49 cells → 1 embedding"];
  prompts [label="5 sentences × 11 classes"];
  textenc [label="Text encoder"];
  cos [label="Cosine similarity\\n11 scores, ranked", fillcolor="#cce3fd"];
  frame -> resnet -> pool -> cos;
  prompts -> textenc -> cos;
}
"""

MAP_NOTES = {
    "attention": "**Attention pool.** CLIP's own weights: how much each cell feeds the image summary. It never reads the prompt, so it is the same for every class.",
    "gradcam": "**Grad-CAM.** A separate explanation: which cells raise the score for *this* class. Change the class and it changes.",
}

COLOR_READING = [
    "**Colour means how much, not what.** Warm colours are high, cool colours are low. The bar under each map turns a colour into a number.",
    "**Red is not “it's here”.** Every map is scaled to its own peak, so something is always red, even for a structure that is absent.",
    "**The map is coarse.** Its real resolution is 7×7 cells; the smooth look comes from blending neighbours.",
]

CLASS_GLOSSARY = {
    "abdominal wall": "The inner lining of the belly wall, at the edge of the view.",
    "liver": "The large, smooth, red-brown organ. The gallbladder sits under it.",
    "gastrointestinal tract": "Stomach and intestine next to the operating field.",
    "fat": "Yellow fatty tissue around the organs.",
    "grasper": "An instrument with jaws that holds and pulls tissue.",
    "connective tissue": "Thin fibrous tissue the surgeon divides to expose what lies beneath.",
    "cystic duct": "The small tube that drains the gallbladder; it is clipped and cut.",
    "L-hook electrocautery": "A hook-shaped instrument that cuts and seals with heat.",
    "gallbladder": "The pear-shaped sac that stores bile: the organ being removed.",
    "hepatic vein": "A vein that carries blood out of the liver.",
    "liver ligament": "A band of tissue attaching the liver to the abdominal wall.",
}

QUIZ = [
    {
        "level": "remember",
        "question": "What was CLIP trained on?",
        "options": [
            "Surgical videos labelled by surgeons",
            "About 400 million image–caption pairs from the web",
            "The labelled frames used on this site",
        ],
        "answer": 1,
        "why": "CLIP learned from web image–caption pairs. It never saw these labelled frames.",
    },
    {
        "level": "remember",
        "question": "“Zero-shot” recognition means:",
        "options": [
            "The model makes zero mistakes",
            "Classes are described in sentences, with no training on labelled examples of them",
            "The model was trained on zero images",
        ],
        "answer": 1,
        "why": "The classes are defined by text at test time. No labelled examples are used.",
    },
    {
        "level": "understand",
        "question": "A frame scores 0.28 for “liver”. What does that tell you?",
        "options": [
            "There is a 28% chance the liver is in the frame",
            "The liver covers 28% of the frame",
            "Only how similar the image is to the liver prompts, compared with the other classes",
        ],
        "answer": 2,
        "why": "It is a cosine similarity, not a probability or an area. Compare it with the other ten scores.",
    },
    {
        "level": "understand",
        "question": "You change the class from “liver” to “grasper”. Which map changes?",
        "options": ["Both maps", "Only the attention map", "Only the Grad-CAM map"],
        "answer": 2,
        "why": "Attention happens inside the image encoder and never reads the prompt. Grad-CAM starts from the class score.",
    },
]

SOURCES = [
    "Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021. arXiv:2103.00020",
    "Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, 2017. arXiv:1610.02391",
    "Hong et al., *CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy Based on Cholec80*, 2020. arXiv:2012.12453",
    "Anderson & Krathwohl (eds.), *A Taxonomy for Learning, Teaching, and Assessing* (revised Bloom's taxonomy), 2001.",
]

# --- Level 3 -------------------------------------------------------------------------------

DESCRIPTIVE_WORDINGS = [
    "the abdominal wall, pale pink muscle lining the belly",
    "the liver, a large smooth dark red-brown organ",
    "the intestine or stomach, pink tubular bowel",
    "yellow fatty tissue",
    "a metal surgical grasper instrument with jaws",
    "thin white fibrous connective tissue",
    "the cystic duct, a thin tube near the gallbladder",
    "a metal hook-shaped electrocautery instrument",
    "the gallbladder, a green-grey sac under the liver",
    "a dark blue vein on the liver surface",
    "a pale band-like ligament attached to the liver",
]

# --- How it's built ------------------------------------------------------------------------

STACK_DOT = """
digraph stack {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#F3F7F9", color="#c2c2c2", fontname="Helvetica", fontsize=11, margin="0.16,0.10"];
  edge [color="#666666", arrowsize=0.7, fontname="Helvetica", fontsize=10, fontcolor="#666666"];
  browser [label="Your browser\\nStreamlit + Plotly\\n(hover happens here)"];
  server [label="One Python app\\nStreamlit server + caches", fillcolor="#cce3fd"];
  model [label="CLIP RN50, same process\\nPyTorch + OpenCLIP, CPU only"];
  weights [label="Weights, about 400 MB\\ndownloaded once at start-up"];
  browser -> server [label="  click  "];
  server -> browser [label="  figure + hover values  "];
  server -> model [label="  image, prompts  "];
  model -> server [label="  scores, maps  "];
  weights -> model;
}
"""

STACK_POINTS = [
    "**Front end:** Streamlit pages, with Plotly figures drawn in the browser.",
    "**Back end:** none to speak of. The model runs inside the same Python process, on CPU.",
    "**Hosting:** one deployable app. Weights download once at start-up and stay in memory.",
]

TRADEOFFS = [
    "**Pay once per frame.** Heatmaps for all 11 classes are computed when a frame opens, so switching class is instant.",
    "**Bigger figures, instant hover.** Hover values travel with the figure, so tooltips never wait on the server.",
]

LIMITATIONS = [
    "**Zero-shot only.** CLIP never saw surgical training data, and its rankings here are close to chance.",
    "**Heatmaps do not show presence.** They are just as strong for absent structures as for present ones.",
    "**Coarse maps.** A 7×7 grid cannot outline thin structures.",
    "**Small benchmark.** 24 frames, tuned and tested on the same frames, so small gains may be luck.",
    "**Not a clinical tool.** Nothing here is validated for patient care.",
]
