# Final video guide: three speakers, five minutes

| Speaker | Time | Segment | Page | Start link |
|---|---|---|---|---|
| 1 | 0:00–1:30 | Problem and design goals | Opening screen, then 1 · Learn | `/` |
| 2 | 1:30–3:30 | Interactive system walkthrough | 2 · Explore, then 3 · Experiment | `/?level=explore` |
| 3 | 3:30–5:00 | Architecture, insight and limitations | How it's built | `/?level=built` |

Add each start link to the address of the deployed site. The plain address `/` opens on the opening screen with the project name and our three names. The other two links skip it and go straight to their page.

How to read the scripts:

- **▶ On screen** lines say what to do with the mouse. Do it, then speak.
- Quoted lines are what you say.
- ⟨Angle brackets⟩ are names or numbers to fill in.

## Set up before you record

1. Open your start link on the deployed site and wait until the page has fully loaded.
2. Make the browser window about 1,400 px wide, so each page fits on roughly one screen.
3. Check that the **Developer view** switch at the top right is off.
4. Reload the tab just before recording. That resets the site to Sample 05, class "liver", the Grad-CAM map and ground truth on.
5. Speaker 1: before recording, click **Start** once and wait for page "1 · Learn" to load fully, so it opens quickly later. Then reload to get back to the opening screen.
6. Speaker 2: after reloading, wait until the map on the right has appeared before you start.
7. Speaker 3: after reloading, wait until the four timing boxes show numbers before you start.

## Speaker 1 · Problem and design goals (0:00–1:30)

**▶ On screen:** The opening screen: the project name with our three names under it. Do not click yet. Keep the mouse away from the text.

> Hi, I'm ⟨name⟩. With ⟨name⟩ and ⟨name⟩, this is SurgCLIP Explorer.

**▶ On screen:** Click **Start**. Page "1 · Learn" opens. Move the mouse slowly down the text under **The task**, in the left column.

> In keyhole surgery, the team only sees the patient through a camera. So the first thing any AI assistant has to get right is simple: what's in the picture? Which organs, which instruments?
>
> CLIP is a vision-language model that can take a shot at this with no surgical training at all. You write a sentence, like "a laparoscopic image showing the liver", and CLIP scores how well the image matches. That's called zero-shot recognition.

**▶ On screen:** Move the mouse to the small heatmap picture under **Why one static heatmap is not enough**, in the right column. As you ask each question, move down the four bold questions beside the picture.

> The usual way to explain a model like this is a heatmap, like this one. It looks convincing, but it leaves a lot out. How much is "red"? Is the liver even in the frame? Would another organ light up the same spot? And is any of this better than chance? A static picture can't tell you.

**▶ On screen:** Scroll down until the four boxes under **What we designed for** are in the middle of the screen. Point at each box, left to right, as you name it.

> So we designed for four things. Every color has a number: hover, and you get the value. You drive: you choose the frame, the class and the prompts, and the model answers live. It's honest by construction, so ground truth and chance level sit next to every result. And it has three levels that follow Bloom's taxonomy: learn the ideas, use the tool, then run your own experiment.

**▶ On screen:** Scroll down a little more, until the **How CLIP works** diagram is visible.

> The rest of this page explains CLIP itself, step by step. ⟨Speaker 2⟩ will show you the tool.

## Speaker 2 · Interactive system walkthrough (1:30–3:30)

**▶ On screen:** Click **2 · Explore** in the bar under the title. Wait for the chart on the left and the map on the right.

> Thanks, ⟨name⟩. This is Level 2, and this is a real frame from a gallbladder operation.

**▶ On screen:** Point at the chart on the left, **What CLIP ranks highest**. Run the mouse down the ticks and crosses in front of the class names. Then point at the sentence starting **Check:** under the chart.

> On the left is how CLIP ranks eleven structures. The ticks and crosses are the ground truth. Nine structures are really in this frame, and CLIP's top nine contains seven of them, which is about what a random ranking would get.

**▶ On screen:** Click anywhere on the second row of the chart, **✗ liver ligament**. Its dot turns blue and the map on the right redraws.

> Liver ligament is ranked second, and it isn't even in the frame. When I click it, the map on the right redraws right away, and it still has a bright red hotspot.

**▶ On screen:** Move the mouse onto the map and stop on the red patch in its top-left corner, inside the white square. Hold still for two seconds so the pop-up can be read.

> When I hover, I get the number behind the color, the grid cell, the raw score, and what's really at that spot. So red means "strongest in this map". It doesn't mean "it's here".

**▶ On screen:** Click **Attention**, next to "Grad-CAM", above the map. Then point at the red cell in the bottom-right corner of the map.

> This second map is CLIP's own attention. Three quarters of it lands on a single cell, and it stays the same whichever class I pick.

**▶ On screen:** Click the **▶** button just to the right of "Sample 05", near the top left.

> And if I move to a new frame, the ranking and the map update almost at once.

**▶ On screen:** Click **3 · Experiment** in the bar under the title. Click the **Start from** box at the top left and choose **Descriptive wordings**. Wait for the three number boxes on the right to change. Point at **Ranking quality**, then at **Could it be luck?** under the third box.

> Level 3 is where you run your own experiment. I'll swap the prompts for ones that describe each structure in plain words. The result updates by itself: ranking quality goes from 0.44 to 0.50, and the tool says that's suggestive, but not conclusive.

**▶ On screen:** Tick the box **Remove each class's fixed offset**, at the bottom of the left column. Point at **Ranking quality** again.

> Now I'll remove each prompt's fixed offset. That takes us to 0.67, above chance for the first time, and the tool now says it's unlikely to be luck.

**▶ On screen:** Click the **Developer view** switch at the top right. Scroll to the bottom of the page and click the bar **Developer view · prompts, benchmark and metrics** to open it.

> And with developer view on, every figure shows the code behind it. Over to ⟨Speaker 3⟩.

If you run over two minutes, drop the next-frame step.

## Speaker 3 · Architecture, insight and limitations (3:30–5:00)

**▶ On screen:** Click **How it's built** in the bar under the title. If the Developer view switch is still on, turn it off. Point at the diagram under **1 · The stack**: the browser box, the blue box, then the CLIP box.

> Thanks, ⟨name⟩. Here's how it's built.
>
> The whole site is one Python app. Streamlit serves the pages, Plotly draws the figures in your browser, and CLIP runs on the CPU in the same process, so there's no separate back end and no GPU.

**▶ On screen:** Point at the **Weights** box in the diagram.

> It's hosted on ⟨Streamlit Community Cloud⟩, and the weights, about four hundred megabytes, are downloaded once at start-up.

**▶ On screen:** Scroll to **2 · How fast it is, and why**. Point at the **Open a frame** box, then the **Switch class** box.

> We traded a little waiting up front for speed afterwards. Opening a frame takes about ⟨the number in the "Open a frame" box⟩, because we compute the heatmaps for all eleven classes in one go. After that, switching class is instant. And the hover values travel with the figure, so pop-ups never wait on the server.

**▶ On screen:** Scroll to **3 · What we learned**. Point at the **Default prompts** and **Random ranking** boxes. Then point at the top line of the chart, "connective tissue". Then point at the **Offsets removed** box.

> Here's what we learned. With the default prompts, CLIP ranks structures worse than chance: 0.44 against 0.56. But it isn't blind. Every prompt carries a fixed offset. "Connective tissue" scores high on every frame, whatever the image shows. Take that offset away, with no labels and no training, and ranking quality rises to 0.58.

**▶ On screen:** Scroll to **4 · What it cannot do**. Move the mouse down the five points as you name them.

> And there are real limits. It's zero-shot only. The heatmaps are a coarse seven-by-seven grid, and they're just as strong when a structure is absent as when it's there. The benchmark is only twenty-four frames. And this is a teaching tool, not a clinical one.
>
> Thanks for watching.

## Facts behind the scripts

Measured with the bundled frames on a CPU laptop, 2026-12-09. If you change a number in a script, check it against the site.

| Statement | Value on the site |
|---|---|
| Sample 05: structures present; how many are in CLIP's top nine | 9 present; 7 in the top nine; random 7.4 |
| Sample 05: second-ranked class | liver ligament, absent |
| Sample 05: attention on the most attended cell | 77% |
| Ranking quality, default prompts | 0.44 (random ranking 0.56) |
| Descriptive wordings | 0.50; 17 frames better, 7 worse; "suggestive, but not conclusive" |
| Descriptive wordings with the offset removed | 0.67; 22 frames better, 2 worse; "unlikely to be luck" |
| Default prompts with the offset removed | 0.58 |
| Heatmap peak relative to the frame's strongest class | 0.74 for present structures, 0.74 for absent ones |
| Start-up / open a frame / test new prompts (laptop) | about 3.8 s / 0.4 s / 1.8 s |

## Troubleshooting

- If the first page load is slow, the server is downloading the weights. Wait, then reload and start recording.
- If the site shows a "wake up" screen, click the button and wait a minute or two.
- If a map looks blank, open **Options** above the map and check that the opacity is above zero.
- A start link sets the state only on a fresh page load. Reload the tab to reset.
