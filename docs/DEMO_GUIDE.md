# Final video guide: three speakers, five minutes

| Speaker | Segment | Length | Page | Start link |
|---|---|---|---|---|
| 1 | Problem and design goals | about 1.5 min | 1 · Learn | `/` |
| 2 | Interactive system walkthrough | about 2.0 min | 2 · Explore, then 3 · Experiment | `/?level=explore` |
| 3 | Architecture, insight and limitations | about 1.5 min | How it's built | `/?level=built` |

Add each link to the address of the deployed site. Text in *[brackets]* is what to do on screen, not something to say.

## Before recording

- Open the deployed site once and wait until it has loaded, so the model is warm.
- Use a browser window about 1,400 px wide. Each page then fits on roughly one screen.
- Speaker 2: rehearse the clicks twice. If you run over two minutes, drop the next-frame step.
- Speaker 3: read the timings off your own screen. The values marked **⟨like this⟩** were measured on a laptop and will differ on the deployed site.

## Speaker 1 · Problem and design goals (about 1.5 min)

*[Page "1 · Learn". Stay at the top.]*

> Hi, I'm ⟨name⟩, and this is SurgCLIP Explorer.
>
> In keyhole surgery, the team only sees the patient through a camera. So the first thing any AI assistant has to get right is simple: what's in the picture? Which organs, which instruments?
>
> CLIP is a vision-language model that can have a go at this with no surgical training at all. You write a sentence, like "a laparoscopic image showing the liver", and CLIP scores how well the image matches. That's called zero-shot recognition.

*[Point at the static heatmap and the questions beside it.]*

> The usual way to explain a model like this is a heatmap, like this one. It looks convincing, but it leaves a lot out. How much is "red"? Is the liver even in the frame? Would another organ light up the same spot? And is any of this better than chance? A static picture can't tell you.

*[Scroll to "What we designed for".]*

> So we designed for four things. Every colour has a number: hover, and you get the value. You drive: you choose the frame, the class and the prompts, and the model answers live. It's honest by construction, so ground truth and chance level sit next to every result. And it has three levels that follow Bloom's taxonomy: learn the ideas, use the tool, then run your own experiment.
>
> ⟨Speaker 2⟩ will show you how it works.

## Speaker 2 · Interactive system walkthrough (about 2 min)

*[Page "2 · Explore". Sample 05 is already open.]*

> Thanks, ⟨name⟩. This is Level 2, and this is a real frame from a gallbladder operation.
>
> On the left is how CLIP ranks eleven structures. The ticks and crosses are the ground truth. Nine structures are really in this frame, and CLIP's top nine contains seven of them, which is about what a random ranking would get.

*[Click the "liver ligament" row.]*

> Liver ligament is ranked second, and it isn't even in the frame. When I click it, the map on the right redraws straight away, and it still has a bright red hotspot.

*[Hover over the map.]*

> When I hover, I get the number behind the colour, the grid cell, the raw score, and what's really at that spot. So red means "strongest in this map". It doesn't mean "it's here".

*[Click "Attention".]*

> This second map is CLIP's own attention. Three quarters of it lands on a single cell, and it stays the same whichever class I pick.

*[Click ▶ for the next frame.]*

> And if I move to a new frame, the ranking and the map update almost at once.

*[Click "3 · Experiment". Under "Start from" choose "Descriptive wordings".]*

> Level 3 is where you run your own experiment. I'll swap the prompts for ones that describe each structure in plain words. The result updates by itself: ranking quality goes from 0.44 to 0.50, and the tool says that's suggestive, but not conclusive.

*[Tick "Remove each class's fixed offset".]*

> Now I'll remove each prompt's fixed offset. That takes us to 0.67, above chance for the first time, and the tool now says it's unlikely to be luck.

*[Turn on "Developer view", top right.]*

> And with developer view on, every figure shows the code behind it. Over to ⟨Speaker 3⟩.

## Speaker 3 · Architecture, insight and limitations (about 1.5 min)

*[Page "How it's built", section 1.]*

> Thanks, ⟨name⟩. Here's how it's built.
>
> The whole site is one Python app. Streamlit serves the pages, Plotly draws the figures in your browser, and CLIP runs on the CPU in the same process, so there's no separate back end and no GPU. It's hosted on **⟨Streamlit Community Cloud⟩**, and the weights, about four hundred megabytes, are downloaded once at start-up.

*[Section 2.]*

> We traded a little waiting up front for speed afterwards. Opening a frame takes about **⟨0.4 seconds⟩**, because we compute the heatmaps for all eleven classes in one go. After that, switching class is instant. And the hover values travel with the figure, so tooltips never wait on the server.

*[Section 3. Point at the chart.]*

> Here's what we learned. With the default prompts, CLIP ranks structures worse than chance: 0.44 against 0.56. But it isn't blind. Every prompt carries a fixed offset. "Connective tissue" scores high on every frame, whatever the image shows. Take that offset away, with no labels and no training, and ranking quality rises to 0.58.

*[Section 4.]*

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
| Start-up / open a frame / test new prompts | about 3.8 s / 0.4 s / 1.8 s |

## Troubleshooting

- If the first page load is slow, the server is downloading the weights. Wait, then start recording.
- If a map looks blank, open **Options** and check that the opacity is above zero.
- A start link sets the state only on a fresh page load. Reload the tab to reset.
