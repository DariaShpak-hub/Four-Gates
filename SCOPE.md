# Scope — camera explainer for scientific visualizations

Point your camera at a complex scientific visualization — a chart, plot, graph,
heatmap, diagram, micrograph, gel — and get a clear, honest, jargon-free
explanation of what it shows. Powered by Claude's vision model.

> This is a standalone app that lives alongside the Four-Gate engine in this repo;
> it shares no code with it.

## What it does

Given one image, it returns a layered plain-language read with six fixed sections:

1. **In one sentence** — the whole visual in a single sentence.
2. **What kind of visualization** — the visual type, axes, colors, legend, units.
3. **What it's measuring** — the variables and what's being compared.
4. **What it shows** — the 2–5 most important patterns, tied to features you can see.
5. **The takeaway** — the bottom line for a non-expert, and why it matters.
6. **Read with care** — honest caveats: what's ambiguous, unreadable, or easy to
   misread, and what the chart does *not* let you conclude.

It reads the actual pixels — axes, labels, error bars, annotations — and is
explicit when something is blurry, cut off, or unreadable rather than inventing
trends.

## Layout

```
viz_analyzer.py   The engine. Image + settings in → explanation out.
                  analyze() (full) and analyze_stream() (incremental). No UI.
viz_app.py        Streamlit UI: camera capture, file upload, OR a built-in
                  example, audience picker, optional focus question, streamed answer.
viz_cli.py        Headless / scriptable path over the same engine.
```

## Setup

```bash
pip install -r requirements-viz.txt
```

Provide Anthropic credentials one of two ways:

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # an API key, or
ant auth login                            # an OAuth profile the SDK reads automatically
```

## Run

**Camera / upload UI** (works on desktop and mobile browsers):

```bash
streamlit run viz_app.py
```

**Command line:**

```bash
python viz_cli.py path/to/figure.png
python viz_cli.py chart.jpg --audience kid
python viz_cli.py plot.png --focus "what does the shaded band mean?"
```

## Options

| Setting   | Values | Meaning |
|-----------|--------|---------|
| Audience  | `kid`, `general`, `student`, `new_expert` | How much prior knowledge the explanation assumes. |
| Focus     | free text | An extra question answered inside the most relevant section. |
| Model     | env `VIZ_MODEL` (default `claude-opus-5`) | The vision model to use. |

## Built-in examples

The **✨ Examples** tab in the app offers a couple of well-known complex
visualizations to try without a chart of your own (Brookings' extreme-poverty
distribution and Google's Music Timeline streamgraph). These are fetched from
their source URLs on click and shown with attribution — they are not bundled
into the repo. A camera photo or upload always takes precedence over a selected
example.

## Notes

- Supported image types: PNG, JPEG, GIF, WebP.
- The camera path returns PNG; the upload path infers type from the filename.
- API and network errors are surfaced, not swallowed. A safety refusal shows a
  clear notice instead of a broken response.
