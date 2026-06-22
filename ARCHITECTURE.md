# Four-Gate System — Architecture Map

Everything built for this engine, and how the pieces connect. ~1,500 lines of Python across three
layers, plus a validation benchmark and a pre-registration. One rule runs through all of it:
**structure and attribution are separate axes, and topology never infers attribution.**

```
                          ┌─────────────────────────────────────────┐
                          │            fourgate_core.py              │   THE ENGINE (336 lines)
                          │  build_networks · metrics (E,Q,P,λ2,     │   domain-agnostic.
                          │  CrossBloc) · gate1 gate2_z gate3_its     │   dataframes + cfg in,
                          │  gate4 · h2_concentration · h3_pairs ·    │   results + figures out.
                          │  make_figures · make_heatmaps             │
                          └───────────────┬───────────────────────────┘
                                          │ imported by everything below
        ┌─────────────────────────────────┼─────────────────────────────────┐
        │                                 │                                 │
┌───────────────┐                 ┌───────────────┐                 ┌───────────────┐
│   app.py      │                 │matrix_adapter │                 │  app_live.py  │
│ FORWARD-NET   │                 │   .py         │                 │  LIVE MONITOR │
│ Streamlit UI  │                 │ CONNECTOME    │                 │ (uncertified) │
│ (178)         │                 │ adapter (210) │                 │ fragment (170)│
│ edge list +   │                 │ single /      │                 │ sliding window│
│ bloc + attr   │                 │ longitudinal /│                 │ → Q only,     │
│ → 4 gates +   │                 │ cross-section │                 │ flags → hand  │
│ H2/H3 +       │                 │ binary|weighted│                │ off to gated  │
│ heatmaps      │                 │ → gates+sweep │                 │ offline path  │
└───────────────┘                 └───────────────┘                 └───────────────┘
        │                                 
┌───────────────┐                 ┌───────────────────────────────────────────────┐
│ attribution.py│                 │  (external headless CLI / benchmark artifacts   │
│ INDEPENDENT   │                 │   are referenced in the architecture but not    │
│ axis (122)    │                 │   included in this checkout)                    │
│ creation_burst│                 └───────────────────────────────────────────────┘
│ coord_score   │
│ registry_flag │
└───────────────┘
```

## Layer 1 — the engine
**`fourgate_core.py`** — the whole method, no hard-coded columns. Builds temporal graphs, computes the
four structure probes, runs the four gates, runs the H2/H3 attribution overlay, and renders the
trajectory / gate / heatmap figures. Every other piece imports this. *Tested end-to-end (with and
without attribution; with and without a bloc column).*

## Layer 2 — domain adapters (three ways in)
- **`app.py`** — Streamlit UI for **forward/edge-list networks** (Telegram, Twitter, any temporal
  edge list). Domain presets, column mapping, bloc + attribution fields with the stance-isn't-
  attribution guardrail, verdict badges, KILL banner, outcome heatmaps, downloadable results.
- **`matrix_adapter.py`** — **connectivity-matrix** engine for fMRI/DTI connectomes. Three modes
  (single / longitudinal / cross-sectional), binary vs weighted handling (binary skips thresholding;
  weighted preserves weak-edge effects; threshold-to-binary runs a density sweep), honest gate routing
  (Gate 3 relabeled as a group comparison in cross-sectional mode). *Tested on synthetic
  control→MCI→AD: efficiency 0.49→0.24, modularity 0.05→0.40, all applicable gates fire.*
- **`app_live.py`** — **live-stream monitor** (non-blocking `st.fragment`). Sliding-window deque,
  per-tick modularity only (no λ2), labeled **uncertified** — it raises a flag and hands off to the
  gated offline path, never a verdict. *Stream utilities tested headlessly.*

> Note: `fourgate_pipeline.py`, `demo_make_data.py`, and the benchmark artifacts are mentioned in
> the original architecture but are not included in this checkout.

## Layer 3 — the independent attribution axis
**`attribution.py`** — produces the markers H2/H3 need, none derived from topology:
`creation_burst` (from channel dates — on real data flags 17.6% of channels, concentrated on the
invasion weeks), `coordination_score` (co-forwarding synchrony — on synthetic data the planted
operation scored 0.96 vs 0.00 organic), `registry_flag` (external state/IO list). *Both runnable
pieces tested; burst is documented as the weakest signal, never to be used alone.*

## Validation & governance (not code you run on data — the proof and the rules)
- The repository checkout includes the core analysis and UI adapters, but not the external benchmark
  folder or the pre-registration document.

## Data flow (forward-network path)
```
raw forwards CSV ─► build_networks ─► weekly graphs ─► metrics per slice ─► 4 gates ─► VERDICT
channels CSV ─► attribution.py ─► independent markers ─┐                          │
                                                       └─► H2/H3 overlay ◄────────┘ (only if attr present)
```

## How to run each entry point
```bash
pip install -r requirements.txt
streamlit run app.py            # forward-network UI (+ heatmaps)
streamlit run app_live.py       # offline + live-monitor UI
python attribution.py channels.csv -o channels_enriched.csv --forwards forwarded_posts.csv
# matrix_adapter.py is imported by the app for the connectome path (single/longitudinal/cross-sectional)
```

## Status in one line
The instrument is built and tested across two domains on ground-truth and on your real channel
metadata. What it has **not** done is touch the real forwards file and return a real verdict — that
needs the 18M-row download and your chosen attribution registries, which are the two inputs only you
can supply.
```
```
