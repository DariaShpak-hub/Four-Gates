"""
viz_app.py — Scope: point your camera at a scientific chart, get a plain-language read.

Run:  streamlit run viz_app.py

Take a photo of a graph, plot, diagram, or figure (or upload one), pick who the
explanation is for, and it translates the visualization into clear, honest,
jargon-free language using Claude's vision model.
"""
import streamlit as st

import viz_analyzer as va

st.set_page_config(page_title="Scope — visualization explainer", layout="wide")

AUDIENCE_LABELS = {
    "kid": "Explain like I'm 12",
    "general": "General audience (default)",
    "student": "Student (some stats OK)",
    "new_expert": "Technical, new to this field",
}

# Built-in demos. Images are fetched from their source URLs on click (not bundled
# into the repo), and shown with attribution.
EXAMPLES = [
    {
        "title": "The Dwindling of Extreme Poverty",
        "kind": "Interactive distribution graph",
        "url": "https://www.maptive.com/wp-content/uploads/2015/03/Pov.gif",
        "credit": "Brookings Institution (via maptive.com)",
    },
    {
        "title": "The Music Timeline",
        "kind": "Streamgraph of genre popularity over time",
        "url": "https://www.maptive.com/wp-content/uploads/2015/03/Screen-Shot-2015-03-25-at-8.16.10-PM.png",
        "credit": "Google (via maptive.com)",
    },
]

st.title("🔬 Scope")
st.caption(
    "Point your camera at a complex scientific visualization — a chart, plot, "
    "diagram, heatmap, or figure — and get a clear, plain-language explanation. "
    "It reads what's actually in the image and is honest about what it can't tell."
)

with st.sidebar:
    st.header("Explanation settings")
    audience_key = st.radio(
        "Who is this for?",
        options=list(AUDIENCE_LABELS.keys()),
        format_func=lambda k: AUDIENCE_LABELS[k],
        index=1,
    )
    focus = st.text_input(
        "Anything specific to focus on? (optional)",
        placeholder="e.g. what does the shaded band mean?",
    )
    st.divider()
    st.caption(f"Model: `{va.MODEL}`")
    st.caption(
        "Needs an Anthropic API key — set `ANTHROPIC_API_KEY` or run `ant auth login`."
    )

# --- input: camera, upload, or a built-in example ----------------------------
tab_cam, tab_upload, tab_examples = st.tabs(["📷 Camera", "⬆️ Upload", "✨ Examples"])

image_bytes = None
media_type = None
caption = None

with tab_cam:
    shot = st.camera_input("Take a photo of the visualization")
    if shot is not None:
        image_bytes = shot.getvalue()
        media_type = "image/png"  # camera_input returns PNG
        caption = "Captured photo"

with tab_upload:
    up = st.file_uploader(
        "Upload a figure (PNG, JPG, GIF, or WebP)",
        type=["png", "jpg", "jpeg", "gif", "webp"],
    )
    if up is not None:
        image_bytes = up.getvalue()
        media_type = va.guess_media_type(up.name)
        caption = up.name

with tab_examples:
    st.caption("No chart handy? Try one of these well-known complex visualizations.")
    for i, ex in enumerate(EXAMPLES):
        st.markdown(f"**{ex['title']}** — {ex['kind']}  \n_{ex['credit']}_")
        if st.button("Use this example", key=f"ex_{i}", use_container_width=True):
            try:
                with st.spinner("Fetching example…"):
                    data, mtype = va.fetch_image_url(ex["url"])
                st.session_state["example"] = {
                    "bytes": data,
                    "media_type": mtype,
                    "caption": f"{ex['title']} — {ex['credit']}",
                }
            except Exception as ex_err:  # noqa: BLE001
                st.error(f"Could not fetch example: {ex_err}")

# Precedence: a fresh camera shot or upload wins; otherwise use a chosen example.
if image_bytes is None and "example" in st.session_state:
    sel = st.session_state["example"]
    image_bytes = sel["bytes"]
    media_type = sel["media_type"]
    caption = sel["caption"]

if image_bytes:
    col_img, col_out = st.columns([1, 1.4])
    with col_img:
        st.image(image_bytes, caption=caption, use_container_width=True)
        go = st.button("🔍 Explain this visualization", type="primary", use_container_width=True)

    with col_out:
        if go:
            req = va.AnalysisRequest(
                image_bytes=image_bytes,
                media_type=media_type,
                audience=audience_key,
                focus=focus or None,
            )
            try:
                req.validate()
            except ValueError as ex:
                st.error(str(ex))
                st.stop()

            try:
                with st.spinner("Reading the visualization…"):
                    st.write_stream(va.analyze_stream(req))
            except Exception as ex:  # noqa: BLE001 — surface any API/network error
                st.error(f"Analysis failed: {ex}")
        else:
            st.info("Press **Explain this visualization** to get the plain-language read.")
else:
    st.info("Take a photo or upload a figure to get started.")
