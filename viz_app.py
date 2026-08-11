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

# --- input: camera or upload -------------------------------------------------
tab_cam, tab_upload = st.tabs(["📷 Camera", "⬆️ Upload"])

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
