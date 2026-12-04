import json
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Egyptian License Plate Reader")

REPO_URL = "https://github.com/MuhaamedKhaleed/OCR-Egyptian-license-plate"
WEIGHTS_REPO = "muhamedkhaleed/egyptian-plate-reader"


@st.cache_resource(show_spinner="Downloading model weights, one time only...")
def weights_path() -> str:
    return hf_hub_download(WEIGHTS_REPO, "best.pt", local_dir="/tmp/w")


def read_plate(pil_image):
    work = Path(tempfile.mkdtemp())
    in_path = work / "input.jpg"
    out_path = work / "annotated.jpg"
    pil_image.convert("RGB").save(in_path)
    cmd = [
        sys.executable, "-m", "egypt_plate_ocr",
        "--image", str(in_path),
        "--weights", weights_path(),
        "--confidence", "0.25", "--char-source", "frame", "--no-plate", "whole_frame",
        "--auto-crop", "--char-boxes",
        "--annotate", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        return None, "Inference failed:\n" + (proc.stderr or proc.stdout)[-800:]
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None, "Unexpected output:\n" + proc.stdout[-1500:]
    lines = []
    for i, plate in enumerate(result, 1):
        if not plate.get("plate_found", True) and not plate.get("fallback"):
            lines.append("No plate found in this image.")
            continue
        lines.append(f"Plate {i} - letters: {plate.get('letters', '')}  numbers: {plate.get('numbers', '')}")
    if not lines:
        lines.append("No plate found in this image.")
    annotated = str(out_path) if out_path.exists() else None
    return annotated, "\n".join(lines)


st.title("Egyptian License Plate Reader")
st.markdown(
    "Upload a photo of a car with an Egyptian license plate. The model finds the "
    "plate and reads its Arabic letters and digits, drawing one box per recognized "
    f"character. Model and code: [OCR-Egyptian-license-plate]({REPO_URL}). "
    f"Weights: [{WEIGHTS_REPO}](https://huggingface.co/{WEIGHTS_REPO})."
)
st.caption(
    "Honest limits: trained on the public egypt-plate-merged dataset; published test "
    "numbers overlap training photos, so treat results as indicative, not guaranteed accuracy."
)
st.warning(
    "Works only on photos cropped tight to the plate, like its training data. On whole-car "
    "photos it usually finds no plate, and on many real-world close-ups it misreads or "
    "drops characters. Please upload a tight plate crop."
)

col_up, col_ex = st.columns([3, 1])
image_bytes = None
with col_up:
    uploaded = st.file_uploader("Car photo", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image_bytes = uploaded.read()
with col_ex:
    st.markdown("**Examples**")
    for name in ("example-1.jpg", "example-2.jpg"):
        if st.button(name.replace(".jpg", "")):
            image_bytes = Path(hf_hub_download(WEIGHTS_REPO, name)).read_bytes()

if image_bytes is not None:
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(image_bytes))
    st.image(img, caption="Input", use_container_width=True)
    with st.spinner("Running detection and OCR on CPU..."):
        annotated, text = read_plate(img)
    st.markdown(f"<div dir='rtl' style='font-size:1.3em'>{text}</div>", unsafe_allow_html=True)
    if annotated:
        st.image(annotated, caption="Detected plate and characters", use_container_width=True)
