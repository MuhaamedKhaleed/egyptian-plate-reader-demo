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


DET_REPO = "Koushim/yolov8-license-plate-detection"


@st.cache_resource(show_spinner="Loading plate detector, one time only...")
def detector():
    from ultralytics import YOLO
    return YOLO(hf_hub_download(DET_REPO, "best.pt"))


def find_plate(pil_image):
    """Return (boxed_image, crop) for the most confident plate box, or (None, None)."""
    from PIL import ImageDraw
    img = pil_image.convert("RGB")
    res = detector()(img, conf=0.15, imgsz=1280, verbose=False)[0]
    boxes = sorted(((float(b.conf), [int(v) for v in b.xyxy[0]]) for b in res.boxes), reverse=True)
    if not boxes:
        return None, None
    _, (x1, y1, x2, y2) = boxes[0]
    pw, ph = (x2 - x1) * 0.1, (y2 - y1) * 0.15
    crop = img.crop((max(0, x1 - pw), max(0, y1 - ph), min(img.width, x2 + pw), min(img.height, y2 + ph)))
    boxed = img.copy()
    ImageDraw.Draw(boxed).rectangle((x1, y1, x2, y2), outline="red", width=max(3, img.width // 120))
    return boxed, crop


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
        nums = "".join(reversed(str(plate.get("numbers", "")).split()))  # model order is right to left
        lets = " ".join(str(plate.get("letters", "")).split())
        lines.append(
            f"Plate {i} - numbers as printed (left to right): <span dir='ltr'>{nums or '-'}</span>"
            f" &nbsp;|&nbsp; letters (read right to left): <span dir='rtl'>{lets or '-'}</span>"
        )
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
    "Best on front or rear photos of a whole car with the plate visible: a free pretrained plate "
    "detector (Koushim/yolov8-license-plate-detection, MIT) finds the plate, then this reader reads it. "
    "It is not reliable: on a 38-photo check it boxed the right plate in 29 and read it fully right in "
    "about 8, and it can box a badge or logo instead. Side views, small, dark or far plates often fail."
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
    with st.spinner("Finding the plate, then reading it (CPU, can take a few seconds)..."):
        boxed, crop = find_plate(img)
        if crop is not None:
            st.image(boxed, caption="Plate found by the detector (red box)", use_container_width=True)
            st.image(crop, caption="Crop sent to the reader", width=360)
            annotated, text = read_plate(crop)
        else:
            st.info("The detector found no plate box, so the reader ran on the whole image (works only if the photo is already a tight plate crop).")
            annotated, text = read_plate(img)
    st.markdown(f"<div dir='rtl' style='font-size:1.3em'>{text}</div>", unsafe_allow_html=True)
    if annotated:
        st.image(annotated, caption="Characters read", use_container_width=True)
