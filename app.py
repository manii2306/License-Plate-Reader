import re
import cv2
import numpy as np
import easyocr
import streamlit as st
from ultralytics import YOLO


@st.cache_resource
def load_models():
    return YOLO("best.pt"), easyocr.Reader(['en'], gpu=False)

model, reader = load_models()


def normalize_size(plate, target_h=200):
    h, w = plate.shape[:2]
    scale = target_h / h
    if scale > 1:
        interp = cv2.INTER_CUBIC
    elif scale < 1:
        interp = cv2.INTER_AREA
    else:
        return plate
    return cv2.resize(plate, None, fx=scale, fy=scale, interpolation=interp)


def preprocess_plate(plate):
    if len(plate.shape) == 3 and plate.shape[2] == 3:
        plate = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    plate = plate.astype(np.uint8)
    plate = normalize_size(plate, target_h=200)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(5, 5))
    plate = clahe.apply(plate)
    plate = cv2.bilateralFilter(plate, 5, 40, 40)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    plate = cv2.filter2D(plate, -1, kernel)
    plate = cv2.adaptiveThreshold(plate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 23, 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(plate, cv2.MORPH_OPEN, kernel)


def clean_binary_contours(thresh, strip_frac=0.1, h_low=0.75, h_high=1.3):
    kept = []
    w = thresh.shape[1]
    thresh = thresh[:, int(w * strip_frac):]
    H, W = thresh.shape
    min_char_height = 0.30 * H
    contours, _ = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) < 100:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        touches_border = (x == 0 or y == 0 or x + cw >= W or y + ch >= H)
        if touches_border and (cw > 0.85 * W or ch > 0.85 * H):
            continue
        kept.append((c, ch))
    if not kept:
        return np.zeros_like(thresh)
    char_candidates = [(c, ch) for c, ch in kept if ch >= min_char_height]
    if not char_candidates:
        return np.zeros_like(thresh)
    med_h = np.median([ch for _, ch in char_candidates])
    mask = np.zeros_like(thresh)
    for c, ch in char_candidates:
        if h_low * med_h <= ch <= h_high * med_h:
            cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)
    return cv2.bitwise_and(thresh, mask)


def text_read(img):
    results = reader.readtext(
        img, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
        detail=1, paragraph=False, decoder='beamsearch')
    return "".join(r[1] for r in results)


# def sort_letters_numbers(text):
#     return ''.join(re.findall(r'[A-Z]', text)) + ''.join(re.findall(r'[0-9]', text))


def crop_plate(img, label):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = label[:4]
    pad_x = int(0.02 * (x2 - x1))
    pad_y = int(0.02 * (y2 - y1))
    x1 = max(0, int(x1) - pad_x)
    y1 = max(0, int(y1) - pad_y)
    x2 = min(W, int(x2) + pad_x)
    y2 = min(H, int(y2) + pad_y)
    return img[y1:y2, x1:x2]


# ---------- UI ----------
# ---------- UI ----------
st.title("License Plate Reader")

st.write(
    "Upload an image of any vehicle. YOLOv8 finds the plate "
    "and EasyOCR reads it."
)

# Display an explanatory image
st.image(
    "images2/how_it_works.jpeg",
    caption="How the License Plate Recognition system works",
    use_container_width=True
)

file = st.file_uploader(
    "Upload an image of any vehicle",
    type=["jpg", "jpeg", "png"]
)

if file is not None:
    data = np.frombuffer(file.read(), np.uint8)
    image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

    results = model.predict(source=image_bgr, conf=0.25, save=False, verbose=False)
    if len(results[0].boxes) == 0:
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Input")
        st.warning("No plate detected")
    else:
        annotated = results[0].plot()[..., ::-1]
        label = results[0].boxes.xyxy[0].cpu().numpy()
        cropped = crop_plate(image_bgr, label)
        cleaned = clean_binary_contours(preprocess_plate(cropped))
        text = text_read(cleaned)

        col1, col2 = st.columns(2)
        col1.image(annotated, caption="Detected plate")
        col2.image(cleaned, caption="Cleaned plate (OCR input)")
        if text:
            st.success(f"Plate text: {text}")
        else:
            st.warning("Plate found, but text could not be read")
