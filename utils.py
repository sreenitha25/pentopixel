# utils.py
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "digit_model.h5")
_model = None

def _load_model():
    global _model
    if _model is None:
        _model = load_model(MODEL_PATH)
    return _model

def _merge_boxes(boxes, gap=10):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [boxes[0]]
    for b in boxes[1:]:
        px,py,pw,ph = merged[-1]
        bx,by,bw,bh = b
        if bx <= px + pw + gap:
            nx = min(px, bx)
            ny = min(py, by)
            nw = max(px+pw, bx+bw) - nx
            nh = max(py+ph, by+bh) - ny
            merged[-1] = (nx, ny, nw, nh)
        else:
            merged.append(b)
    return merged

def _preprocess_roi(roi):
    # roi: single-channel binary image (digit white on black)
    h, w = roi.shape
    # Resize keeping aspect ratio into a 20x20 box
    if h == 0 or w == 0:
        return np.zeros((28,28,1), dtype=np.float32)
    if h > w:
        new_h = 20
        new_w = max(1, int(round(w * (20.0 / h))))
    else:
        new_w = 20
        new_h = max(1, int(round(h * (20.0 / w))))
    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # Pad to 28x28
    top = (28 - new_h) // 2
    bottom = 28 - new_h - top
    left = (28 - new_w) // 2
    right = 28 - new_w - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    padded = padded.astype("float32") / 255.0
    padded = np.expand_dims(padded, axis=-1)  # (28,28,1)
    return padded

def predict_digits(image_path, debug=False):
    """
    Returns string of predicted digits, e.g. "13540".
    If debug=True it will create a debug_crops/ folder with each detected crop saved.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)

    # Blur + adaptive threshold (Otsu) and invert => digit white on black
    blur = cv2.GaussianBlur(img, (5,5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # morphological ops (optional) - tune if digits stick together or noise present
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # find contours
    conts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    H, W = thresh.shape
    # tune min area relative to image size to filter noise
    min_area = max(50, (H*W)//10000)  # adjust if needed
    for c in conts:
        x,y,w,h = cv2.boundingRect(c)
        if w*h < min_area or w < 8 or h < 8:
            continue
        boxes.append((x,y,w,h))

    if not boxes:
        return ""

    boxes = _merge_boxes(boxes, gap=8)
    boxes = sorted(boxes, key=lambda b: b[0])  # left-to-right

    model = _load_model()
    digits = []

    if debug:
        debug_dir = os.path.join(os.path.dirname(__file__), "debug_crops")
        os.makedirs(debug_dir, exist_ok=True)

    for i,(x,y,w,h) in enumerate(boxes):
        roi = thresh[y:y+h, x:x+w]
        prep = _preprocess_roi(roi)
        inp = np.expand_dims(prep, axis=0)  # shape (1,28,28,1)
        probs = model.predict(inp)
        label = int(np.argmax(probs, axis=1)[0])
        digits.append(label)
        if debug:
            # save the raw ROI and the processed 28x28 so you can inspect
            cv2.imwrite(os.path.join(debug_dir, f"crop_{i}_raw.png"), roi)
            proc_vis = (prep.squeeze() * 255).astype("uint8")
            cv2.imwrite(os.path.join(debug_dir, f"crop_{i}_28x28.png"), proc_vis)
            print(f"crop {i}: box={(x,y,w,h)} -> pred={label}")

    return "".join(str(d) for d in digits)
