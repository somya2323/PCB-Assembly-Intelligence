import io
import os
import html

import numpy as np
import streamlit as st
import onnxruntime as ort

from PIL import Image, ImageDraw, ImageFont

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = os.getenv(
    "PCB_MODEL_PATH",
    os.path.join(BASE_DIR, "Models", "PCB_Assembly_Intelligence_v3.onnx")
)
DEMO = os.getenv("PCB_DEMO_DIR", os.path.join(BASE_DIR, "demo"))

NAMES = ["Capacitor", "Connector", "IC"]

CONF = 0.25
NMS_IOU = 0.30
MATCH_IOU = 0.30

# Pastel palette (used for the page and for the image overlays)
INK = "#34304F"          # soft indigo-grey for text
MUTED = "#6F6B8A"
PAPER = "#F7F5FC"        # page background
LAVENDER = "#E6DFF7"
LAVENDER_DEEP = "#BFB0EC"
MINT = "#D5EFE0"
MINT_DEEP = "#8FD8B3"
ROSE = "#F9D6DE"
ROSE_DEEP = "#F2A3B5"
BUTTER = "#FBEFC6"
BUTTER_DEEP = "#F5CB7B"
SKY = "#DCEBF7"
SKY_DEEP = "#9CC7E8"

st.set_page_config(
    page_title="PCB Assembly Intelligence",
    page_icon="🌸",
    layout="wide"
)

# ============================================================
# 2. STYLING
# ============================================================

STYLE = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=Figtree:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'Figtree', sans-serif;
    color: {INK};
}}

.stApp {{
    background: {PAPER};
}}

.block-container {{
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}}

h1, h2, h3, .display {{
    font-family: 'Bricolage Grotesque', sans-serif !important;
    color: {INK};
    letter-spacing: -0.01em;
}}

/* hero */
.hero {{
    background: linear-gradient(120deg, {LAVENDER} 0%, {SKY} 55%, {MINT} 100%);
    border-radius: 26px;
    padding: 2.4rem 2.6rem 2.1rem 2.6rem;
    margin-bottom: 1.6rem;
}}
.hero h1 {{
    font-size: 2.7rem;
    line-height: 1.1;
    margin: 0 0 0.6rem 0;
    padding: 0;
}}
.hero p {{
    font-size: 1.08rem;
    max-width: 46rem;
    margin: 0 0 1.1rem 0;
    color: {INK};
}}
.chip {{
    display: inline-block;
    background: rgba(255,255,255,0.72);
    border-radius: 999px;
    padding: 0.28rem 0.85rem;
    margin: 0 0.4rem 0.4rem 0;
    font-size: 0.85rem;
    font-weight: 500;
    color: {INK};
}}

/* section titles */
.section-title {{
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    margin: 2.2rem 0 0.2rem 0;
}}
.section-note {{
    color: {MUTED};
    font-size: 0.95rem;
    margin-bottom: 0.9rem;
}}

/* upload areas */
.pane-label {{
    font-weight: 600;
    font-size: 1.02rem;
    margin-bottom: 0.15rem;
}}
.pane-hint {{
    color: {MUTED};
    font-size: 0.88rem;
    margin-bottom: 0.5rem;
}}
[data-testid="stFileUploader"] section {{
    background: #FFFFFF;
    border: 2px dashed {LAVENDER_DEEP};
    border-radius: 18px;
}}
[data-testid="stFileUploader"] button {{
    background: {LAVENDER};
    color: {INK};
    border: none;
    border-radius: 10px;
}}

/* buttons */
.stButton > button[kind="primary"] {{
    background: {LAVENDER_DEEP};
    color: {INK};
    border: none;
    border-radius: 16px;
    padding: 0.85rem 1rem;
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
}}
.stButton > button[kind="primary"]:hover {{
    background: #AE9BE6;
    color: {INK};
}}
.stDownloadButton > button {{
    background: {SKY};
    color: {INK};
    border: none;
    border-radius: 12px;
    font-weight: 600;
}}
.stDownloadButton > button:hover {{
    background: {SKY_DEEP};
    color: {INK};
}}

/* status banner */
.status {{
    border-radius: 22px;
    padding: 1.3rem 1.6rem;
    margin: 0.4rem 0 1.2rem 0;
}}
.status .word {{
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    margin-bottom: 0.15rem;
}}
.status .why {{
    font-size: 1.02rem;
}}
.status-pass   {{ background: {MINT};   border-left: 10px solid {MINT_DEEP}; }}
.status-review {{ background: {BUTTER}; border-left: 10px solid {BUTTER_DEEP}; }}
.status-fail   {{ background: {ROSE};   border-left: 10px solid {ROSE_DEEP}; }}

/* metric tiles */
.tile {{
    border-radius: 20px;
    padding: 1.05rem 1.2rem;
    height: 100%;
}}
.tile .num {{
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 2.3rem;
    font-weight: 700;
    line-height: 1.1;
}}
.tile .lbl {{
    font-size: 0.92rem;
    color: {MUTED};
    margin-top: 0.15rem;
}}

/* tables */
.soft-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    background: #FFFFFF;
    border-radius: 18px;
    overflow: hidden;
    font-size: 0.97rem;
}}
.soft-table th {{
    background: {LAVENDER};
    text-align: left;
    padding: 0.75rem 1rem;
    font-weight: 600;
}}
.soft-table td {{
    padding: 0.7rem 1rem;
    border-top: 1px solid #EFEBF8;
}}
.pill {{
    display: inline-block;
    border-radius: 999px;
    padding: 0.12rem 0.7rem;
    font-size: 0.85rem;
    font-weight: 600;
}}
.pill-mint   {{ background: {MINT}; }}
.pill-rose   {{ background: {ROSE}; }}
.pill-butter {{ background: {BUTTER}; }}
.pill-sky    {{ background: {SKY}; }}
.pill-lav    {{ background: {LAVENDER}; }}

/* images */
[data-testid="stImage"] img {{
    border-radius: 16px;
}}
.legend span {{
    display: inline-block;
    margin-right: 1.1rem;
    font-size: 0.9rem;
    color: {MUTED};
}}
.dot {{
    display: inline-block;
    width: 0.8rem;
    height: 0.8rem;
    border-radius: 50%;
    margin-right: 0.35rem;
    vertical-align: -1px;
}}

/* sidebar */
[data-testid="stSidebar"] {{
    background: #EFEAF8;
}}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{
    font-size: 1.15rem;
}}

/* hide default chrome */
#MainMenu, footer {{ visibility: hidden; }}
</style>
"""

st.markdown(STYLE, unsafe_allow_html=True)


def section(title, note=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def tile(number, label, color):
    return (
        f'<div class="tile" style="background:{color}">'
        f'<div class="num">{number}</div>'
        f'<div class="lbl">{label}</div>'
        f'</div>'
    )


def soft_table(headers, rows):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = ""
    for row in rows:
        body += "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
    return f'<table class="soft-table"><tr>{head}</tr>{body}</table>'


def pill(text, tone):
    return f'<span class="pill pill-{tone}">{html.escape(str(text))}</span>'


# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL):
        raise FileNotFoundError(f"Model not found: {MODEL}")

    return ort.InferenceSession(
        MODEL,
        providers=["CPUExecutionProvider"]
    )


# ============================================================
# 4. NON-MAXIMUM SUPPRESSION
# ============================================================

def nms(boxes, scores, threshold):

    order = np.argsort(scores)[::-1]
    keep = []

    while len(order):

        i = order[0]
        keep.append(i)

        if len(order) == 1:
            break

        rest = order[1:]

        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])

        inter = (
            np.maximum(0, xx2 - xx1) *
            np.maximum(0, yy2 - yy1)
        )

        area_i = (
            max(0, boxes[i, 2] - boxes[i, 0]) *
            max(0, boxes[i, 3] - boxes[i, 1])
        )

        area_r = (
            np.maximum(0, boxes[rest, 2] - boxes[rest, 0]) *
            np.maximum(0, boxes[rest, 3] - boxes[rest, 1])
        )

        overlap = inter / np.maximum(
            area_i + area_r - inter,
            1e-9
        )

        order = rest[overlap <= threshold]

    return keep


# ============================================================
# 5. COMPONENT DETECTION
# ============================================================

def detect(img, session):

    img = img.convert("RGB")
    w, h = img.size

    # Same preprocessing as the existing test_all.py
    scale = min(1280 / w, 1280 / h)

    nw = round(w * scale)
    nh = round(h * scale)

    resized = img.resize((nw, nh))

    canvas = Image.new(
        "RGB",
        (1280, 1280),
        (114, 114, 114)
    )

    px = (1280 - nw) // 2
    py = (1280 - nh) // 2

    canvas.paste(resized, (px, py))

    arr = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    tensor = np.transpose(
        arr,
        (2, 0, 1)
    )[None, ...]

    boxes, scores = session.run(
        None,
        {"images": tensor}
    )

    boxes = boxes[0]
    scores = scores[0]

    detections = []

    for cls in range(len(NAMES)):

        ids = np.where(scores[:, cls] >= CONF)[0]

        if len(ids) == 0:
            continue

        selected = nms(
            boxes[ids],
            scores[ids, cls],
            NMS_IOU
        )

        for j in selected:

            b = boxes[ids[j]].copy()

            b[[0, 2]] = np.clip(
                (b[[0, 2]] - px) / scale,
                0,
                w
            )

            b[[1, 3]] = np.clip(
                (b[[1, 3]] - py) / scale,
                0,
                h
            )

            detections.append({
                "class_id": cls,
                "class_name": NAMES[cls],
                "confidence": float(scores[ids[j], cls]),
                "box": b
            })

    return detections


# ============================================================
# 6. IOU AND MATCHING
# ============================================================

def box_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0]) *
        max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0]) *
        max(0, b[3] - b[1])
    )

    return inter / max(
        area_a + area_b - inter,
        1e-9
    )


def compare(golden, inspection):

    results = {}

    for cls, name in enumerate(NAMES):

        g = [
            d for d in golden
            if d["class_id"] == cls
        ]

        s = [
            d for d in inspection
            if d["class_id"] == cls
        ]

        pairs = []

        for gi, gd in enumerate(g):
            for si, sd in enumerate(s):

                overlap = box_iou(
                    gd["box"],
                    sd["box"]
                )

                pairs.append((overlap, gi, si))

        pairs.sort(
            key=lambda x: x[0],
            reverse=True
        )

        matched_g = set()
        matched_s = set()

        for overlap, gi, si in pairs:

            if overlap < MATCH_IOU:
                break

            if gi not in matched_g and si not in matched_s:

                matched_g.add(gi)
                matched_s.add(si)

        unmatched_g = [
            d for i, d in enumerate(g)
            if i not in matched_g
        ]

        unmatched_s = [
            d for i, d in enumerate(s)
            if i not in matched_s
        ]

        results[name] = {
            "golden": len(g),
            "inspection": len(s),
            "matched": len(matched_g),
            "missing_candidates": unmatched_g,
            "unexpected_candidates": unmatched_s
        }

    return results


# ============================================================
# 7. VISUALIZATION
# ============================================================

def get_font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_tag(draw, xy, text, fill, font):
    """Small pastel label chip with dark text so it stays readable."""
    x, y = xy
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    pad = 5
    draw.rounded_rectangle(
        (left - pad, top - pad, right + pad, bottom + pad),
        radius=6,
        fill=fill
    )
    draw.text((x, y), text, fill=INK, font=font)


def annotate_image(img, detections, missing=None, review=None):

    output = img.convert("RGB").copy()
    draw = ImageDraw.Draw(output)

    # Scale line width and text with the image so large boards stay readable
    base = max(output.size)
    thin = max(3, base // 450)
    thick = max(5, base // 280)
    font = get_font(max(14, base // 90))
    gap = max(26, base // 70)

    # Normal detected components
    for d in detections:

        x1, y1, x2, y2 = d["box"]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=MINT_DEEP,
            width=thin
        )

        draw_tag(
            draw,
            (x1, max(0, y1 - gap)),
            f'{d["class_name"]} {d["confidence"]:.2f}',
            MINT,
            font
        )

    # Potentially missing components
    for d in (missing or []):

        x1, y1, x2, y2 = d["box"]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=ROSE_DEEP,
            width=thick
        )

        draw_tag(
            draw,
            (x1, max(0, y1 - gap)),
            f'Missing? {d["class_name"]}',
            ROSE,
            font
        )

    # Unmatched components requiring review
    for d in (review or []):

        x1, y1, x2, y2 = d["box"]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=BUTTER_DEEP,
            width=thick
        )

        draw_tag(
            draw,
            (x1, max(0, y1 - gap)),
            f'Review {d["class_name"]}',
            BUTTER,
            font
        )

    return output


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## About this tool")

    st.write(
        "It finds capacitors, connectors and ICs on two photos of the "
        "same PCB, then lines them up to see what changed."
    )

    st.markdown("### How a board is checked")

    st.write(
        "1. A detector (ONNX model) finds components in both images.\n"
        "2. Overlapping boxes are cleaned up with non-maximum suppression.\n"
        "3. Each golden box is paired with an inspection box of the same "
        "class when they overlap enough.\n"
        "4. Anything left without a partner is flagged."
    )

    st.markdown("### Current settings")

    st.markdown(
        soft_table(
            ["Setting", "Value"],
            [
                ["Confidence cutoff", pill(CONF, "lav")],
                ["NMS overlap", pill(NMS_IOU, "lav")],
                ["Match overlap", pill(MATCH_IOU, "lav")],
            ]
        ),
        unsafe_allow_html=True
    )

    st.markdown("### Verdict rules")

    st.markdown(
        f"{pill('Fail', 'rose')} a capacitor or connector from the golden "
        "board has no partner<br><br>"
        f"{pill('Review', 'butter')} an IC has no partner, or the inspection "
        "board has an extra detection<br><br>"
        f"{pill('Pass', 'mint')} everything pairs up",
        unsafe_allow_html=True
    )

# ============================================================
# 9. PAGE HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>PCB Assembly Intelligence</h1>
        <p>Compare a finished board against a known-good one. The model spots
        capacitors, connectors and ICs on both, and points out anything that
        looks missing or out of place.</p>
        <span class="chip">ONNX Runtime</span>
        <span class="chip">ModelBench v3</span>
        <span class="chip">3 component classes</span>
        <span class="chip">Runs on CPU</span>
    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# 10. IMAGE INPUT
# ============================================================

section(
    "Choose your boards",
    "Upload two photos taken from the same angle, or drop golden_board.jpg "
    "and inspection_board.jpg into the demo folder."
)

col1, col2 = st.columns(2, gap="large")

with col1:

    st.markdown('<div class="pane-label">Golden board</div>', unsafe_allow_html=True)
    st.markdown('<div class="pane-hint">The known-good reference</div>', unsafe_allow_html=True)

    golden_upload = st.file_uploader(
        "Upload golden PCB",
        type=["jpg", "jpeg", "png"],
        key="golden",
        label_visibility="collapsed"
    )

    if golden_upload:
        golden_img = Image.open(golden_upload).convert("RGB")

    else:
        golden_path = os.path.join(
            DEMO,
            "golden_board.jpg"
        )

        golden_img = (
            Image.open(golden_path).convert("RGB")
            if os.path.exists(golden_path)
            else None
        )

    if golden_img is not None:
        st.image(golden_img, width="stretch")

with col2:

    st.markdown('<div class="pane-label">Inspection board</div>', unsafe_allow_html=True)
    st.markdown('<div class="pane-hint">The board you want to check</div>', unsafe_allow_html=True)

    inspection_upload = st.file_uploader(
        "Upload inspection PCB",
        type=["jpg", "jpeg", "png"],
        key="inspection",
        label_visibility="collapsed"
    )

    if inspection_upload:
        inspection_img = Image.open(
            inspection_upload
        ).convert("RGB")

    else:
        inspection_path = os.path.join(
            DEMO,
            "inspection_board.jpg"
        )

        inspection_img = (
            Image.open(inspection_path).convert("RGB")
            if os.path.exists(inspection_path)
            else None
        )

    if inspection_img is not None:
        st.image(inspection_img, width="stretch")

if golden_img is not None and inspection_img is not None:

    st.caption(
        f"Golden: {golden_img.size[0]} × {golden_img.size[1]} px   |   "
        f"Inspection: {inspection_img.size[0]} × {inspection_img.size[1]} px"
    )

    if golden_img.size != inspection_img.size:
        st.warning(
            "The two images have different sizes. Matching works by position, "
            "so both photos need to be aligned and the same size."
        )

else:
    st.info(
        "Add both images to get started."
    )

# ============================================================
# 11. RUN INSPECTION
# ============================================================

st.write("")

run = st.button(
    "Run inspection",
    type="primary",
    width="stretch"
)

if run:

    if golden_img is None or inspection_img is None:

        st.error("Both images are needed before the inspection can run.")

    elif golden_img.size != inspection_img.size:

        st.error(
            "The images have different dimensions. "
            "Align and resize them to match, then run again."
        )

    else:

        try:

            with st.spinner(
                "Loading the model and looking at both boards..."
            ):

                session = load_model()

                golden_detections = detect(
                    golden_img,
                    session
                )

                inspection_detections = detect(
                    inspection_img,
                    session
                )

                results = compare(
                    golden_detections,
                    inspection_detections
                )

            # ====================================================
            # STATUS LOGIC
            # ====================================================

            missing_capacitors = len(
                results["Capacitor"]["missing_candidates"]
            )

            missing_connectors = len(
                results["Connector"]["missing_candidates"]
            )

            missing_ics = len(
                results["IC"]["missing_candidates"]
            )

            unexpected = sum(
                len(results[name]["unexpected_candidates"])
                for name in NAMES
            )

            # Capacitor/connector discrepancy -> FAIL candidate
            # IC discrepancies and unexpected detections -> REVIEW
            if missing_capacitors > 0 or missing_connectors > 0:

                status = "FAIL"

                explanation = (
                    "A capacitor or connector from the golden board "
                    "was not found on the inspection board."
                )

            elif missing_ics > 0 or unexpected > 0:

                status = "REVIEW"

                explanation = (
                    "Some detections don't line up. "
                    "A person should take a look."
                )

            else:

                status = "PASS"

                explanation = (
                    "Every detected component lines up with the golden board."
                )

            st.session_state["inspection_results"] = {
                "golden": golden_detections,
                "inspection": inspection_detections,
                "results": results,
                "status": status,
                "explanation": explanation
            }

        except Exception as e:

            st.error(f"The inspection didn't finish: {e}")


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

if "inspection_results" in st.session_state:

    data = st.session_state["inspection_results"]

    golden_detections = data["golden"]
    inspection_detections = data["inspection"]
    results = data["results"]

    status = data["status"]

    section("Verdict")

    status_class = {
        "FAIL": "status-fail",
        "REVIEW": "status-review",
        "PASS": "status-pass"
    }[status]

    status_word = {
        "FAIL": "Fail",
        "REVIEW": "Needs review",
        "PASS": "Pass"
    }[status]

    st.markdown(
        f'<div class="status {status_class}">'
        f'<div class="word">{status_word}</div>'
        f'<div class="why">{html.escape(data["explanation"])}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

    # ========================================================
    # SUMMARY METRICS
    # ========================================================

    total_golden = len(golden_detections)
    total_inspection = len(inspection_detections)

    total_matched = sum(
        results[name]["matched"]
        for name in NAMES
    )

    total_missing = sum(
        len(results[name]["missing_candidates"])
        for name in ["Capacitor", "Connector"]
    )

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    c1.markdown(tile(total_golden, "Found on golden board", LAVENDER), unsafe_allow_html=True)
    c2.markdown(tile(total_inspection, "Found on inspection board", SKY), unsafe_allow_html=True)
    c3.markdown(tile(total_matched, "Paired up", MINT), unsafe_allow_html=True)
    c4.markdown(tile(total_missing, "Possibly missing", ROSE), unsafe_allow_html=True)

    # ========================================================
    # COMPONENT TABLE
    # ========================================================

    section(
        "Component by component",
        "How many of each part the model found, and how many paired up."
    )

    rows = []

    for name in NAMES:

        r = results[name]

        n_missing = (
            len(r["missing_candidates"])
            if name in ["Capacitor", "Connector"] else 0
        )
        n_unexpected = len(r["unexpected_candidates"])

        rows.append([
            f"<b>{name}</b>",
            r["golden"],
            r["inspection"],
            pill(r["matched"], "mint"),
            pill(n_missing, "rose" if n_missing else "lav"),
            pill(n_unexpected, "butter" if n_unexpected else "lav"),
        ])

    st.markdown(
        soft_table(
            ["Component", "Golden", "Inspection", "Paired", "Possibly missing", "Unexpected"],
            rows
        ),
        unsafe_allow_html=True
    )

    # ========================================================
    # VISUAL COMPARISON
    # ========================================================

    section(
        "Side by side",
        "Boxes are drawn on the original photos."
    )

    missing_all = []
    review_all = []

    for name in NAMES:

        candidates = results[name]["missing_candidates"]

        if name in ["Capacitor", "Connector"]:
            missing_all.extend(candidates)

        else:
            review_all.extend(candidates)

    golden_annotated = annotate_image(
        golden_img,
        golden_detections,
        missing=missing_all,
        review=review_all
    )

    inspection_annotated = annotate_image(
        inspection_img,
        inspection_detections
    )

    st.markdown(
        f'<div class="legend">'
        f'<span><i class="dot" style="background:{MINT_DEEP}"></i>Detected</span>'
        f'<span><i class="dot" style="background:{ROSE_DEEP}"></i>Possibly missing</span>'
        f'<span><i class="dot" style="background:{BUTTER_DEEP}"></i>Needs a human look</span>'
        f'</div>',
        unsafe_allow_html=True
    )

    st.write("")

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown('<div class="pane-label">Golden board</div>', unsafe_allow_html=True)

        st.image(
            golden_annotated,
            width="stretch"
        )

    with right:

        st.markdown('<div class="pane-label">Inspection board</div>', unsafe_allow_html=True)

        st.image(
            inspection_annotated,
            width="stretch"
        )

    # ========================================================
    # DISCREPANCY DETAILS
    # ========================================================

    section(
        "What didn't match",
        "Coordinates are pixel positions: left, top, right, bottom."
    )

    discrepancies = []

    for name in NAMES:

        for d in results[name]["missing_candidates"]:

            if name in ["Capacitor", "Connector"]:
                issue = pill("Possibly missing", "rose")
            else:
                issue = pill("Needs a human look", "butter")

            discrepancies.append([
                f"<b>{name}</b>",
                issue,
                f'{d["confidence"]:.3f}',
                "Golden board",
                ", ".join(f"{float(v):.0f}" for v in d["box"])
            ])

        for d in results[name]["unexpected_candidates"]:

            discrepancies.append([
                f"<b>{name}</b>",
                pill("Unexpected detection", "sky"),
                f'{d["confidence"]:.3f}',
                "Inspection board",
                ", ".join(f"{float(v):.0f}" for v in d["box"])
            ])

    if discrepancies:

        st.markdown(
            soft_table(
                ["Component", "Issue", "Confidence", "Seen on", "Box"],
                discrepancies
            ),
            unsafe_allow_html=True
        )

    else:

        st.success("Nothing was left unmatched.")

    # ========================================================
    # DOWNLOAD REPORT
    # ========================================================

    section(
        "Take it with you",
        "Save the written report and the annotated photos."
    )

    report_lines = [
        "PCB ASSEMBLY INTELLIGENCE",
        "INSPECTION REPORT",
        "=" * 40,
        f"Status: {status}",
        data["explanation"],
        "",
        "COMPONENT SUMMARY",
        "-" * 40
    ]

    for name in NAMES:

        r = results[name]

        report_lines.append(
            f"{name}: Golden={r['golden']}, "
            f"Inspection={r['inspection']}, "
            f"Matched={r['matched']}, "
            f"Potential missing={len(r['missing_candidates']) if name in ['Capacitor', 'Connector'] else 0}, "
            f"Unexpected={len(r['unexpected_candidates'])}"
        )

    report_lines.extend([
        "",
        "NOTE:",
        "This is a prototype AI-assisted inspection result.",
        "Unmatched detections are not proof of physical defects.",
        "Image alignment and manual verification are required."
    ])

    report = "\n".join(report_lines)

    d1, d2, d3 = st.columns(3, gap="medium")

    with d1:
        st.download_button(
            "Download report",
            data=report,
            file_name="PCB_Inspection_Report.txt",
            mime="text/plain"
        )

    for column, (image, filename, label) in zip(
        (d2, d3),
        [
            (golden_annotated, "golden_annotated.png", "Download golden photo"),
            (inspection_annotated, "inspection_annotated.png", "Download inspection photo"),
        ]
    ):

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")

        with column:
            st.download_button(
                label,
                data=buffer.getvalue(),
                file_name=filename,
                mime="image/png",
                key=filename
            )

    st.write("")

    st.caption(
        "This is a prototype. Unmatched detections don't prove a physical "
        "defect, so a person should confirm anything flagged."
    )