
import os
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = os.getenv(
    "PCB_MODEL_PATH",
    os.path.join(BASE_DIR, "Models", "PCB_Assembly_Intelligence_v3.onnx")
)
DEMO = os.getenv("PCB_DEMO_DIR", os.path.join(BASE_DIR, "demo"))
OUTPUT = os.getenv("PCB_RESULTS_DIR", os.path.join(BASE_DIR, "results"))

NAMES = ["Capacitor", "Connector", "IC"]

CONF = 0.25
NMS_IOU = 0.30
MATCH_IOU = 0.30

os.makedirs(OUTPUT, exist_ok=True)

# ============================================================
# 2. NON-MAXIMUM SUPPRESSION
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
            area_i + area_r - inter, 1e-9
        )

        order = rest[overlap <= threshold]

    return keep


# ============================================================
# 3. LOAD ONNX MODEL
# ============================================================

session = ort.InferenceSession(
    MODEL,
    providers=["CPUExecutionProvider"]
)

print("ONNX model loaded successfully.")
print("Input:", session.get_inputs()[0].name)
print("Classes:", NAMES)


# ============================================================
# 4. DETECTION FUNCTION
# ============================================================

def detect(filename):

    path = os.path.join(DEMO, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img = Image.open(path).convert("RGB")
    w, h = img.size

    # Same letterbox preprocessing as test_all.py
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

            # Convert model coordinates to original image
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

            detections.append(
                (cls, float(scores[ids[j], cls]), b)
            )

    # Draw detections
    draw = ImageDraw.Draw(img)

    counts = {
        name: 0 for name in NAMES
    }

    for cls, score, b in detections:

        counts[NAMES[cls]] += 1

        x1, y1, x2, y2 = b

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="lime",
            width=5
        )

        draw.text(
            (x1, max(0, y1 - 20)),
            f"{NAMES[cls]} {score:.2f}",
            fill="red"
        )

    output_path = os.path.join(
        OUTPUT,
        filename.replace(".jpg", "_detected.jpg")
    )

    img.save(output_path, quality=95)

    print(f"\n{filename}")
    print("Image dimensions:", w, "x", h)
    print("Detection counts:", counts)
    print("Annotated image:", output_path)

    return detections, counts


# ============================================================
# 5. IOU CALCULATION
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


# ============================================================
# 6. ONE-TO-ONE COMPONENT MATCHING
# ============================================================

def compare_class(golden, inspection, cls):

    g = [
        d for d in golden
        if d[0] == cls
    ]

    s = [
        d for d in inspection
        if d[0] == cls
    ]

    # Build all possible matching pairs
    pairs = []

    for gi, gd in enumerate(g):

        for si, sd in enumerate(s):

            overlap = box_iou(
                gd[2],
                sd[2]
            )

            pairs.append(
                (overlap, gi, si)
            )

    # Match highest IoU pairs first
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
        (i, d)
        for i, d in enumerate(g)
        if i not in matched_g
    ]

    unmatched_s = [
        (i, d)
        for i, d in enumerate(s)
        if i not in matched_s
    ]

    return {
        "golden_count": len(g),
        "inspection_count": len(s),
        "matched": len(matched_g),
        "unmatched_golden": unmatched_g,
        "unmatched_inspection": unmatched_s,
        "golden": g,
        "inspection": s
    }


# ============================================================
# 7. PRINT COMPARISON DIAGNOSTICS
# ============================================================

def print_comparison(name, result):

    print(f"\n========== {name.upper()} ==========")

    print(
        "Golden detections:",
        result["golden_count"]
    )

    print(
        "Inspection detections:",
        result["inspection_count"]
    )

    print(
        "Matched:",
        result["matched"]
    )

    print(
        "Unmatched golden:",
        len(result["unmatched_golden"])
    )

    print(
        "Unmatched inspection:",
        len(result["unmatched_inspection"])
    )

    # Details of unmatched golden detections
    for index, gd in result["unmatched_golden"]:

        candidates = [
            box_iou(gd[2], sd[2])
            for sd in result["inspection"]
        ]

        best_iou = (
            max(candidates)
            if candidates
            else 0.0
        )

        print(
            f"  GOLDEN #{index}: "
            f"confidence={gd[1]:.3f}, "
            f"box={[round(float(v), 1) for v in gd[2]]}, "
            f"best IoU={best_iou:.3f}"
        )

    # Details of unmatched inspection detections
    for index, sd in result["unmatched_inspection"]:

        print(
            f"  INSPECTION #{index}: "
            f"confidence={sd[1]:.3f}, "
            f"box={[round(float(v), 1) for v in sd[2]]}"
        )


# ============================================================
# 8. RUN GOLDEN-BOARD COMPARISON
# ============================================================

print("\nRunning golden-board detection...")
golden, golden_counts = detect("golden_board.jpg")

print("\nRunning inspection-board detection...")
inspection, inspection_counts = detect("inspection_board.jpg")


print("\n" + "=" * 55)
print("       GOLDEN BOARD vs INSPECTION BOARD")
print("=" * 55)

results = {}

for cls, name in enumerate(NAMES):

    result = compare_class(
        golden,
        inspection,
        cls
    )

    results[name] = result

    print_comparison(
        name,
        result
    )


# ============================================================
# 9. PRELIMINARY INSPECTION STATUS
# ============================================================

print("\n" + "=" * 55)
print("              INSPECTION SUMMARY")
print("=" * 55)

missing_counts = {
    name: len(results[name]["unmatched_golden"])
    for name in NAMES
}

unexpected_counts = {
    name: len(results[name]["unmatched_inspection"])
    for name in NAMES
}

for name in NAMES:

    print(
        f"{name}: "
        f"{missing_counts[name]} potential missing, "
        f"{unexpected_counts[name]} unexpected"
    )

total_missing = sum(
    missing_counts.values()
)

total_unexpected = sum(
    unexpected_counts.values()
)

if total_missing == 0 and total_unexpected == 0:

    status = "PASS"

elif missing_counts["Capacitor"] > 0:

    status = "FAIL"

else:

    status = "REVIEW"

print("\nFINAL PROTOTYPE STATUS:", status)

if status == "FAIL":
    print("Potential missing component detected.")

elif status == "REVIEW":
    print("Detection discrepancies require manual inspection.")

else:
    print("No component discrepancies detected by this prototype.")

print("\nComparison complete.")
