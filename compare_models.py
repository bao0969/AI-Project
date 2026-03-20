"""
compare_models.py – So sánh hiệu suất 3 mô hình trên validation set
Chạy sau khi đã train xong cả 3 model.

Usage:
    python compare_models.py
"""

import tensorflow as tf
import numpy as np
import os
import json
from collections import defaultdict

DATA_DIR   = r"C:\Users\Uncle Bao\Desktop\AI\merged_dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED       = 123

# ── Load class names ────────────────────────────────────────────────────────
CLASS_NAMES_FILE = os.path.join(os.path.dirname(DATA_DIR), "class_names.json")
if os.path.exists(CLASS_NAMES_FILE):
    with open(CLASS_NAMES_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    class_names = meta["class_order"]
    vi_map = meta["class_vi_names"]
else:
    class_names = sorted(os.listdir(DATA_DIR))
    vi_map = {c: c for c in class_names}

num_classes = len(class_names)

# ── Định nghĩa các model ───────────────────────────────────────────────────
MODELS = {
    "MobileNetV2": {
        "file": "nail_disease_model_v2.keras",
        "preprocess": tf.keras.applications.mobilenet_v2.preprocess_input,
    },
    "EfficientNetB0": {
        "file": "efficientnet_model.keras",
        "preprocess": tf.keras.applications.efficientnet.preprocess_input,
    },
    "ResNet50V2": {
        "file": "resnet_model.keras",
        "preprocess": tf.keras.applications.resnet_v2.preprocess_input,
    },
}

# ── Load validation dataset ────────────────────────────────────────────────
print("📂 Đang tải validation dataset...")
val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
raw_class_names = val_ds_raw.class_names

# Đếm số ảnh mỗi class trong validation
val_counts = defaultdict(int)
val_true_labels = []
val_images_list = []
for batch_imgs, batch_labels in val_ds_raw:
    for img, lbl in zip(batch_imgs.numpy(), batch_labels.numpy()):
        val_true_labels.append(int(lbl))
        val_images_list.append(img)
        val_counts[class_names[int(lbl)]] += 1

total_val = len(val_true_labels)
print(f"✅ Validation set: {total_val} ảnh, {num_classes} classes")
print(f"   Phân bố: {dict(list(val_counts.items())[:5])} ...")


def evaluate_model(model_name: str, info: dict) -> dict | None:
    """Đánh giá một model, trả về dict kết quả."""
    model_path = os.path.join(os.path.dirname(DATA_DIR), info["file"])
    if not os.path.exists(model_path):
        print(f"\n⚠️  Bỏ qua {model_name}: File không tồn tại ({info['file']})")
        return None

    print(f"\n{'─'*60}")
    print(f"⏳ Đang đánh giá: {model_name}")
    model = tf.keras.models.load_model(model_path)

    preprocess_fn = info["preprocess"]

    # Tiền xử lý và dự đoán batch
    all_preds = []
    batch_size = 64
    for start in range(0, len(val_images_list), batch_size):
        batch = np.array(val_images_list[start:start+batch_size], dtype=np.float32)
        batch = preprocess_fn(batch)
        preds = model.predict(batch, verbose=0)
        all_preds.extend(np.argmax(preds, axis=1).tolist())

    # Overall metrics
    correct = sum(p == t for p, t in zip(all_preds, val_true_labels))
    overall_acc = correct / total_val

    # Per-class accuracy
    class_correct  = defaultdict(int)
    class_total    = defaultdict(int)
    for pred, true in zip(all_preds, val_true_labels):
        cls = class_names[true]
        class_total[cls]  += 1
        if pred == true:
            class_correct[cls] += 1

    per_class = {}
    for cls in class_names:
        n = class_total[cls]
        per_class[cls] = class_correct[cls] / n if n > 0 else 0.0

    return {
        "name": model_name,
        "overall_acc": overall_acc,
        "per_class": per_class,
        "predictions": all_preds,
    }


# ── Chạy đánh giá ──────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("🔬 SO SÁNH 3 MÔ HÌNH HỌC MÁY – PHÂN LOẠI BỆNH MÓNG TAY")
print("═"*60)

results = {}
for name, info in MODELS.items():
    r = evaluate_model(name, info)
    if r:
        results[name] = r

# ── In bảng so sánh overall ─────────────────────────────────────────────────
print("\n" + "═"*60)
print("📊 KẾT QUẢ TỔNG QUAN (Overall Accuracy trên Validation Set)")
print("═"*60)
print(f"{'Mô hình':<20} {'Accuracy':>12} {'Đánh giá'}")
print("─"*60)

sorted_results = sorted(results.values(), key=lambda x: x["overall_acc"], reverse=True)
medals = ["🥇", "🥈", "🥉"]
for i, r in enumerate(sorted_results):
    medal = medals[i] if i < 3 else "  "
    acc_pct = r["overall_acc"] * 100
    bar = "█" * int(acc_pct / 5)
    note = "Tốt nhất!" if i == 0 else ("Khá tốt" if i == 1 else "Cần cải thiện")
    print(f"{medal} {r['name']:<18} {acc_pct:>10.2f}%  {bar:<20} {note}")

# ── In bảng per-class ──────────────────────────────────────────────────────
print("\n" + "─"*60)
print("📋 BẢNG SO SÁNH THEO TỪNG LOẠI BỆNH")
print("─"*60)

model_names = list(results.keys())
header = f"{'Class':<42}"
for m in model_names:
    header += f" {m[:14]:>14}%"
print(header)
print("─" * (42 + 16 * len(model_names)))

for cls in class_names:
    vi = vi_map.get(cls, cls)
    row = f"{vi[:40]:<42}"
    accs = [results[m]["per_class"].get(cls, 0.0) for m in model_names if m in results]
    for acc in accs:
        pct = acc * 100
        flag = " ⚠️ " if pct < 50 else ""
        row += f" {pct:>13.1f}{flag}"
    print(row)

# ── Top-5 class tốt nhất và kém nhất ─────────────────────────────────────
if results:
    best_model_name = sorted_results[0]["name"]
    best_per_class = sorted_results[0]["per_class"]
    sorted_cls = sorted(class_names, key=lambda c: best_per_class.get(c, 0), reverse=True)

    print(f"\n✅ Top-5 class {best_model_name} dự đoán TỐT NHẤT:")
    for cls in sorted_cls[:5]:
        vi = vi_map.get(cls, cls)
        print(f"   {vi:<40} {best_per_class[cls]*100:>6.1f}%")

    print(f"\n❌ Top-5 class {best_model_name} dự đoán KÉM NHẤT (cần thêm dữ liệu):")
    for cls in sorted_cls[-5:]:
        vi = vi_map.get(cls, cls)
        n = val_counts.get(cls, 0)
        print(f"   {vi:<40} {best_per_class[cls]*100:>6.1f}%  (chỉ {n} ảnh val)")

print("\n" + "═"*60)
print("✅ Hoàn tất so sánh mô hình!")
print("   Gợi ý: Các class có < 50% accuracy nên thu thập thêm dữ liệu.")
print("═"*60)
