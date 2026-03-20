"""
app.py – Flask server phân loại bệnh móng tay
Hỗ trợ 3 mô hình: MobileNetV2, EfficientNetB0, ResNet50V2
Class names được load từ class_names.json để tránh mismatch
"""

from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import os

app = Flask(__name__)

# ── Load class names từ file JSON (đúng thứ tự model đã học) ──────────────
CLASS_NAMES_FILE = os.path.join(os.path.dirname(__file__), "class_names.json")

def load_class_names():
    """Load class names đúng thứ tự từ file JSON."""
    if os.path.exists(CLASS_NAMES_FILE):
        with open(CLASS_NAMES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("class_order", []), data.get("class_vi_names", {})
    else:
        # Fallback: đọc thẳng từ thư mục (sorted alphabet)
        data_dir = os.path.join(os.path.dirname(__file__), "merged_dataset")
        order = sorted(os.listdir(data_dir))
        return order, {c: c for c in order}

CLASS_ORDER, CLASS_VI_MAP = load_class_names()
print(f"✅ Đã load {len(CLASS_ORDER)} classes từ class_names.json")

# ── Định nghĩa các model có sẵn ───────────────────────────────────────────
AVAILABLE_MODELS = {
    "mobilenet": {
        "file": "nail_disease_model_v2.keras",
        "name": "MobileNetV2 (Nhanh)",
        "preprocess": tf.keras.applications.mobilenet_v2.preprocess_input,
    },
    "efficientnet": {
        "file": "efficientnet_model.keras",
        "name": "EfficientNetB0 (Cân bằng)",
        "preprocess": tf.keras.applications.efficientnet.preprocess_input,
    },
    "resnet": {
        "file": "resnet_model.keras",
        "name": "ResNet50V2 (Chính xác cao)",
        "preprocess": tf.keras.applications.resnet_v2.preprocess_input,
    },
}

# Cache các model đã tải
_model_cache = {}

def get_model(model_key: str):
    """Tải model theo key, có cache để tránh load lại nhiều lần."""
    if model_key in _model_cache:
        return _model_cache[model_key]

    info = AVAILABLE_MODELS.get(model_key)
    if info is None:
        raise ValueError(f"Không tìm thấy model key: {model_key}")

    model_path = os.path.join(os.path.dirname(__file__), info["file"])
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"File model chưa tồn tại: {model_path}. Hãy chạy train_models.py trước.")

    print(f"⏳ Đang tải model: {info['name']} ({model_path})")
    loaded = tf.keras.models.load_model(model_path)
    _model_cache[model_key] = loaded
    print(f"✅ Đã tải: {info['name']}")
    return loaded


def prepare_image(image_bytes: bytes, preprocess_fn):
    """Xử lý ảnh người dùng tải lên: resize 224x224 và chuẩn hóa đúng chuẩn từng model."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array = preprocess_fn(img_array)
    return img_array


# ── Tải model mặc định khi khởi động ────────────────────────────────────
print("Đang tải model mặc định (MobileNetV2)...")
try:
    get_model("mobilenet")
except FileNotFoundError as e:
    print(f"⚠️  {e}")


# ── Routes ────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    """Trang chủ – truyền danh sách model vào template."""
    models_info = {k: v["name"] for k, v in AVAILABLE_MODELS.items()}
    return render_template("index.html", models=models_info)


@app.route("/models", methods=["GET"])
def list_models():
    """API: trả về danh sách model có sẵn."""
    result = {}
    for key, info in AVAILABLE_MODELS.items():
        path = os.path.join(os.path.dirname(__file__), info["file"])
        result[key] = {
            "name": info["name"],
            "available": os.path.exists(path),
        }
    return jsonify(result)


@app.route("/predict", methods=["POST"])
def predict():
    """Nhận ảnh + model key, trả về kết quả dự đoán top-3."""
    if "file" not in request.files:
        return jsonify({"error": "Không tìm thấy file ảnh."})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Chưa chọn ảnh."})

    model_key = request.form.get("model", "mobilenet")
    if model_key not in AVAILABLE_MODELS:
        return jsonify({"error": f"Model không hợp lệ: {model_key}"})

    try:
        model_info = AVAILABLE_MODELS[model_key]
        model = get_model(model_key)
        preprocess_fn = model_info["preprocess"]

        img_bytes = file.read()
        processed_image = prepare_image(img_bytes, preprocess_fn)

        predictions = model.predict(processed_image, verbose=0)
        probs = predictions[0]

        # Top-3 predictions
        top3_indices = np.argsort(probs)[::-1][:3]
        top3 = []
        for idx in top3_indices:
            folder_name = CLASS_ORDER[idx] if idx < len(CLASS_ORDER) else f"Class_{idx}"
            vi_name = CLASS_VI_MAP.get(folder_name, folder_name)
            top3.append({
                "rank": len(top3) + 1,
                "class_id": int(idx),
                "folder_name": folder_name,
                "vi_name": vi_name,
                "confidence": f"{float(probs[idx]) * 100:.2f}%",
            })

        return jsonify({
            "model_used": model_info["name"],
            "prediction": top3[0]["vi_name"],
            "confidence": top3[0]["confidence"],
            "top3": top3,
        })

    except FileNotFoundError as e:
        return jsonify({"error": str(e)})
    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)