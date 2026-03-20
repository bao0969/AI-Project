"""
train_models.py – Huấn luyện 2 mô hình mới: EfficientNetB0 và ResNet50V2
Cả hai mô hình:
  - Dùng pretrained ImageNet weights (transfer learning)
  - Xử lý class imbalance bằng class_weight
  - Lưu class_names.json đúng thứ tự
  - Có EarlyStopping + ReduceLROnPlateau

Usage:
    python train_models.py
"""

import tensorflow as tf
import os
import json
import numpy as np

# ── Cấu hình ───────────────────────────────────────────────────────────────
DATA_DIR   = r"C:\Users\Uncle Bao\Desktop\AI\merged_dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS     = 30
SEED       = 123
AUTOTUNE   = tf.data.AUTOTUNE

VI_NAMES_MAP = {
    '(Lindsay_s and half nailes nails)': 'Móng nửa trắng nửa đỏ (Lindsay)',
    'Acral_Lentiginous_Melanoma':        'Ung thư hắc tố móng (Melanoma)',
    'Darier_s disease':                  'Bệnh Darier',
    'Muehrck-e_s lines':                 'Đường Muehrcke',
    'Muehrck-e_s nails yellow':          'Đường Muehrcke và Móng vàng',
    'Onychogryphosis':                   'Bệnh phì đại móng (Móng sừng hươu)',
    'aloperia areata':                   'Rụng tóc từng mảng (Alopecia areata)',
    'beau_s lines':                      'Rãnh Beau (Đường hằn ngang)',
    'bluish nail':                       'Móng tay xanh bầm',
    'clubbing':                          'Ngón tay dùi trống',
    'eczema':                            'Chàm móng (Eczema)',
    'healthy':                           'Móng khỏe mạnh',
    'hemmorrage splinter':               'Xuất huyết vệt (Splinter hemorrhage)',
    'koilonychia':                       'Móng hình thìa (Koilonychia)',
    'leukonychia':                       'Móng trắng (Leukonychia)',
    'lunula red':                        'Liềm móng đỏ (Red lunula)',
    'nail pale':                         'Móng nhợt nhạt',
    'nail terry_s':                      'Móng Terry',
    'nail white':                        'Móng đốm trắng',
    'nails yellow':                      'Hội chứng móng vàng',
    'onycholycis':                       'Bệnh bong móng (Onycholysis)',
    'onychomycosis':                     'Nấm móng (Onychomycosis)',
    'pitting':                           'Bệnh rỗ móng (Pitting)',
    'psoriasis':                         'Vảy nến móng (Psoriasis)',
}

# ── Hàm tính class_weight ──────────────────────────────────────────────────
def compute_class_weights(class_names, data_dir):
    """Tính trọng số class để bù đắp mất cân bằng dữ liệu."""
    counts = {}
    for cls in class_names:
        folder_path = os.path.join(data_dir, cls)
        counts[cls] = len([
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
        ])
    total = sum(counts.values())
    n_cls = len(class_names)
    weights = {}
    print("\n📊 Phân bố dữ liệu & trọng số:")
    for i, cls in enumerate(class_names):
        n = counts[cls]
        w = total / (n_cls * n) if n > 0 else 1.0
        weights[i] = round(w, 4)
        bar = "█" * min(int(n / 50), 20)
        print(f"  [{i:2d}] {cls:<40} {n:4d} ảnh │{bar:<20}│ weight={w:.2f}")
    return weights


# ── Hàm load dataset ────────────────────────────────────────────────────────
def load_datasets():
    print("📂 Đang tải dữ liệu...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="training", seed=SEED,
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
    )
    return train_ds, val_ds


# ── Hàm lưu class_names.json ────────────────────────────────────────────────
def save_class_names(class_names):
    data = {
        "class_order": class_names,
        "class_vi_names": {c: VI_NAMES_MAP.get(c, c) for c in class_names}
    }
    path = os.path.join(os.path.dirname(DATA_DIR), "class_names.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Đã lưu class_names.json → {path}")


# ── Callbacks dùng chung ─────────────────────────────────────────────────────
def get_callbacks(model_name: str):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=f"{model_name}_best.keras",
            monitor='val_accuracy', save_best_only=True, verbose=0
        ),
    ]


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1: EfficientNetB0
# Ưu điểm: Accuracy cao hơn MobileNetV2, tốc độ nhanh, ít tham số
# Phù hợp: Khi cần cân bằng giữa tốc độ và độ chính xác
# ══════════════════════════════════════════════════════════════════════════════
def train_efficientnet(train_ds, val_ds, class_names, class_weight):
    print("\n" + "═" * 60)
    print("🟢 MODEL 1: EfficientNetB0")
    print("═" * 60)

    data_aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomBrightness(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])

    def preprocess_eff(image, label):
        return tf.keras.applications.efficientnet.preprocess_input(image), label

    train_pipeline = (train_ds
        .map(lambda x, y: (data_aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
        .map(preprocess_eff, num_parallel_calls=AUTOTUNE)
        .unbatch().shuffle(10000).batch(BATCH_SIZE).prefetch(AUTOTUNE))
    val_pipeline = (val_ds
        .map(preprocess_eff, num_parallel_calls=AUTOTUNE)
        .cache().prefetch(AUTOTUNE))

    # Giai đoạn 1: Frozen base – train nhanh lớp classifier
    print("\n🔒 Giai đoạn 1: Frozen base (10 epochs)...")
    base = tf.keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3), include_top=False, weights='imagenet'
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.fit(train_pipeline, validation_data=val_pipeline,
              epochs=10, callbacks=get_callbacks("efficientnet_stage1"),
              class_weight=class_weight, verbose=1)

    # Giai đoạn 2: Fine-tune toàn bộ
    print("\n🔓 Giai đoạn 2: Fine-tune toàn bộ (thêm tối đa 20 epochs)...")
    base.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    history = model.fit(train_pipeline, validation_data=val_pipeline,
                        epochs=20, callbacks=get_callbacks("efficientnet"),
                        class_weight=class_weight, verbose=1)

    model.save('efficientnet_model.keras')
    print("✅ Đã lưu: efficientnet_model.keras")

    val_loss, val_acc = model.evaluate(val_pipeline, verbose=0)
    print(f"📈 EfficientNetB0 Val Accuracy: {val_acc*100:.2f}%")
    return val_acc


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2: ResNet50V2
# Ưu điểm: Kiến trúc residual mạnh, tốt với ảnh phức tạp, ít bị vanishing gradient
# Phù hợp: Khi cần độ chính xác cao trên dataset có nhiều variation
# ══════════════════════════════════════════════════════════════════════════════
def train_resnet(train_ds, val_ds, class_names, class_weight):
    print("\n" + "═" * 60)
    print("🔵 MODEL 2: ResNet50V2")
    print("═" * 60)

    data_aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.15),
        tf.keras.layers.RandomContrast(0.15),
    ])

    def preprocess_res(image, label):
        return tf.keras.applications.resnet_v2.preprocess_input(image), label

    train_pipeline = (train_ds
        .map(lambda x, y: (data_aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
        .map(preprocess_res, num_parallel_calls=AUTOTUNE)
        .unbatch().shuffle(10000).batch(BATCH_SIZE).prefetch(AUTOTUNE))
    val_pipeline = (val_ds
        .map(preprocess_res, num_parallel_calls=AUTOTUNE)
        .cache().prefetch(AUTOTUNE))

    # Giai đoạn 1: Frozen base
    print("\n🔒 Giai đoạn 1: Frozen base (10 epochs)...")
    base = tf.keras.applications.ResNet50V2(
        input_shape=(224, 224, 3), include_top=False, weights='imagenet'
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.fit(train_pipeline, validation_data=val_pipeline,
              epochs=10, callbacks=get_callbacks("resnet_stage1"),
              class_weight=class_weight, verbose=1)

    # Giai đoạn 2: Fine-tune 50 layer cuối
    print("\n🔓 Giai đoạn 2: Fine-tune 50 lớp cuối (thêm tối đa 20 epochs)...")
    for layer in base.layers[-50:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(5e-6),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    history = model.fit(train_pipeline, validation_data=val_pipeline,
                        epochs=20, callbacks=get_callbacks("resnet"),
                        class_weight=class_weight, verbose=1)

    model.save('resnet_model.keras')
    print("✅ Đã lưu: resnet_model.keras")

    val_loss, val_acc = model.evaluate(val_pipeline, verbose=0)
    print(f"📈 ResNet50V2 Val Accuracy: {val_acc*100:.2f}%")
    return val_acc


# ── MAIN ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 BẮT ĐẦU HUẤN LUYỆN 2 MÔ HÌNH MỚI")
    print("=" * 60)

    train_ds, val_ds = load_datasets()
    class_names = train_ds.class_names
    print(f"\n✅ {len(class_names)} classes: {class_names}")

    class_weight = compute_class_weights(class_names, DATA_DIR)
    save_class_names(class_names)

    # Train cả 2 mô hình
    acc_eff  = train_efficientnet(train_ds, val_ds, class_names, class_weight)
    acc_res  = train_resnet(train_ds, val_ds, class_names, class_weight)

    print("\n" + "=" * 60)
    print("📊 KẾT QUẢ TỔNG KẾT:")
    print(f"  EfficientNetB0 → Val Accuracy: {acc_eff*100:.2f}%")
    print(f"  ResNet50V2     → Val Accuracy: {acc_res*100:.2f}%")
    print("=" * 60)
    print("\n✅ Hoàn tất! Hãy chạy compare_models.py để xem so sánh chi tiết.")
