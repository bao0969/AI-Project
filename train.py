"""
train.py – Huấn luyện MobileNetV2 (mô hình gốc, đã được sửa lỗi)
Thay đổi so với phiên bản cũ:
  1. Lưu class_names.json đúng thứ tự alphabet sau khi train
  2. Thêm class_weight để xử lý mất cân bằng dữ liệu
  3. Thêm ReduceLROnPlateau callback
"""

import tensorflow as tf
import os
import json
import numpy as np

DATA_DIR = r"C:\Users\Uncle Bao\Desktop\AI\merged_dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

print("Đang tải dữ liệu từ merged_dataset...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=123,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
val_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=123,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"Tìm thấy {num_classes} loại bệnh:", class_names)

# ── Tính class_weight để xử lý mất cân bằng dữ liệu ──────────────────────
print("\nĐang tính class_weight...")
counts = {}
for folder in class_names:
    folder_path = os.path.join(DATA_DIR, folder)
    counts[folder] = len([f for f in os.listdir(folder_path)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))])

total_samples = sum(counts.values())
class_weight = {}
for i, cls in enumerate(class_names):
    n = counts[cls]
    weight = total_samples / (num_classes * n) if n > 0 else 1.0
    class_weight[i] = round(weight, 4)
    print(f"  [{i}] {cls}: {n} ảnh → weight = {class_weight[i]:.2f}")

# ── Tăng cường dữ liệu ──────────────────────────────────────────────
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
])

def preprocess(image, label):
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

train_dataset = train_dataset.map(lambda x, y: (data_augmentation(x, training=True), y),
                                   num_parallel_calls=tf.data.AUTOTUNE)
train_dataset = train_dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
val_dataset = val_dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.unbatch().shuffle(10000).batch(BATCH_SIZE).prefetch(AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(AUTOTUNE)

# ── Xây dựng mô hình MobileNetV2 ────────────────────────────────────
print("\nThiết lập mô hình MobileNetV2...")
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights='imagenet'
)
base_model.trainable = True

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.00001, decay_steps=1000, decay_rate=0.9
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
]

print("\nBắt đầu huấn luyện MobileNetV2...")
history = model.fit(
    train_dataset, validation_data=val_dataset,
    epochs=30, callbacks=callbacks, class_weight=class_weight
)

model.save('nail_disease_model_v2.keras')
print("\n✅ Đã lưu: nail_disease_model_v2.keras")

# ── Lưu class_names.json (QUAN TRỌNG: đúng thứ tự từ train) ─────────────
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

class_data = {
    "class_order": class_names,
    "class_vi_names": {c: VI_NAMES_MAP.get(c, c) for c in class_names}
}
with open("class_names.json", "w", encoding="utf-8") as f:
    json.dump(class_data, f, ensure_ascii=False, indent=2)

print("✅ Đã lưu class_names.json – đúng thứ tự model đã học!")
print("   Đây là file quan trọng nhất để tránh lỗi mismatch trong app.py")