import os
import shutil
import pandas as pd

# Paths
KAGGLE_DIR = r"C:\Users\Uncle Bao\.cache\kagglehub\datasets\nikhilgurav21\nail-disease-detection-dataset\versions\1\data\train"
ROBOFLOW_DIR = r"C:\Users\Uncle Bao\Desktop\AI\nail-disease-classification-1"
MERGED_DIR = r"C:\Users\Uncle Bao\Desktop\AI\merged_dataset"

# Mapping Kaggle classes to Roboflow/Standard names
KAGGLE_MAP = {
    "Acral_Lentiginous_Melanoma": "Acral_Lentiginous_Melanoma",
    "Healthy_Nail": "healthy",
    "Onychogryphosis": "Onychogryphosis",
    "blue_finger": "bluish nail",
    "clubbing": "clubbing",
    "pitting": "pitting"
}

os.makedirs(MERGED_DIR, exist_ok=True)

def copy_images(src, dst):
    if not os.path.exists(src): return
    for root, dirs, files in os.walk(src):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                os.makedirs(dst, exist_ok=True)
                shutil.copy2(os.path.join(root, file), os.path.join(dst, file))

# 1. Process Kaggle
print("Processing Kaggle dataset...")
for k_folder, standard_name in KAGGLE_MAP.items():
    src_path = os.path.join(KAGGLE_DIR, k_folder)
    dst_path = os.path.join(MERGED_DIR, standard_name)
    copy_images(src_path, dst_path)

# 2. Process Roboflow (using CSV parsing logic)
print("Processing Roboflow dataset...")
for split in ['train', 'valid', 'test']:
    csv_path = os.path.join(ROBOFLOW_DIR, split, "_classes.csv")
    if not os.path.exists(csv_path): continue
    
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    label_cols = cols[1:]
    
    for _, row in df.iterrows():
        active_cols = [c.strip() for c in label_cols if row[c] == 1]
        class_name = " ".join(active_cols)
        if not class_name: class_name = "Unknown"
        
        src_file = os.path.join(ROBOFLOW_DIR, split, row[cols[0]])
        dst_folder = os.path.join(MERGED_DIR, class_name)
        
        if os.path.exists(src_file):
            os.makedirs(dst_folder, exist_ok=True)
            shutil.copy2(src_file, os.path.join(dst_folder, row[cols[0]]))

print(f"Merge complete! Dataset located at: {MERGED_DIR}")
