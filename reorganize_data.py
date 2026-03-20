import pandas as pd
import os
import shutil

base_dir = r"C:\Users\Uncle Bao\Desktop\AI\nail-disease-classification-1"

for split in ['train', 'valid', 'test']:
    csv_path = os.path.join(base_dir, split, '_classes.csv')
    if not os.path.exists(csv_path):
        continue
    
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    
    # Group by the one-hot columns to find the unique combinations
    label_cols = cols[1:]
    
    # Create an output directory for the reorganized data
    out_dir = os.path.join(base_dir, f"{split}_reorganized")
    os.makedirs(out_dir, exist_ok=True)
    
    patterns = df[label_cols].drop_duplicates()
    
    print(f"\n--- Split: {split} ---")
    for _, row in patterns.iterrows():
        active_cols = [c.strip() for c in label_cols if row[c] == 1]
        class_name = " ".join(active_cols)
        print(f"Discovered class: {class_name}")
        
        # Create folder
        class_dir = os.path.join(out_dir, class_name.replace("/", "_").replace(":", "_"))
        os.makedirs(class_dir, exist_ok=True)
        
        # Find all files with this pattern
        mask = (df[label_cols] == row).all(axis=1)
        files = df[mask][cols[0]].tolist()
        
        for f in files:
            src = os.path.join(base_dir, split, f)
            dst = os.path.join(class_dir, f)
            if os.path.exists(src):
                shutil.copy(src, dst)

print("\nDone reorganizing!")
