import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from src.data_loader import parse_bids_labels, load_eeg_file
from src.download_dataset import download_openneuro_heavy_dataset
from src.preprocessing import process_pipeline
from src.model import build_mega_model, build_clustering_model

def extract_all_features(files, labels_dict):
    X_all, y_all = [], []
    for f in files:
        filename = os.path.basename(f)
        pid_raw = filename.split('_')[0]
        clean_pid = pid_raw.replace('sub-', '').lower()
        if clean_pid not in labels_dict:
            continue
            
        try:
            raw = load_eeg_file(f)
            feats = process_pipeline(raw)
            if len(feats) > 0:
                X_all.extend(feats)
                y_all.extend([labels_dict[clean_pid]] * len(feats))
        except Exception as e:
            print(f"Failed to process {f} (Skipping...)")
            
    return np.array(X_all), np.array(y_all)

def main():
    data_dir = "data/real"
    tsv_path = os.path.join(data_dir, "participants.tsv")
    
    print("Initiating full BIDS synchronization of generic heavy ds007526 dataset (resumes automatically if disconnected)...")
    download_openneuro_heavy_dataset(target_dir=data_dir)
        
    labels_dict = parse_bids_labels(tsv_path)
    if not labels_dict: return
    
    eeg_files = []
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith('.bdf') or f.endswith('.set') or f.endswith('.fif') or f.endswith('.eeg') or f.endswith('.vhdr'):
                eeg_files.append(os.path.join(root, f))
                
    if len(eeg_files) == 0: return
    
    print(f"Extracting 1D Band Power Features across {len(eeg_files)} robust files... this may take minutes.")
    X, y = extract_all_features(eeg_files, labels_dict)
    
    if len(X) == 0:
        print("Failure: No valid numerical epoch features could be pulled from the patients.")
        return
        
    print(f"Successfully processed {len(X)} structural wave epochs (95 physical variables each).")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Fitting the robust Stacking Mega-Model (SVM + Regression + Trees)...")
    model = build_mega_model()
    model.fit(X_train, y_train)
    
    acc = model.score(X_test, y_test)
    print(f"\nFinal Stacking ML True Accuracy Validation Score: {acc*100:.2f}%")
    
    print("\nExecuting Unsupervised K-Means Biological Clustering Maps...")
    kmeans = build_clustering_model()
    kmeans.fit(np.vstack((X_train, X_test))) # Mapped blindly devoid of labels
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/best_model.pkl")
    joblib.dump(kmeans, "models/kmeans_cluster.pkl")
    print("Massive Machine Learning suite definitively saved securely in models/ directory!")

if __name__ == "__main__":
    main()
