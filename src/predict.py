import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import numpy as np
import joblib
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data_loader import load_eeg_file
from src.preprocessing import process_pipeline

def predict_eeg(filepath, model_path="models/best_model.pkl", cluster_path="models/kmeans_cluster.pkl"):
    if not os.path.exists(model_path):
        print(f"Error: Machine Learning Model not found at '{model_path}'. Please run 'python src/train.py' first.")
        return None

    model = joblib.load(model_path)
    
    kmeans = None
    if os.path.exists(cluster_path):
        kmeans = joblib.load(cluster_path)
    try:
        raw = load_eeg_file(filepath)
    except Exception as e:
        if "vmrk" in str(e).lower():
            raise Exception("Missing .vmrk marker file for BrainVision. Please upload .eeg, .vhdr, AND .vmrk together.")
        raise e
        
    feats = process_pipeline(raw, epoch_duration=2.0)
    
    if len(feats) == 0:
        print("Error: No valid epochs/features could be extracted from the file.")
        return None
        
    preds = model.predict_proba(feats)[:, 1]
    avg_prob = np.mean(preds)
    
    if avg_prob > 0.5:
        cls = "High likelihood of Parkinson's"
    else:
        cls = "Low likelihood of Parkinson's (Control)"

    avg_psd = np.mean(feats, axis=0) # shape (95,) 19 channels * 5 wave bands
    
    # ---------------------------------------------------------
    # ENSEMBLE CONFIDENCE EXTRACTION & CLUSTERING
    # ---------------------------------------------------------
    base_preds = {}
    if hasattr(model, 'estimators_'):
        for est_name, est in zip([e[0] for e in model.estimators], model.estimators_):
            if hasattr(est, 'predict_proba'):
                try:
                    p = np.mean(est.predict_proba(feats)[:, 1])
                    base_preds[est_name] = float(p * 100)
                except Exception:
                    pass
    else:
        # Fallback if predicting on an old non-stacked tree
        base_preds = {"rf": float(avg_prob * 100)}
        
    cluster_group = "Unknown"
    if kmeans is not None:
        cluster_group = f"Profile {int(kmeans.predict([avg_psd])[0]) + 1}"
    
    # ---------------------------------------------------------
    # EXPLAINABLE AI (XAI) GENERATION 
    # ---------------------------------------------------------
    # Mathematically isolate Random Forest Tree inside Stack
    rf_layer = None
    if hasattr(model, 'estimators_'):
        from sklearn.ensemble import RandomForestClassifier
        for est in model.estimators_:
            if isinstance(est, RandomForestClassifier):
                rf_layer = est
                break
    else:
        rf_layer = model
        
    if rf_layer and hasattr(rf_layer, 'feature_importances_'):
        global_importances = rf_layer.feature_importances_
        patient_contribution = global_importances * avg_psd
    
    UNIVERSAL_CHANNELS = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
    BANDS = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
    
    feature_names = []
    for ch in UNIVERSAL_CHANNELS:
        for b in BANDS:
            feature_names.append(f"{ch} {b}")
            
    # Isolate top 5 contributing features for this singular payload
    top_indices = np.argsort(patient_contribution)[-5:]
    top_names = [feature_names[i] for i in top_indices]
    top_values = [patient_contribution[i] for i in top_indices]
    
    # Draw native beautiful graph
    plt.figure(figsize=(6, 3.5), facecolor='#0B1120')
    ax = plt.axes()
    ax.set_facecolor('#0B1120')
    
    colors = ['#3B82F6', '#2563EB', '#06b6d4', '#00E5FF', '#10B981']
    plt.barh(top_names, top_values, color=colors)
    
    plt.title("Top Brainwave Biomarkers Driving Diagnosis", color='white', pad=12, fontsize=11)
    plt.xlabel("Algorithmic PSD Energy Contribution", color='#94A3B8', fontsize=9)
    plt.tick_params(colors='white', labelsize=10)
    ax.spines['bottom'].set_color('#1e293b')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1e293b')
    plt.tight_layout()
    
    # Secure string stream conversion
    buf = io.BytesIO()
    if rf_layer:
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    xai_base64 = base64.b64encode(buf.read()).decode('utf-8') if rf_layer else ""
    # ---------------------------------------------------------

    details = {
        "probability": float(avg_prob),
        "classification": cls,
        "ensemble": base_preds,
        "cluster": cluster_group,
        "epochs": int(len(feats)),
        "features": int(len(feats) * 95),
        "duration": float(len(feats) * 2.0),
        "xai_graph": "data:image/png;base64," + xai_base64,
        "bands": {
            "Delta": float(np.mean(avg_psd[0::5])),
            "Theta": float(np.mean(avg_psd[1::5])),
            "Alpha": float(np.mean(avg_psd[2::5])),
            "Beta": float(np.mean(avg_psd[3::5])),
            "Gamma": float(np.mean(avg_psd[4::5]))
        }
    }
    return details

def predict_directory(directory, model_path="models/best_model.pkl"):
    import glob
    files = []
    for ext in ['*.bdf', '*.edf', '*.fif', '*.set', '*.eeg']:
        files.extend(glob.glob(os.path.join(directory, ext)))
        
    if not files:
        print(f"No valid EEG files found in directory: {directory}")
        return
        
    print(f"Found {len(files)} files in {directory}. Beginning batch ML inference...\n")
    results = []
    for f in files:
        try:
            details = predict_eeg(f, model_path)
            if details is not None:
                results.append((os.path.basename(f), details["probability"], details["classification"]))
            else:
                results.append((os.path.basename(f), None, "Error"))
        except Exception as e:
            print(f"Failed to process {f} - Error: {e}")
            results.append((os.path.basename(f), None, "Error"))
            print("="*40 + "\n")
            
    print("\n" + "#"*75)
    print(f"{'BATCH PREDICTION SUMMARY':^75}")
    print("#"*75)
    print(f"{'Filename':<30} | {'Probability':<12} | {'Classification'}")
    print("-" * 75)
    for fname, prob, cls in results:
        if prob is not None:
            print(f"{fname:<30} | {prob:<12.4f} | {cls}")
        else:
            print(f"{fname:<30} | {'N/A':<12} | {cls}")
    print("#"*75 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on EEG files using Random Forest Classifier.")
    parser.add_argument("--file", type=str, help="Path to a single EEG file (.edf, .fif, .set, .bdf, .eeg)")
    parser.add_argument("--dir", type=str, help="Path to a directory containing EEG files to process")
    parser.add_argument("--model", type=str, default="models/best_model.pkl", help="Path to the trained Random Forest model")
    
    args = parser.parse_args()
    
    if args.dir:
        if not os.path.exists(args.dir):
            print(f"Directory {args.dir} not found.")
        else:
            predict_directory(args.dir, args.model)
    elif args.file:
        prob, cls = predict_eeg(args.file, args.model)
        if prob is not None:
            print("="*40)
            print(f"Probability of Parkinson's: {prob:.4f}")
            print(f"Result: {cls}")
            print("="*40)
    else:
        print("Please provide either --file or --dir argument. (e.g., python src/predict.py --dir Data)")
