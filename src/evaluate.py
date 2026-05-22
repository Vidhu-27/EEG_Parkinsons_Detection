import os
import sys
import glob
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import argparse

# Add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_loader import load_eeg_file
from src.preprocessing import process_pipeline

def evaluate_directory(directory, model_path="models/best_model.pkl"):
    if not os.path.exists(model_path):
        print(f"Error: Model not found at '{model_path}'")
        return
        
    model = joblib.load(model_path)
    
    files = []
    for ext in ['*.bdf', '*.edf', '*.fif', '*.set', '*.eeg']:
        files.extend(glob.glob(os.path.join(directory, ext)))
        
    if not files:
        print(f"No valid EEG files found in {directory}")
        return
        
    y_true = []
    y_pred = []
    
    print(f"Evaluating {len(files)} files in {directory} against their filename labels...\n")
    for f in files:
        filename = os.path.basename(f).lower()
        if 'pd' in filename or 'parkinson' in filename:
            true_label = 1
        elif 'control' in filename or 'hc' in filename or 'healthy' in filename:
            true_label = 0
        else:
            print(f"Skipping {filename}: Could not determine ground-truth label from filename.")
            continue
            
        try:
            raw = load_eeg_file(f)
            feats = process_pipeline(raw, epoch_duration=2.0)
            if len(feats) > 0:
                # Get the average probability across all epochs for this file
                preds = model.predict_proba(feats)[:, 1]
                avg_prob = np.mean(preds)
                pred_label = 1 if avg_prob > 0.5 else 0
                
                y_true.append(true_label)
                y_pred.append(pred_label)
        except Exception as e:
            print(f"Failed to process {f} - {e}")
            
    if len(y_true) == 0:
        print("No valid predictions were made.")
        return
        
    # Calculate all metrics exactly as specified in the mathematical formulas
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    print("\n" + "="*55)
    print(f"{'MACHINE LEARNING EVALUATION METRICS':^55}")
    print("="*55)
    print(f"Accuracy:  {acc*100:>6.2f}%")
    print(f"Precision: {prec*100:>6.2f}%  (Positive Predictive Value)")
    print(f"Recall:    {rec*100:>6.2f}%  (Sensitivity / True Positive Rate)")
    print(f"F1-Score:  {f1*100:>6.2f}%  (Harmonic Mean of Prec & Rec)")
    print("-" * 55)
    print("CONFUSION MATRIX:")
    print("                 Predicted Control  |  Predicted PD")
    print(f"Actual Control |        {cm[0,0]:<11} |       {cm[0,1]}")
    print(f"Actual PD      |        {cm[1,0]:<11} |       {cm[1,1]}")
    print("="*55)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model metrics on a directory of EEG files.")
    parser.add_argument("--dir", type=str, required=True, help="Directory containing .eeg files (filenames must contain 'pd' or 'control')")
    parser.add_argument("--model", type=str, default="models/best_model.pkl")
    args = parser.parse_args()
    
    if os.path.exists(args.dir):
        evaluate_directory(args.dir, args.model)
    else:
        print(f"Directory {args.dir} not found.")
