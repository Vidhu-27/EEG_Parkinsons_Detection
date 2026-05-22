import os
import mne
import numpy as np

def load_eeg_file(filepath):
    """
    Reads an EEG file (.fif, .edf, .set, .npy) and returns an MNE Raw object.
    Automatically handles standard file formats used in PhysioNet and OpenNeuro.
    """
    if filepath.endswith('.fif'):
        return mne.io.read_raw_fif(filepath, preload=True, verbose=False)
    elif filepath.endswith('.edf'):
        return mne.io.read_raw_edf(filepath, preload=True, verbose=False)
    elif filepath.endswith('.set'):
        return mne.io.read_raw_eeglab(filepath, preload=True, verbose=False)
    elif filepath.endswith('.bdf'):
        return mne.io.read_raw_bdf(filepath, preload=True, verbose=False)
    elif filepath.endswith('.eeg'):
        import os
        try:
            return mne.io.read_raw_nihon(filepath, preload=True, verbose=False)
        except Exception:
            vhdr_path = filepath.replace('.eeg', '.vhdr')
            if os.path.exists(vhdr_path):
                return mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)
            raise ValueError(f"Could not load {filepath} natively. MNE usually requires a matching .vhdr file for BrainVision .eeg data.")
    elif filepath.endswith('.npy'):
        # Dummy Raw object loading if saved as npy via fallback/custom pipeline
        data = np.load(filepath)
        n_channels = data.shape[0] if len(data.shape) > 1 else 1
        info = mne.create_info(ch_names=[f'EEG_{i}' for i in range(1, n_channels + 1)], sfreq=250, ch_types='eeg')
        return mne.io.RawArray(data, info, verbose=False)
    else:
        raise ValueError(f"Unsupported file format for {filepath}")

def get_label_from_filename(filepath):
    """
    Extracts label from filename if available (e.g., subject_001_1.fif -> 1).
    For synthetic data logic.
    """
    filename = os.path.basename(filepath)
    try:
        label_str = filename.split('_')[-1].split('.')[0]
        return int(label_str)
    except Exception:
        return None

def parse_bids_labels(tsv_path):
    """
    Reads a BIDS participants.tsv file and maps 'participant_id' to binary labels:
    1 for Parkinson's (e.g., 'PD', 'Parkinsons'), 0 for Control (e.g., 'Control', 'HC').
    """
    import pandas as pd
    if not os.path.exists(tsv_path):
        print(f"Metadata file {tsv_path} not found.")
        return {}
        
    df = pd.read_csv(tsv_path, sep='\t')
    labels_dict = {}
    
    # Identify the correct column for diagnosis/group
    label_col = None
    for col in ['group', 'diagnosis', 'phenotype', 'status']:
        if col in df.columns:
            label_col = col
            break
            
    for _, row in df.iterrows():
        pid_raw = str(row['participant_id']).lower()
        clean_pid = pid_raw.replace('sub-', '')
        
        # If we have an explicit label column, use it. Otherwise fallback to the participant ID string
        if label_col:
            status = str(row[label_col]).lower()
        else:
            status = pid_raw
            
        if 'pd' in status or 'parkinson' in status:
            labels_dict[clean_pid] = 1
        elif 'control' in status or 'hc' in status or 'healthy' in status:
            labels_dict[clean_pid] = 0
            
    if not labels_dict:
        print("Could not infer labels from participants.tsv")
        
    return labels_dict
