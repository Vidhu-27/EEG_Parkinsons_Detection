import numpy as np
import mne
from scipy import signal

def filter_eeg(raw, l_freq=1.0, h_freq=50.0):
    """
    Apply a bandpass filter to the MNE Raw object.
    Typical range for Parkinson's analysis is 1-50 Hz (captures Delta to Low Gamma).
    """
    # MNE's filter method operates in place when preload=True
    # Using firwin for standard finite impulse response filtering
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin', verbose=False)
    return raw

def extract_epochs(raw, duration=2.0, overlap=0.5):
    """
    Segment the continuous EEG into fixed-length windows (epochs).
    """
    # Create fixed length events spaced by (duration - overlap)
    events = mne.make_fixed_length_events(raw, id=1, start=0, stop=None, duration=duration, overlap=overlap)
    
    # Extract epochs
    epochs = mne.Epochs(raw, events, tmin=0., tmax=duration, baseline=None, preload=True, verbose=False)
    # returns shape: (n_epochs, n_channels, n_times)
    return epochs.get_data(copy=True)

def compute_psd_features(epochs_data, sfreq=500.0):
    """
    Computes absolute power in 5 frequency bands for each epoch and channel.
    Returns: (n_epochs, n_channels * 5 dimensions)
    """
    bands = {'Delta': (1, 4), 'Theta': (4, 8), 'Alpha': (8, 12), 'Beta': (12, 30), 'Gamma': (30, 50)}
    n_epochs, n_channels, n_times = epochs_data.shape
    features = []
    
    # Compute Welch's power spectral density
    freqs, psd = signal.welch(epochs_data, fs=sfreq, nperseg=256, axis=-1)
    
    for i in range(n_epochs):
        epoch_feats = []
        for ch in range(n_channels):
            for band, (fmin, fmax) in bands.items():
                idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
                band_power = np.mean(psd[i, ch, idx_band])
                epoch_feats.append(band_power)
        features.append(epoch_feats)
        
    return np.array(features)

def process_pipeline(raw, epoch_duration=2.0):
    """
    Full pipeline: Filter -> Resample -> Montage Map -> Epoch -> PSD Wave Band Power Extraction
    Returns an array of shape (n_epochs, 95 mathematical features)
    """
    TARGET_SFREQ = 500.0
    UNIVERSAL_CHANNELS = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
    
    if raw.info['sfreq'] != TARGET_SFREQ:
        raw = raw.copy().resample(TARGET_SFREQ, npad='auto')
        
    raw_filtered = filter_eeg(raw)
    available_chs = {ch.lower(): ch for ch in raw_filtered.info['ch_names']}
    raw_data = raw_filtered.get_data()
    mapped_data = np.zeros((len(UNIVERSAL_CHANNELS), raw_data.shape[1]))
    
    for i, target_ch in enumerate(UNIVERSAL_CHANNELS):
        alt_names = [target_ch.lower()]
        if target_ch == 'T3': alt_names.append('t7')
        if target_ch == 'T4': alt_names.append('t8')
        if target_ch == 'T5': alt_names.append('p7')
        if target_ch == 'T6': alt_names.append('p8')
        
        found_ch = next((available_chs[alt] for alt in alt_names if alt in available_chs), None)
        if found_ch:
            ch_idx = raw_filtered.info['ch_names'].index(found_ch)
            mapped_data[i, :] = raw_data[ch_idx, :]
            
    info = mne.create_info(ch_names=UNIVERSAL_CHANNELS, sfreq=TARGET_SFREQ, ch_types='eeg')
    raw_mapped = mne.io.RawArray(mapped_data, info, verbose=False)
    
    epochs_data = extract_epochs(raw_mapped, duration=epoch_duration)
    if len(epochs_data) == 0:
        return np.array([])
        
    # Calculate PSD wave power features (19 channels * 5 wave bands = 95 features per epoch)
    features = compute_psd_features(epochs_data, sfreq=TARGET_SFREQ)
    return features
