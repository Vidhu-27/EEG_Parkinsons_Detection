import numpy as np
import mne
import os

def generate_synthetic_eeg(n_samples=20, n_channels=19, sfreq=250, duration=10.0, output_dir="data"):
    """
    Generate synthetic EEG data and save as .fif files for testing the pipeline.
    Half the samples will be labeled Parkinson's (1), half Non-Parkinson's (0).
    """
    os.makedirs(output_dir, exist_ok=True)
    ch_names = [f'EEG_{i}' for i in range(1, n_channels + 1)]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
    
    labels = []
    
    for i in range(n_samples):
        # Generate random base noise for all channels
        data = np.random.randn(n_channels, int(sfreq * duration)) * 1e-5
        
        # Randomly assign class: 1 for Parkinson's, 0 for Control
        label = i % 2 
        
        if label == 1:
            # Inject a simple sine wave in the beta band (e.g., 20 Hz) to simulate a difference 
            # (Note: this is purely for the CNN to learn a synthetic pattern during testing)
            t = np.arange(int(sfreq * duration)) / sfreq
            for ch in range(n_channels):
                data[ch] += 0.5e-5 * np.sin(2 * np.pi * 20 * t)
                
        raw = mne.io.RawArray(data, info, verbose=False)
        filename = os.path.join(output_dir, f"subject_{i:03d}_{label}.fif")
        
        # Native MNE format avoids additional dependencies for saving
        raw.save(filename, overwrite=True, verbose=False)
        labels.append({'filename': filename, 'label': label})
            
    print(f"Generated {n_samples} synthetic EEG files in {output_dir}")
    return labels

if __name__ == "__main__":
    generate_synthetic_eeg(n_samples=20)
