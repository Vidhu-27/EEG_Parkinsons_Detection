import mne

def load_edf(file_path):
    """
    Loads an EDF file using MNE-Python.
    
    Args:
        file_path (str): Path to the .edf file.
        
    Returns:
        raw: mne.io.Raw object containing the EEG data.
    """
    # preload=True loads data into memory for faster processing
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    return raw

def get_channels_data(raw):
    """
    Extracts numerical data and channel names from the raw object.
    
    Args:
        raw: mne.io.Raw object.
        
    Returns:
        data (np.ndarray): 2D array of shape (n_channels, n_samples).
        times (np.ndarray): 1D array of time points.
        ch_names (list): List of channel names.
    """
    data, times = raw[:]
    return data, times, raw.ch_names
