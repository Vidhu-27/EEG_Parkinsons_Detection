import os
import numpy as np
import tensorflow as tf
from src.data_loader import load_eeg_file, get_label_from_filename
from src.preprocessing import process_pipeline

class EEGDataGenerator(tf.keras.utils.Sequence):
    """
    Keras Sequence generator for loading EEG files, preprocessing them, 
    and yielding batches of spectrograms for model training.
    """
    def __init__(self, filepaths, labels_dict=None, batch_size=32, epoch_duration=2.0, shuffle=True):
        self.filepaths = filepaths
        self.labels_dict = labels_dict
        self.batch_size = batch_size
        self.epoch_duration = epoch_duration
        self.shuffle = shuffle
        
        self.samples = []
        self._prepare_dataset()
        self.on_epoch_end()
        
    def _prepare_dataset(self):
        print(f"Preparing dataset from {len(self.filepaths)} files...")
        for fp in self.filepaths:
            if self.labels_dict is not None:
                # Expecting patient ID to be somewhere in the filename (e.g., sub-001)
                pid = os.path.basename(fp).split('_')[0].replace('sub-', '')
                label = self.labels_dict.get(pid)
            else:
                label = get_label_from_filename(fp)
                
            if label is None:
                continue
                
            raw = load_eeg_file(fp)
            # Process returns (n_epochs, channels, freqs, times)
            specs = process_pipeline(raw, self.epoch_duration)
            
            if len(specs) == 0:
                continue
                
            for spec in specs:
                # Keras Conv2D expects shape: (height, width, channels)
                # We have (channels, freqs, times) -> transpose to (freqs, times, channels)
                spec_transposed = np.transpose(spec, (1, 2, 0))
                self.samples.append((spec_transposed, label))
                
        self.n_samples = len(self.samples)
        if self.n_samples == 0:
            print("Warning: No valid samples found.")
        else:
            print(f"Extracted {self.n_samples} total epochs (windows) across all files.")

    def __len__(self):
        return int(np.ceil(self.n_samples / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_samples = [self.samples[i] for i in batch_indices]
        
        X = np.array([x[0] for x in batch_samples])
        y = np.array([x[1] for x in batch_samples])
        
        return X, y

    def on_epoch_end(self):
        self.indices = np.arange(self.n_samples)
        if self.shuffle:
            np.random.shuffle(self.indices)
