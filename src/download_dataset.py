import os
import openneuro
import argparse

def download_openneuro_heavy_dataset(target_dir="data/real"):
    """
    Downloads the massive OpenNeuro dataset ds007526.
    This dataset contains robust clinical EEG arrays from Parkinson's patients
    capturing both resting-state and walking conditions perfectly.
    """
    os.makedirs(target_dir, exist_ok=True)
    print(f"Downloading massive OpenNeuro dataset ds007526 to {target_dir}...")
    
    # Using openneuro-py to download the entire dataset
    openneuro.download(dataset="ds007526", target_dir=target_dir)
    print("Download completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download heavy clinical dataset ds007526")
    parser.add_argument("--dir", type=str, default="data/real", help="Target directory for the dataset")
    args = parser.parse_args()
    
    download_openneuro_heavy_dataset(target_dir=args.dir)
