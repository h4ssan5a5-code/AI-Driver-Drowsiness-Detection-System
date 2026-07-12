# dataset_download.py - Windows Compatible Version
import os
import urllib.request
import zipfile
from pathlib import Path
import ssl

# Disable SSL verification for downloads
ssl._create_default_https_context = ssl._create_unverified_context

def download_file(url, destination):
    """Download file with progress"""
    print(f"Downloading: {url}")
    print(f"Destination: {destination}")
    
    def reporthook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"Progress: {percent}%", end='\r')
    
    urllib.request.urlretrieve(url, destination, reporthook)
    print("\nDownload complete!")

def setup_datasets():
    """Download and setup datasets"""
    
    # Create directories
    datasets_dir = Path("datasets")
    datasets_dir.mkdir(exist_ok=True)
    
    (datasets_dir / "mrl_eye" / "open").mkdir(parents=True, exist_ok=True)
    (datasets_dir / "mrl_eye" / "closed").mkdir(parents=True, exist_ok=True)
    (datasets_dir / "custom" / "open_eyes").mkdir(parents=True, exist_ok=True)
    (datasets_dir / "custom" / "closed_eyes").mkdir(parents=True, exist_ok=True)
    (datasets_dir / "custom" / "yawning").mkdir(parents=True, exist_ok=True)
    (datasets_dir / "custom" / "alert").mkdir(parents=True, exist_ok=True)
    (datasets_dir / "custom" / "drowsy").mkdir(parents=True, exist_ok=True)
    
    print("=" * 50)
    print("DATASET SETUP")
    print("=" * 50)
    
    # Option 1: Download MRL Dataset
    print("\n[1] MRL Eye Dataset (Recommended)")
    print("    URL: http://mrl.cs.vsb.cz/download/eyedataset-mrldataset.zip")
    print("    Size: ~300 MB")
    print("    Contains: 48,000 eye images with labels")
    
    # Option 2: Download CEW Dataset  
    print("\n[2] CEW Dataset (Smaller)")
    print("    URL: http://parnec.nuaa.edu.cn/_upload/article/files/b8/0d/4adc9e3e4bceb6231a7e3117b2e8/ClosedEyesInTheWild.zip")
    print("    Size: ~50 MB")
    print("    Contains: Closed eye images")
    
    print("\n" + "=" * 50)
    print("MANUAL DOWNLOAD INSTRUCTIONS:")
    print("=" * 50)
    print("1. Open browser and go to: http://mrl.cs.vsb.cz/eyedataset")
    print("2. Click 'Download dataset' button")
    print("3. Extract zip to: datasets/mrl_eye/")
    print("4. Or use the direct download function below")
    
    choice = input("\nDownload automatically? (y/n): ").lower()
    
    if choice == 'y':
        try:
            # Try to download CEW (smaller, easier)
            cew_url = "http://parnec.nuaa.edu.cn/_upload/article/files/b8/0d/4adc9e3e4bceb6231a7e3117b2e8/ClosedEyesInTheWild.zip"
            zip_path = "datasets/cew_dataset.zip"
            
            download_file(cew_url, zip_path)
            
            print("Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall("datasets/cew/")
            
            os.remove(zip_path)
            print("CEW Dataset ready!")
            
        except Exception as e:
            print(f"Error: {e}")
            print("Please download manually from the URLs above")
    
    print("\n" + "=" * 50)
    print("DIRECTORY STRUCTURE CREATED:")
    print("=" * 50)
    for path in sorted(datasets_dir.rglob("*")):
        if path.is_dir():
            print(f"  {path}")

if __name__ == "__main__":
    setup_datasets()