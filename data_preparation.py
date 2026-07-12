# data_preparation.py
import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import pickle

class DataPreparation:
    def __init__(self, data_dir="datasets", img_size=(64, 64)):
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.X = []
        self.y = []
        
    def load_dataset(self):
        """Load and preprocess all images"""
        print("="*60)
        print("DATA PREPARATION")
        print("="*60)
        
        categories = {
            'open_eyes': 0,
            'closed_eyes': 1
        }
        
        for category, label in categories.items():
            path = self.data_dir / category
            if not path.exists():
                print(f"Warning: {path} not found")
                continue
            
            files = list(path.glob("*.jpg")) + list(path.glob("*.png")) + list(path.glob("*.jpeg"))
            print(f"\nLoading {category}: {len(files)} images")
            
            for i, img_path in enumerate(files):
                if i % 500 == 0:
                    print(f"  Processed: {i}/{len(files)}")
                
                try:
                    # Read and preprocess
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    
                    img = cv2.resize(img, self.img_size)
                    img = img / 255.0  # Normalize
                    
                    self.X.append(img)
                    self.y.append(label)
                    
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        # Convert to numpy
        self.X = np.array(self.X)
        self.y = np.array(self.y)
        
        print(f"\n✅ Total loaded: {len(self.X)} images")
        print(f"   Open eyes (0): {np.sum(self.y == 0)}")
        print(f"   Closed eyes (1): {np.sum(self.y == 1)}")
        print(f"   Image shape: {self.X[0].shape}")
        
        return self.X, self.y
    
    def split_and_save(self, test_size=0.2):
        """Split data and save"""
        if len(self.X) == 0:
            print("❌ No data loaded!")
            return None
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
        )
        
        # Further split train into train/val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        print(f"\n📊 Data Split:")
        print(f"   Train: {len(X_train)}")
        print(f"   Validation: {len(X_val)}")
        print(f"   Test: {len(X_test)}")
        
        # Save preprocessed data
        save_dir = Path("preprocessed_data")
        save_dir.mkdir(exist_ok=True)
        
        data_dict = {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }
        
        with open(save_dir / "data.pkl", 'wb') as f:
            pickle.dump(data_dict, f)
        
        print(f"✅ Saved to {save_dir}/data.pkl")
        
        return data_dict

if __name__ == "__main__":
    prep = DataPreparation()
    prep.load_dataset()
    prep.split_and_save()