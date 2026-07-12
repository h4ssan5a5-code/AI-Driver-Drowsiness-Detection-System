# train_lstm_fast.py - Optimized Version
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import numpy as np
import cv2
import pickle
import os
from pathlib import Path
from tqdm import tqdm  # Progress bar

class FastLSTMTrainer:
    def __init__(self, sequence_length=10):
        self.sequence_length = sequence_length
        self.model = None
        self.feature_file = "preprocessed_data/cnn_features.pkl"
        
    def extract_all_features(self):
        """Extract CNN features once and save"""
        print("="*60)
        print("STEP 1: EXTRACTING CNN FEATURES")
        print("="*60)
        
        # Load CNN
        print("Loading CNN model...")
        cnn_model = tf.keras.models.load_model('models/eye_cnn_best.h5')
        
        # Create feature extractor (output before last layer)
        feature_extractor = tf.keras.Model(
            inputs=cnn_model.input,
            outputs=cnn_model.get_layer('dense').output  # Last dense layer
        )
        
        print(f"Feature extractor output shape: {feature_extractor.output_shape}")
        
        # Process all images
        all_features = {'open': [], 'closed': []}
        
        for category, label in [('open_eyes', 'open'), ('closed_eyes', 'closed')]:
            path = Path(f"datasets/{category}")
            if not path.exists():
                continue
            
            files = list(path.glob("*.jpg")) + list(path.glob("*.png"))
            print(f"\nProcessing {len(files)} {category} images...")
            
            # Batch processing for speed
            batch_size = 32
            for i in tqdm(range(0, len(files), batch_size)):
                batch_files = files[i:i+batch_size]
                batch_images = []
                
                for f in batch_files:
                    img = cv2.imread(str(f))
                    if img is not None:
                        img = cv2.resize(img, (64, 64)) / 255.0
                        batch_images.append(img)
                
                if batch_images:
                    batch_array = np.array(batch_images)
                    features = feature_extractor.predict(batch_array, verbose=0)
                    all_features[label].extend(features)
        
        # Save features
        print(f"\nSaving features to {self.feature_file}")
        with open(self.feature_file, 'wb') as f:
            pickle.dump(all_features, f)
        
        print(f"✅ Extracted {len(all_features['open'])} open features")
        print(f"✅ Extracted {len(all_features['closed'])} closed features")
        
        return all_features
    
    def load_or_extract_features(self):
        """Load cached features or extract new"""
        if Path(self.feature_file).exists():
            print("Loading cached features...")
            with open(self.feature_file, 'rb') as f:
                return pickle.load(f)
        else:
            return self.extract_all_features()
    
    def create_sequences(self, all_features):
        """Create temporal sequences from features"""
        print("\n" + "="*60)
        print("STEP 2: CREATING SEQUENCES")
        print("="*60)
        
        sequences = []
        labels = []
        
        # Create sequences for each category
        for label_name, label_val in [('open', 0), ('closed', 1)]:
            features = all_features[label_name]
            print(f"\nCreating sequences from {len(features)} {label_name} features...")
            
            # Sliding window
            for i in range(len(features) - self.sequence_length):
                seq = features[i:i + self.sequence_length]
                sequences.append(seq)
                labels.append(label_val)
        
        X = np.array(sequences)
        y = np.array(labels)
        
        print(f"\n✅ Created {len(X)} sequences")
        print(f"   Shape: {X.shape}")
        print(f"   Open sequences: {np.sum(y == 0)}")
        print(f"   Closed sequences: {np.sum(y == 1)}")
        
        # Split
        from sklearn.model_selection import train_test_split
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    def build_model(self, feature_dim):
        """Build LSTM"""
        print("\n" + "="*60)
        print("STEP 3: BUILDING LSTM MODEL")
        print("="*60)
        
        model = models.Sequential([
            layers.LSTM(64, return_sequences=True, input_shape=(self.sequence_length, feature_dim)),
            layers.Dropout(0.3),
            layers.LSTM(32, return_sequences=False),
            layers.Dropout(0.3),
            layers.Dense(16, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        model.summary()
        return model
    
    def train(self, epochs=30):
        """Fast training"""
        # Get features
        all_features = self.load_or_extract_features()
        
        # Create sequences
        X_train, X_test, y_train, y_test = self.create_sequences(all_features)
        
        if len(X_train) == 0:
            print("❌ No training data!")
            return
        
        # Build model
        self.build_model(X_train.shape[2])
        
        # Callbacks
        checkpoint = callbacks.ModelCheckpoint(
            'models/lstm_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
        
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            verbose=1
        )
        
        print("\n" + "="*60)
        print("STEP 4: TRAINING LSTM")
        print("="*60)
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        history = self.model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=64,  # Larger batch for speed
            callbacks=[checkpoint, early_stop, reduce_lr],
            verbose=1
        )
        
        # Evaluate
        print("\n" + "="*60)
        print("EVALUATION")
        print("="*60)
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=1)
        print(f"Test Accuracy: {test_acc:.4f}")
        
        # Save
        self.model.save('models/lstm_final.h5')
        print("\n✅ Saved to models/lstm_final.h5")
        
        # Plot
        self.plot_history(history)
    
    def plot_history(self, history):
        """Plot training history"""
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        ax1.plot(history.history['accuracy'], label='Train')
        ax1.plot(history.history['val_accuracy'], label='Val')
        ax1.set_title('Accuracy')
        ax1.legend()
        
        ax2.plot(history.history['loss'], label='Train')
        ax2.plot(history.history['val_loss'], label='Val')
        ax2.set_title('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('lstm_training_history.png')
        print("📊 Plot saved to lstm_training_history.png")
        plt.show()

if __name__ == "__main__":
    # Install tqdm if not present
    try:
        from tqdm import tqdm
    except ImportError:
        print("Installing tqdm...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'tqdm'])
        from tqdm import tqdm
    
    trainer = FastLSTMTrainer(sequence_length=10)
    trainer.train(epochs=30)