# train_cnn.py
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import os

class EyeStateTrainer:
    def __init__(self):
        self.model = None
        self.history = None
        self.img_size = (64, 64)
        
    def load_data(self):
        """Load preprocessed data"""
        print("Loading preprocessed data...")
        with open("preprocessed_data/data.pkl", 'rb') as f:
            data = pickle.load(f)
        return data
    
    def build_model(self):
        """Build advanced CNN architecture"""
        model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), padding='same', input_shape=(*self.img_size, 3)),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(32, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(64, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Classifier
            layers.GlobalAveragePooling2D(),
            layers.Dense(256),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Dropout(0.5),
            layers.Dense(128),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compile
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        self.model = model
        print("\n✅ Model Architecture:")
        model.summary()
        return model
    
    def train(self, epochs=50, batch_size=32):
        """Train the model"""
        # Load data
        data = self.load_data()
        X_train, y_train = data['X_train'], data['y_train']
        X_val, y_val = data['X_val'], data['y_val']
        X_test, y_test = data['X_test'], data['y_test']
        
        print(f"\n🚀 Training Configuration:")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Train samples: {len(X_train)}")
        print(f"   Val samples: {len(X_val)}")
        
        # Data augmentation
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            brightness_range=[0.8, 1.2]
        )
        
        # Callbacks
        checkpoint = callbacks.ModelCheckpoint(
            'models/eye_cnn_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        tensorboard = callbacks.TensorBoard(log_dir='./logs', histogram_freq=1)
        
        # Train
        print("\n⏳ Starting training...")
        self.history = self.model.fit(
            datagen.flow(X_train, y_train, batch_size=batch_size),
            validation_data=(X_val, y_val),
            epochs=epochs,
            callbacks=[checkpoint, early_stop, reduce_lr, tensorboard],
            verbose=1
        )
        
        # Evaluate on test set
        print("\n📊 Test Set Evaluation:")
        test_results = self.model.evaluate(X_test, y_test, verbose=1)
        for name, value in zip(self.model.metrics_names, test_results):
            print(f"   {name}: {value:.4f}")
        
        # Save final model
        os.makedirs("models", exist_ok=True)
        self.model.save('models/eye_cnn_final.h5')
        print("\n✅ Models saved:")
        print("   - models/eye_cnn_best.h5 (best validation)")
        print("   - models/eye_cnn_final.h5 (final)")
        
        # Plot and save
        self.plot_results()
        
    def plot_results(self):
        """Plot training history"""
        if self.history is None:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision & Recall
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Train Precision')
            axes[1, 0].plot(self.history.history['val_precision'], label='Val Precision')
            axes[1, 0].plot(self.history.history['recall'], label='Train Recall')
            axes[1, 0].plot(self.history.history['val_recall'], label='Val Recall')
            axes[1, 0].set_title('Precision & Recall')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # AUC
        if 'auc' in self.history.history:
            axes[1, 1].plot(self.history.history['auc'], label='Train AUC')
            axes[1, 1].plot(self.history.history['val_auc'], label='Val AUC')
            axes[1, 1].set_title('AUC')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300)
        print("📊 Training plots saved to training_history.png")
        plt.show()

if __name__ == "__main__":
    trainer = EyeStateTrainer()
    trainer.build_model()
    trainer.train(epochs=50, batch_size=32)