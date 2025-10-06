"""
ASL Translation System - Feature Extraction and Model Training
Run this after setup_and_download.py
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

class ASLProcessor:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def extract_landmarks(self, video_path, max_frames=45):
        """Extract MediaPipe landmarks from video"""
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            return None
        
        landmarks_sequence = []
        frame_count = 0
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize for faster processing
            frame = cv2.resize(frame, (640, 480))
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.holistic.process(rgb_frame)
            
            # Extract landmarks
            frame_landmarks = self._extract_frame_landmarks(results)
            landmarks_sequence.append(frame_landmarks)
            frame_count += 1
        
        cap.release()
        
        if len(landmarks_sequence) == 0:
            return None
        
        return np.array(landmarks_sequence)
    
    def _extract_frame_landmarks(self, results):
        """Extract landmarks from single frame - SIMPLIFIED VERSION"""
        landmarks = []
        
        # Pose landmarks - key upper body points only (11 points × 4 = 44 values)
        pose_indices = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]  # Upper body
        if results.pose_landmarks:
            for i in pose_indices:
                if i < len(results.pose_landmarks.landmark):
                    lm = results.pose_landmarks.landmark[i]
                    landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        
        # Pad pose to fixed size
        while len(landmarks) < 48:  # 12 * 4
            landmarks.append(0.0)
        
        # Left hand landmarks (21 points × 3 = 63 values)
        if results.left_hand_landmarks:
            for lm in results.left_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)
        
        # Right hand landmarks (21 points × 3 = 63 values)
        if results.right_hand_landmarks:
            for lm in results.right_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)
        
        return landmarks  # Total: 48 + 63 + 63 = 174 features
    
    def process_all_videos(self):
        """Process all downloaded videos"""
        videos_path = Path("data/videos")
        
        if not videos_path.exists():
            print("❌ No videos found! Run setup_and_download.py first")
            return None
        
        print("🔄 EXTRACTING FEATURES...")
        processed_data = []
        
        for word_dir in videos_path.iterdir():
            if word_dir.is_dir():
                word = word_dir.name
                video_files = list(word_dir.glob("*.mp4"))
                
                print(f"Processing {word}: {len(video_files)} videos")
                
                for video_file in tqdm(video_files, desc=f"Processing {word}"):
                    try:
                        landmarks = self.extract_landmarks(video_file)
                        
                        if landmarks is not None and len(landmarks) > 5:  # At least 5 frames
                            processed_data.append({
                                'word': word,
                                'landmarks': landmarks,
                                'video_file': video_file.name
                            })
                    except Exception as e:
                        print(f"❌ Error processing {video_file.name}: {e}")
        
        print(f"✅ Processed {len(processed_data)} videos successfully")
        return processed_data
    
    def prepare_training_data(self, processed_data, sequence_length=30):
        """Prepare data for training"""
        print(f"📊 PREPARING TRAINING DATA...")
        
        # Filter words with enough samples
        word_counts = {}
        for item in processed_data:
            word = item['word']
            word_counts[word] = word_counts.get(word, 0) + 1
        
        valid_words = [word for word, count in word_counts.items() if count >= 2]
        filtered_data = [item for item in processed_data if item['word'] in valid_words]
        
        print(f"Valid words: {valid_words}")
        print(f"Filtered dataset: {len(filtered_data)} samples")
        
        # Guard rails: need enough classes and samples
        if len(valid_words) < 2:
            print("❌ Need at least 2 classes with >=2 samples each to train.")
            return None
        if len(filtered_data) < 4:
            print("❌ Not enough samples after filtering. Collect more videos.")
            return None
        
        # Prepare sequences
        sequences = []
        labels = []
        
        for item in filtered_data:
            landmarks = item['landmarks']
            word = item['word']
            
            # Pad or truncate sequence
            if len(landmarks) < sequence_length:
                # Repeat last frame
                last_frame = landmarks[-1]
                padding = np.tile(last_frame, (sequence_length - len(landmarks), 1))
                padded_sequence = np.vstack([landmarks, padding])
            else:
                # Take middle portion
                start_idx = (len(landmarks) - sequence_length) // 2
                padded_sequence = landmarks[start_idx:start_idx + sequence_length]
            
            sequences.append(padded_sequence)
            labels.append(word)
        
        X = np.array(sequences)
        y = np.array(labels)
        
        print(f"Final dataset shape: {X.shape}")
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        print(f"Training: {X_train.shape[0]}, Testing: {X_test.shape[0]}")
        print(f"Classes: {self.label_encoder.classes_}")
        
        return X_train, X_test, y_train, y_test
    
    def build_model(self, input_shape, num_classes):
        """Build LSTM model"""
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=input_shape),
            BatchNormalization(),
            Dropout(0.3),
            
            LSTM(64, return_sequences=False),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, X_train, X_test, y_train, y_test):
        """Train the model"""
        print("🚀 TRAINING MODEL...")
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = y_train.shape[1]
        
        model = self.build_model(input_shape, num_classes)
        
        print("Model built successfully!")
        model.summary()
        
        # Callbacks
        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True),
            ModelCheckpoint('models/asl_model.h5', save_best_only=True)
        ]
        
        # Train
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=50,
            batch_size=8,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"\n✅ Training complete!")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Save model info
        model_info = {
            'classes': self.label_encoder.classes_.tolist(),
            'label_encoder': self.label_encoder,
            'test_accuracy': test_accuracy,
            'sequence_length': X_train.shape[1],
            'feature_dimensions': X_train.shape[2]
        }
        
        with open('models/model_info.pkl', 'wb') as f:
            pickle.dump(model_info, f)
        
        # Plot training history
        self.plot_training_history(history)
        
        return model
    
    def plot_training_history(self, history):
        """Plot training history"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig('visualizations/training_history.png', dpi=300)
        plt.show()

def main():
    """Main processing function"""
    print("🔄 ASL FEATURE EXTRACTION & TRAINING")
    print("=" * 50)
    
    # Ensure output directories exist (in case setup script wasn't run)
    os.makedirs('models', exist_ok=True)
    os.makedirs('visualizations', exist_ok=True)
    
    processor = ASLProcessor()
    
    # Step 1: Extract features
    processed_data = processor.process_all_videos()
    if not processed_data:
        return
    
    # Step 2: Prepare training data
    result = processor.prepare_training_data(processed_data)
    if result is None:
        print("❌ Not enough data to prepare training sets. Ensure at least 2 videos per word.")
        return
    X_train, X_test, y_train, y_test = result
    
    # Step 3: Train model
    model = processor.train_model(X_train, X_test, y_train, y_test)
    
    print("\n🎉 TRAINING COMPLETE!")
    print("📁 Files created:")
    print("  - models/asl_model.h5")
    print("  - models/model_info.pkl")
    print("  - visualizations/training_history.png")
    print("\n➡️ Next step: Run real_time_translator.py")

if __name__ == "__main__":
    main()