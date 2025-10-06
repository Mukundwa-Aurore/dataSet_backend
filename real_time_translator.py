"""
ASL Real-Time Translator
Run this to start real-time ASL recognition
"""

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import pickle
from collections import deque
import time

class RealTimeASLTranslator:
    def __init__(self):
        print("🚀 Initializing ASL Translator...")
        
        # Load model and info
        try:
            self.model = load_model('models/asl_model.h5')
            with open('models/model_info.pkl', 'rb') as f:
                self.model_info = pickle.load(f)
            
            self.classes = self.model_info['classes']
            self.sequence_length = self.model_info['sequence_length']
            
            print(f"✅ Model loaded! Classes: {self.classes}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("Make sure you've run extract_and_train.py first!")
            return
        
        # Initialize MediaPipe
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize sequence buffer
        self.sequence_buffer = deque(maxlen=self.sequence_length)
        
        # Prediction settings
        self.prediction_buffer = deque(maxlen=5)
        self.confidence_threshold = 0.6
        self.current_prediction = "Ready..."
        self.current_confidence = 0.0
        
        print("✅ Translator ready!")
    
    def extract_landmarks(self, results):
        """Extract landmarks (same as training)"""
        landmarks = []
        
        # Pose landmarks - upper body only
        pose_indices = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
        if results.pose_landmarks:
            for i in pose_indices:
                if i < len(results.pose_landmarks.landmark):
                    lm = results.pose_landmarks.landmark[i]
                    landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        
        # Pad pose to fixed size
        while len(landmarks) < 48:
            landmarks.append(0.0)
        
        # Left hand
        if results.left_hand_landmarks:
            for lm in results.left_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)
        
        # Right hand
        if results.right_hand_landmarks:
            for lm in results.right_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        else:
            landmarks.extend([0.0] * 63)
        
        return np.array(landmarks)
    
    def predict_sign(self):
        """Make prediction from sequence buffer"""
        if len(self.sequence_buffer) < self.sequence_length:
            return None, 0.0
        
        # Convert to model input
        sequence = np.array(list(self.sequence_buffer))
        sequence = sequence.reshape(1, self.sequence_length, -1)
        
        try:
            prediction = self.model.predict(sequence, verbose=0)
            predicted_class_idx = np.argmax(prediction)
            confidence = np.max(prediction)
            predicted_class = self.classes[predicted_class_idx]
            
            return predicted_class, confidence
        except:
            return None, 0.0
    
    def smooth_prediction(self, prediction, confidence):
        """Smooth predictions to reduce noise"""
        if prediction is None or confidence < self.confidence_threshold:
            return self.current_prediction, self.current_confidence
        
        self.prediction_buffer.append((prediction, confidence))
        
        if len(self.prediction_buffer) < 3:
            return self.current_prediction, self.current_confidence
        
        # Get most common prediction
        recent_predictions = [pred for pred, conf in self.prediction_buffer]
        most_common = max(set(recent_predictions), key=recent_predictions.count)
        
        # Count occurrences
        count = recent_predictions.count(most_common)
        if count >= 2:  # At least 2/5 predictions are the same
            # Average confidence for this prediction
            avg_conf = np.mean([conf for pred, conf in self.prediction_buffer if pred == most_common])
            return most_common, avg_conf
        
        return self.current_prediction, self.current_confidence
    
    def draw_landmarks(self, frame, results):
        """Draw landmarks on frame"""
        # Draw pose
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=1),
                self.mp_drawing.DrawingSpec(color=(0,255,0), thickness=2)
            )
        
        # Draw hands
        if results.left_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                frame, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(255,0,0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(0,255,255), thickness=2)
            )
        
        if results.right_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                frame, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(255,0,0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(0,255,255), thickness=2)
            )
    
    def draw_ui(self, frame):
        """Draw user interface"""
        height, width = frame.shape[:2]
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Current prediction
        cv2.putText(frame, f"Sign: {self.current_prediction}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # Confidence
        cv2.putText(frame, f"Confidence: {self.current_confidence:.2f}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Buffer status
        buffer_status = f"Buffer: {len(self.sequence_buffer)}/{self.sequence_length}"
        cv2.putText(frame, buffer_status, 
                   (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Instructions
        cv2.putText(frame, "Press 'q' to quit, 'r' to reset", 
                   (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Confidence bar
        bar_width = int((width - 40) * min(self.current_confidence, 1.0))
        cv2.rectangle(frame, (20, height - 40), (20 + bar_width, height - 25), 
                     (0, 255, 0) if self.current_confidence > self.confidence_threshold else (0, 255, 255), -1)
        cv2.rectangle(frame, (20, height - 40), (width - 20, height - 25), (255, 255, 255), 1)
    
    def run(self):
        """Run the translator"""
        print("\n🎥 Starting camera... (Press 'q' to quit)")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open camera!")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.holistic.process(rgb_frame)
            
            # Extract landmarks and add to buffer
            landmarks = self.extract_landmarks(results)
            self.sequence_buffer.append(landmarks)
            
            # Make prediction
            raw_prediction, raw_confidence = self.predict_sign()
            self.current_prediction, self.current_confidence = self.smooth_prediction(
                raw_prediction, raw_confidence
            )
            
            # Draw everything
            self.draw_landmarks(frame, results)
            self.draw_ui(frame)
            
            # Show frame
            cv2.imshow('ASL Real-Time Translator', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.sequence_buffer.clear()
                self.prediction_buffer.clear()
                self.current_prediction = "Buffer Reset"
                self.current_confidence = 0.0
        
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Translator stopped!")

def main():
    translator = RealTimeASLTranslator()
    translator.run()

if __name__ == "__main__":
    main()