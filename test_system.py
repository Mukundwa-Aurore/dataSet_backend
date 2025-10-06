"""
ASL System Testing and Evaluation
Run this to test your trained model
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import cv2
from pathlib import Path

def load_model_and_info():
    """Load trained model and info"""
    try:
        model = load_model('models/asl_model.h5')
        with open('models/model_info.pkl', 'rb') as f:
            model_info = pickle.load(f)
        
        print(f"✅ Model loaded successfully!")
        print(f"Classes: {model_info['classes']}")
        print(f"Test Accuracy: {model_info.get('test_accuracy', 'N/A')}")
        
        return model, model_info
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

def analyze_video_data():
    """Analyze downloaded video data"""
    videos_path = Path("data/videos")
    
    if not videos_path.exists():
        print("❌ No video data found!")
        return
    
    print("📊 ANALYZING VIDEO DATA...")
    
    video_stats = []
    for word_dir in videos_path.iterdir():
        if word_dir.is_dir():
            word = word_dir.name
            video_files = list(word_dir.glob("*.mp4"))
            
            for video_file in video_files:
                try:
                    cap = cv2.VideoCapture(str(video_file))
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    duration = frame_count / fps if fps > 0 else 0
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap.release()
                    
                    video_stats.append({
                        'word': word,
                        'filename': video_file.name,
                        'frame_count': frame_count,
                        'duration': duration,
                        'resolution': f"{width}x{height}",
                        'file_size_mb': video_file.stat().st_size / (1024*1024)
                    })
                except Exception as e:
                    print(f"Error analyzing {video_file}: {e}")
    
    if video_stats:
        df = pd.DataFrame(video_stats)
        
        print(f"\n📈 VIDEO STATISTICS:")
        print(f"Total videos: {len(df)}")
        print(f"Words: {df['word'].nunique()}")
        print(f"Average duration: {df['duration'].mean():.2f}s")
        print(f"Total size: {df['file_size_mb'].sum():.1f} MB")
        
        # Videos per word
        word_counts = df['word'].value_counts()
        print(f"\n📝 VIDEOS PER WORD:")
        for word, count in word_counts.items():
            print(f"  {word}: {count} videos")
        
        # Create visualization
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.hist(df['duration'], bins=15, alpha=0.7, color='skyblue')
        plt.title('Video Duration Distribution')
        plt.xlabel('Duration (seconds)')
        plt.ylabel('Count')
        
        plt.subplot(2, 2, 2)
        word_counts.plot(kind='bar', color='lightgreen', alpha=0.7)
        plt.title('Videos per Word')
        plt.xlabel('Words')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        
        plt.subplot(2, 2, 3)
        plt.hist(df['file_size_mb'], bins=15, alpha=0.7, color='orange')
        plt.title('File Size Distribution')
        plt.xlabel('File Size (MB)')
        plt.ylabel('Count')
        
        plt.subplot(2, 2, 4)
        plt.hist(df['frame_count'], bins=15, alpha=0.7, color='pink')
        plt.title('Frame Count Distribution')
        plt.xlabel('Frame Count')
        plt.ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('visualizations/video_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("📊 Analysis saved to visualizations/video_analysis.png")
        return df
    
    return None

def test_model_on_single_video(model, model_info, video_path):
    """Test model on a single video"""
    from extract_and_train import ASLProcessor
    
    processor = ASLProcessor()
    landmarks = processor.extract_landmarks(video_path)
    
    if landmarks is None:
        print(f"❌ Could not process video: {video_path}")
        return None
    
    # Prepare sequence (same as training)
    sequence_length = model_info['sequence_length']
    
    if len(landmarks) < sequence_length:
        last_frame = landmarks[-1]
        padding = np.tile(last_frame, (sequence_length - len(landmarks), 1))
        padded_sequence = np.vstack([landmarks, padding])
    else:
        start_idx = (len(landmarks) - sequence_length) // 2
        padded_sequence = landmarks[start_idx:start_idx + sequence_length]
    
    # Predict
    sequence = padded_sequence.reshape(1, sequence_length, -1)
    prediction = model.predict(sequence, verbose=0)
    predicted_class_idx = np.argmax(prediction)
    confidence = np.max(prediction)
    predicted_class = model_info['classes'][predicted_class_idx]
    
    return {
        'predicted_class': predicted_class,
        'confidence': confidence,
        'all_predictions': prediction[0],
        'video_path': video_path
    }

def run_comprehensive_test(model, model_info):
    """Run comprehensive testing on all videos"""
    videos_path = Path("data/videos")
    
    if not videos_path.exists():
        print("❌ No videos to test!")
        return
    
    print("🧪 RUNNING COMPREHENSIVE TEST...")
    
    test_results = []
    
    for word_dir in videos_path.iterdir():
        if word_dir.is_dir():
            true_word = word_dir.name
            video_files = list(word_dir.glob("*.mp4"))
            
            print(f"Testing {true_word}: {len(video_files)} videos")
            
            for video_file in video_files:
                result = test_model_on_single_video(model, model_info, video_file)
                
                if result:
                    test_results.append({
                        'true_word': true_word,
                        'predicted_word': result['predicted_class'],
                        'confidence': result['confidence'],
                        'correct': true_word == result['predicted_class'],
                        'video_file': video_file.name
                    })
    
    if not test_results:
        print("❌ No test results!")
        return
    
    # Analyze results
    df = pd.DataFrame(test_results)
    
    overall_accuracy = df['correct'].mean()
    print(f"\n📊 TEST RESULTS:")
    print(f"Overall Accuracy: {overall_accuracy:.3f}")
    print(f"Total videos tested: {len(df)}")
    print(f"Correct predictions: {df['correct'].sum()}")
    
    # Per-word accuracy
    print(f"\n📝 PER-WORD ACCURACY:")
    for word in df['true_word'].unique():
        word_df = df[df['true_word'] == word]
        word_accuracy = word_df['correct'].mean()
        print(f"  {word}: {word_accuracy:.3f} ({word_df['correct'].sum()}/{len(word_df)})")
    
    # Confusion matrix
    create_confusion_matrix(df, model_info['classes'])
    
    # Save results
    df.to_csv('visualizations/test_results.csv', index=False)
    print("💾 Results saved to visualizations/test_results.csv")
    
    return df

def create_confusion_matrix(df, classes):
    """Create and display confusion matrix"""
    from sklearn.metrics import confusion_matrix
    
    # Get true and predicted labels
    true_labels = df['true_word'].tolist()
    pred_labels = df['predicted_word'].tolist()
    
    # Create confusion matrix
    cm = confusion_matrix(true_labels, pred_labels, labels=classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Test Results')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('visualizations/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("📊 Confusion matrix saved to visualizations/confusion_matrix.png")

def interactive_test():
    """Interactive testing with camera"""
    print("🎥 INTERACTIVE CAMERA TEST")
    print("This will show you what the model sees in real-time")
    print("Press 'q' to quit, 'space' to capture and test a frame")
    
    model, model_info = load_model_and_info()
    if model is None:
        return
    
    from real_time_translator import RealTimeASLTranslator
    
    # Use the translator but in test mode
    translator = RealTimeASLTranslator()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera!")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = translator.holistic.process(rgb_frame)
        landmarks = translator.extract_landmarks(results)
        translator.sequence_buffer.append(landmarks)
        
        # Make prediction
        prediction, confidence = translator.predict_sign()
        
        # Draw landmarks and UI
        translator.draw_landmarks(frame, results)
        
        # Custom UI for testing
        cv2.putText(frame, f"TESTING MODE", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        if prediction:
            cv2.putText(frame, f"Prediction: {prediction}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {confidence:.3f}", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        cv2.putText(frame, "Press SPACE to test frame, Q to quit", 
                   (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Interactive Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):  # Space bar
            if prediction:
                print(f"📸 Frame captured!")
                print(f"   Prediction: {prediction}")
                print(f"   Confidence: {confidence:.3f}")
                
                # Show all class probabilities
                if len(translator.sequence_buffer) >= translator.sequence_length:
                    sequence = np.array(list(translator.sequence_buffer))
                    sequence = sequence.reshape(1, translator.sequence_length, -1)
                    all_probs = model.predict(sequence, verbose=0)[0]
                    
                    print(f"   All probabilities:")
                    for i, (cls, prob) in enumerate(zip(model_info['classes'], all_probs)):
                        print(f"     {cls}: {prob:.3f}")
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    """Main testing function"""
    print("🧪 ASL SYSTEM TESTING")
    print("=" * 50)
    print("Choose test option:")
    print("1. Analyze video data")
    print("2. Load and check model")
    print("3. Run comprehensive test")
    print("4. Interactive camera test")
    print("5. Run all tests")
    
    choice = input("Enter choice (1-5): ").strip()
    
    if choice == "1" or choice == "5":
        analyze_video_data()
    
    if choice == "2" or choice == "5":
        model, model_info = load_model_and_info()
    
    if choice == "3" or choice == "5":
        model, model_info = load_model_and_info()
        if model is not None:
            run_comprehensive_test(model, model_info)
    
    if choice == "4":
        interactive_test()
    
    print("\n✅ Testing complete!")

if __name__ == "__main__":
    main()