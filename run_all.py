"""
ASL Complete System Runner
Run this to execute the entire pipeline automatically
"""

import subprocess
import sys
import os
import time

def run_script(script_name, description):
    """Run a Python script"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    
    try:
        start_time = time.time()
        result = subprocess.run([sys.executable, script_name], check=True)
        end_time = time.time()
        
        print(f"✅ {description} completed in {end_time - start_time:.1f}s")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {script_name}: {e}")
        return False
    except FileNotFoundError:
        print(f"❌ Script {script_name} not found!")
        return False
    except KeyboardInterrupt:
        print(f"\n⏹️ Interrupted by user")
        return False

def check_files():
    """Check if all required files exist"""
    required_files = [
        'setup_and_download.py',
        'extract_and_train.py', 
        'real_time_translator.py',
        'test_system.py'
    ]
    
    missing = [f for f in required_files if not os.path.exists(f)]
    
    if missing:
        print("❌ Missing files:")
        for f in missing:
            print(f"  - {f}")
        return False
    
    return True

def main():
    """Run complete ASL system setup"""
    print("🚀 ASL REAL-TIME TRANSLATION - COMPLETE SYSTEM")
    print("=" * 60)
    print("This will:")
    print("1. Setup environment and download data (~15-30 min)")
    print("2. Extract features and train model (~30-60 min)")
    print("3. Launch real-time translator")
    print("=" * 60)
    
    # Check files
    if not check_files():
        print("Please create all required Python files first!")
        return
    
    proceed = input("Do you want to proceed? (y/n): ").strip().lower()
    if proceed != 'y':
        print("Cancelled.")
        return
    
    total_start = time.time()
    
    # Step 1: Setup and download
    print(f"\n🏁 Starting complete ASL setup...")
    if not run_script('setup_and_download.py', 'Setup and Download Data'):
        print("❌ Failed at setup step!")
        return
    
    # Check if we have videos
    if not os.path.exists('data/videos') or len(os.listdir('data/videos')) == 0:
        print("❌ No videos downloaded! Check your internet connection.")
        return
    
    # Step 2: Extract and train
    if not run_script('extract_and_train.py', 'Extract Features and Train Model'):
        print("❌ Failed at training step!")
        return
    
    # Check if model was created
    if not os.path.exists('models/asl_model.h5'):
        print("❌ Model not created!")
        return
    
    total_time = time.time() - total_start
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    
    print(f"\n🎉 SETUP COMPLETE!")
    print(f"⏱️ Total time: {hours}h {minutes}m")
    print(f"📁 Created files:")
    print(f"  - models/asl_model.h5 (trained model)")
    print(f"  - models/model_info.pkl (model information)")
    print(f"  - data/ (videos and processed data)")
    print(f"  - visualizations/ (charts and plots)")
    
    # Option to run translator
    run_translator = input("\nStart real-time translator now? (y/n): ").strip().lower()
    if run_translator == 'y':
        print(f"\n🎥 Launching real-time translator...")
        run_script('real_time_translator.py', 'Real-Time ASL Translator')
    else:
        print(f"\n💡 To run later:")
        print(f"python real_time_translator.py  # Real-time translator")
        print(f"python test_system.py          # Test and evaluate")
    
    print(f"\n✨ Your ASL Real-Time Translation System is ready!")

def quick_test():
    """Quick test of the system"""
    print("🧪 QUICK SYSTEM TEST")
    print("=" * 30)
    
    # Check if model exists
    if os.path.exists('models/asl_model.h5'):
        print("✅ Model found")
        
        # Try to load it
        try:
            from tensorflow.keras.models import load_model
            model = load_model('models/asl_model.h5')
            print("✅ Model loads successfully")
            
            # Check model info
            if os.path.exists('models/model_info.pkl'):
                import pickle
                with open('models/model_info.pkl', 'rb') as f:
                    info = pickle.load(f)
                print(f"✅ Model classes: {info['classes']}")
                print(f"✅ Test accuracy: {info.get('test_accuracy', 'N/A')}")
            else:
                print("⚠️ Model info missing")
                
        except Exception as e:
            print(f"❌ Model load error: {e}")
    else:
        print("❌ No trained model found")
        print("Run the complete setup first!")
        return
    
    # Check data
    if os.path.exists('data/videos'):
        video_count = sum(len(os.listdir(os.path.join('data/videos', d))) 
                         for d in os.listdir('data/videos') 
                         if os.path.isdir(os.path.join('data/videos', d)))
        print(f"✅ Found {video_count} training videos")
    else:
        print("❌ No video data found")
    
    print(f"\n🎯 System Status: {'Ready!' if os.path.exists('models/asl_model.h5') else 'Not Ready'}")

if __name__ == "__main__":
    print("Choose option:")
    print("1. Run complete setup")
    print("2. Quick system test")
    print("3. Just run translator (if already set up)")
    
    choice = input("Enter choice (1-3): ").strip()
    
    if choice == "1":
        main()
    elif choice == "2":
        quick_test()
    elif choice == "3":
        if os.path.exists('models/asl_model.h5'):
            run_script('real_time_translator.py', 'Real-Time ASL Translator')
        else:
            print("❌ No model found! Run complete setup first.")
    else:
        print("Invalid choice!")