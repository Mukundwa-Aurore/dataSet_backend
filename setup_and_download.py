"""
ASL Translation System - Setup and Data Download
Run this first to set up everything and download sample data
"""

import subprocess
import sys
import os
import json
import requests
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import time

def install_requirements():
    """Install all required packages"""
    requirements = [
        "tensorflow==2.13.0",
        "mediapipe==0.10.7", 
        "opencv-python==4.8.1.78",
        "numpy",
        "pandas",
        "matplotlib",
        "scikit-learn",
        "requests",
        "tqdm",
        "seaborn",
        "yt-dlp"
    ]
    
    print("📦 Installing required packages...")
    for package in requirements:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    print("✅ All packages installed!")

def create_directories():
    """Create necessary directories"""
    directories = [
        "data", "data/videos", "data/processed", 
        "models", "visualizations"
    ]
    
    for dir_name in directories:
        os.makedirs(dir_name, exist_ok=True)
        print(f"Created: {dir_name}")

def download_wlasl_metadata():
    """Download WLASL dataset metadata"""
    url = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
    
    print("⬇️ Downloading WLASL metadata...")
    response = requests.get(url)
    
    if response.status_code == 200:
        with open("data/WLASL_v0.3.json", "w") as f:
            json.dump(response.json(), f)
        print("✅ WLASL metadata downloaded!")
        return response.json()
    else:
        print("❌ Failed to download WLASL metadata")
        return None

def analyze_dataset_and_get_top_words(wlasl_data, top_n=20, min_videos_per_word=3):
    """Analyze dataset and select top N frequent words with enough instances"""
    word_counts = Counter()
    
    for entry in wlasl_data:
        gloss = entry['gloss']
        num_instances = len(entry['instances'])
        word_counts[gloss] += num_instances
    
    print(f"\n📊 DATASET ANALYSIS:")
    print(f"Total unique words: {len(word_counts)}")
    # Choose top-N most frequent words with at least min_videos_per_word instances
    selected_words = []
    for word, count in word_counts.most_common(200):
        if count >= min_videos_per_word:
            selected_words.append((word, count))
            if len(selected_words) >= top_n:
                break
    
    print(f"🎯 SELECTED {len(selected_words)} WORDS FOR TRAINING:")
    for i, (word, count) in enumerate(selected_words, 1):
        print(f"{i:2d}. {word:<15} ({count:3d} videos)")
    
    return selected_words
def download_sample_videos(wlasl_data, selected_words, max_per_word=10):
    """Download sample videos for selected words"""
    print(f"\n⬇️ DOWNLOADING VIDEOS...")
    
    video_info = []
    error_logs = []
    
    for word, _ in selected_words:
        word_videos = 0
        for entry in wlasl_data:
            if entry['gloss'] == word:
                for instance in entry['instances']:
                    if word_videos >= max_per_word:
                        break
                    
                    # Prefer actual URL from metadata (YouTube links only)
                    video_id = instance.get('video_id')
                    video_url = instance.get('url') or instance.get('video_url') or instance.get('raw_url')
                    if not isinstance(video_url, str) or not video_url.startswith('http'):
                        # Skip non-URL or non-YouTube sources (e.g., ASLLVD local IDs)
                        print(f"⚠️ Skipping non-URL source for {word} - {video_id}")
                        continue
                    if ('youtube.com' not in video_url) and ('youtu.be' not in video_url):
                        print(f"⚠️ Skipping non-YouTube source for {word} - {video_id}")
                        error_logs.append({'word': word, 'video_id': video_id, 'url': video_url, 'error': 'non_youtube_source'})
                        continue
                    
                    # Create word directory
                    word_dir = f"data/videos/{word}"
                    os.makedirs(word_dir, exist_ok=True)
                    
                    output_path = f"{word_dir}/{video_id}.mp4"
                    
                    # Download with yt-dlp
                    try:
                        # Use Python module to avoid PATH issues on Windows
                        # Choose mp4 at <=480p when possible, merge output as mp4
                        import yt_dlp
                        ydl_opts = {
                            'format': 'bestvideo[ext=mp4][height<=480]+bestaudio[ext=m4a]/mp4[height<=480]/mp4/best',
                            'merge_output_format': 'mp4',
                            'outtmpl': output_path,
                            'noplaylist': True,
                            'quiet': True,
                            'no_warnings': True,
                        }

                        success = False
                        last_error = None
                        for _ in range(2):  # retry up to 2 times
                            try:
                                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                                    ydl.download([video_url])
                                if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                                    success = True
                                    break
                            except Exception as inner_e:
                                last_error = str(inner_e)
                                time.sleep(1)

                        if success:
                            print(f"✅ {word}: {video_id}")
                            video_info.append({
                                'word': word,
                                'video_id': video_id,
                                'file_path': output_path,
                                'source_url': video_url
                            })
                            word_videos += 1
                        else:
                            print(f"❌ Failed: {word} - {video_id}")
                            error_logs.append({
                                'word': word,
                                'video_id': video_id,
                                'url': video_url,
                                'error': last_error or 'unknown'
                            })
                        
                    except Exception as e:
                        print(f"❌ Error downloading {video_id}: {e}")
                        error_logs.append({'word': word, 'video_id': video_id, 'url': video_url, 'error': str(e)})
                    
                    time.sleep(1)  # Be respectful to servers
    
    # Save video info
    df = pd.DataFrame(video_info)
    df.to_csv('data/downloaded_videos.csv', index=False)
    # Save error logs if any
    if error_logs:
        try:
            pd.DataFrame(error_logs).to_csv('data/download_errors.csv', index=False)
        except Exception:
            pass
    
    print(f"\n✅ Downloaded {len(video_info)} videos")
    skipped = len(error_logs)
    if skipped:
        print(f"⚠️ Skipped/failed: {skipped} (see data/download_errors.csv)")
    return video_info

def main():
    """Main setup function"""
    print("🚀 ASL TRANSLATION SYSTEM SETUP")
    print("=" * 50)
    
    # Step 1: Install requirements
    install_requirements()
    
    # Step 2: Create directories
    create_directories()
    
    # Step 3: Download WLASL metadata
    wlasl_data = download_wlasl_metadata()
    if not wlasl_data:
        return
    
    # Step 4: Analyze and select words
    selected_words = analyze_dataset_and_get_top_words(wlasl_data, top_n=20)
    
    # Step 5: Download videos
    video_info = download_sample_videos(wlasl_data, selected_words)
    
    print("\n🎉 SETUP COMPLETE!")
    print("📁 Check these files:")
    print("  - data/WLASL_v0.3.json")
    print("  - data/downloaded_videos.csv")
    print(f"  - data/videos/ ({len(video_info)} videos)")
    print("\n➡️ Next step: Run extract_and_train.py")

if __name__ == "__main__":
    main()