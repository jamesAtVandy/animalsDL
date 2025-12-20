"""
Script to download random dog images for negative examples.
Uses the Dog API to get various dog breed images.
"""
import os
import urllib.request
import json
import time
import ssl

# Disable SSL verification for simplicity
ssl._create_default_https_context = ssl._create_unverified_context

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'other')
NUM_IMAGES = 30  # Number of negative examples to download


def download_dog_images():
    """Download random dog images from the Dog CEO API"""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print(f"Downloading {NUM_IMAGES} dog images to {DATA_DIR}...")
    
    successful = 0
    for i in range(NUM_IMAGES):
        try:
            # Get a random dog image URL
            api_url = "https://dog.ceo/api/breeds/image/random"
            with urllib.request.urlopen(api_url, timeout=10) as response:
                data = json.loads(response.read().decode())
                
            if data['status'] == 'success':
                image_url = data['message']
                
                # Download the image
                ext = image_url.split('.')[-1].split('?')[0]
                if ext not in ['jpg', 'jpeg', 'png']:
                    ext = 'jpg'
                
                filename = f"dog_{i+1:03d}.{ext}"
                filepath = os.path.join(DATA_DIR, filename)
                
                urllib.request.urlretrieve(image_url, filepath)
                successful += 1
                print(f"  Downloaded: {filename}")
                
                # Be nice to the API
                time.sleep(0.3)
                
        except Exception as e:
            print(f"  Error downloading image {i+1}: {e}")
    
    print(f"\nDownloaded {successful}/{NUM_IMAGES} images successfully")
    return successful


if __name__ == "__main__":
    download_dog_images()
