#!/usr/bin/env python3
"""
Script to create captions.txt for your real images
"""

import os
import pandas as pd

def create_captions_for_real_images():
    """Create captions.txt for your real images"""
    print("📝 Creating captions for your real images...")
    
    # Get all images in train_images directory
    image_dir = "train_images"
    if not os.path.exists(image_dir):
        print("❌ train_images directory not found!")
        return False
    
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif'))]
    
    if len(image_files) == 0:
        print("❌ No images found in train_images directory!")
        return False
    
    print(f"📁 Found {len(image_files)} real images")
    
    # Create captions for real images
    captions_data = []
    for image_file in image_files:
        # Create a descriptive caption based on the image name
        # You can replace these with actual descriptions later
        caption = f"a photo of {image_file.split('.')[0].replace('_', ' ')}"
        captions_data.append({
            'image': image_file,
            'caption': caption
        })
    
    # Save to CSV
    df = pd.DataFrame(captions_data)
    df.to_csv('captions.txt', index=False)
    
    print(f"✅ Created captions.txt with {len(captions_data)} entries")
    print("\n📋 Next steps:")
    print("1. Open captions.txt in a text editor")
    print("2. Replace the placeholder captions with actual descriptions of your images")
    print("3. Save the file")
    print("4. Run 'python model.py' to train the model")
    
    return True

if __name__ == "__main__":
    print("🎨 Real Image Caption Creator")
    print("=" * 40)
    
    if create_captions_for_real_images():
        print("\n✅ Captions created successfully!")
    else:
        print("\n❌ Failed to create captions.")
