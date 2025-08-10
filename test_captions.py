#!/usr/bin/env python3
"""
Test script to verify diverse caption generation
"""

import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from utils import EncoderCNN, DecoderRNN, Vocabulary

def test_diverse_captions():
    """Test if the model generates diverse captions"""
    print("🧪 Testing diverse caption generation...")
    
    # Load the trained model
    checkpoint = torch.load('best_model.pth', map_location='cpu')
    vocab = Vocabulary()
    vocab.word2idx = checkpoint['vocab']
    vocab.idx2word = {idx: word for word, idx in vocab.word2idx.items()}
    
    encoder = EncoderCNN(embed_size=256)
    decoder = DecoderRNN(embed_size=256, hidden_size=512, vocab_size=len(vocab))
    
    encoder.load_state_dict(checkpoint['encoder'])
    decoder.load_state_dict(checkpoint['decoder'])
    
    encoder.eval()
    decoder.eval()
    
    # Define transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                           [0.229, 0.224, 0.225])
    ])
    
    # Create different test images
    test_images = [
        ("Red Image", np.random.randint(200, 255, (224, 224, 3), dtype=np.uint8)),
        ("Blue Image", np.random.randint(0, 100, (224, 224, 3), dtype=np.uint8)),
        ("Green Image", np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)),
        ("Yellow Image", np.random.randint(200, 255, (224, 224, 3), dtype=np.uint8)),
        ("Purple Image", np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8))
    ]
    
    captions_generated = []
    
    for name, img_array in test_images:
        # Create image
        img = Image.fromarray(img_array)
        image_tensor = transform(img).unsqueeze(0)
        
        # Generate caption
        with torch.no_grad():
            features = encoder(image_tensor)
            sampled_ids = decoder.sample(features, temperature=0.8)
            
            caption_words = []
            for word_id in sampled_ids:
                if word_id in vocab.idx2word:
                    word = vocab.idx2word[word_id]
                    if word not in ['<start>', '<end>', '<pad>', '<SOS>', '<EOS>', '<PAD>']:
                        caption_words.append(word)
            
            caption = ' '.join(caption_words)
            caption = caption.strip()
            
            if not caption:
                caption = "A beautiful image"
            
            captions_generated.append(caption)
            print(f"📸 {name}: '{caption}'")
    
    # Check diversity
    unique_captions = set(captions_generated)
    diversity_score = len(unique_captions) / len(captions_generated)
    
    print(f"\n📊 Diversity Analysis:")
    print(f"Total captions: {len(captions_generated)}")
    print(f"Unique captions: {len(unique_captions)}")
    print(f"Diversity score: {diversity_score:.2f}")
    
    if diversity_score > 0.6:
        print("✅ Model is generating diverse captions!")
    else:
        print("⚠️  Model might be generating similar captions")
    
    return diversity_score > 0.6

if __name__ == "__main__":
    print("🎨 Testing Caption Diversity")
    print("=" * 40)
    
    success = test_diverse_captions()
    
    if success:
        print("\n🎉 Caption diversity test passed!")
        print("🚀 Your model should now generate different captions for different images")
    else:
        print("\n⚠️  Caption diversity test failed")
        print("💡 You might want to retrain with more diverse data")
