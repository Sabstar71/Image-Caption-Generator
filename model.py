import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from utils import Vocabulary, ConceptualDataset, collate_fn, EncoderCNN, DecoderRNN
import os
import pandas as pd

# Paths
CAPTION_FILE = "captions.txt"
IMAGE_DIR = "train_images"
MODEL_PATH = "best_model.pth"

# Hyperparameters - Optimized for large dataset
embed_size = 256
hidden_size = 512
num_epochs = 30  # Reduced for large dataset
batch_size = 64  # Increased for efficiency
learning_rate = 1e-3

def train_model():
    """Train the image captioning model"""
    print("🚀 Starting model training...")
    
    # Check if dataset exists
    if not os.path.exists(CAPTION_FILE):
        print("❌ captions.txt not found!")
        print("💡 Please create a captions.txt file with format:")
        print("   image,caption")
        print("   image1.jpg,a beautiful sunset over the mountains")
        print("   image2.jpg,a cute cat playing with a ball")
        return False
    
    if not os.path.exists(IMAGE_DIR):
        print("❌ train_images directory not found!")
        print("💡 Please create a train_images directory with your training images")
        return False
    
    # Load captions
    try:
        captions_df = pd.read_csv(CAPTION_FILE)
        print(f"📊 Loaded {len(captions_df)} captions")
    except Exception as e:
        print(f"❌ Error loading captions: {e}")
        return False
    
    # Check if images exist
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif'))]
    print(f"📁 Found {len(image_files)} images in train_images directory")
    
    if len(image_files) == 0:
        print("❌ No images found in train_images directory!")
        print("💡 Please add your training images to the train_images folder")
        return False
    
    # Build vocabulary
    print("📚 Building vocabulary...")
    vocab = Vocabulary(threshold=1)
    vocab.build_vocab(captions_df['caption'].tolist())
    print(f"📖 Vocabulary size: {len(vocab)}")
    
    # Define transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                           [0.229, 0.224, 0.225])
    ])
    
    # Create dataset and dataloader
    try:
        dataset = ConceptualDataset(IMAGE_DIR, CAPTION_FILE, vocab, transform)
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        print(f"📦 Dataset created with {len(dataset)} samples")
    except Exception as e:
        print(f"❌ Error creating dataset: {e}")
        return False
    
    # Initialize models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")
    
    encoder = EncoderCNN(embed_size).to(device)
    decoder = DecoderRNN(embed_size, hidden_size, len(vocab)).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.word2idx['<PAD>'])
    params = list(decoder.parameters()) + list(encoder.linear.parameters()) + list(encoder.bn.parameters())
    optimizer = torch.optim.Adam(params, lr=learning_rate)
    
    print("🎯 Starting training loop...")
    
    # Training loop
    for epoch in range(num_epochs):
        encoder.train()
        decoder.train()
        total_loss = 0
        num_batches = 0
        
        for i, (images, captions, lengths) in enumerate(data_loader):
            try:
                images, captions = images.to(device), captions.to(device)
                
                # Forward pass
                features = encoder(images)
                outputs = decoder(features, captions)
                
                # Get the actual sequence length for this batch
                max_length = captions.size(1) - 1
                
                # Reshape outputs and targets for loss calculation
                outputs = outputs[:, :max_length, :].contiguous()
                outputs = outputs.view(-1, len(vocab))
                
                # Create targets (shifted by 1) and only use valid positions
                targets = captions[:, 1:max_length+1].contiguous().view(-1)
                
                # Calculate loss
                loss = criterion(outputs, targets)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                if i % 10 == 0:
                    print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i}/{len(data_loader)}], Loss: {loss.item():.4f}")
                    
            except Exception as e:
                print(f"❌ Error in training step: {e}")
                continue
        
        if num_batches > 0:
            avg_loss = total_loss / num_batches
            print(f"📈 Epoch [{epoch+1}/{num_epochs}] completed. Average Loss: {avg_loss:.4f}")
    
    # Save model
    try:
        torch.save({
            'encoder': encoder.state_dict(),
            'decoder': decoder.state_dict(),
            'vocab': vocab.word2idx
        }, MODEL_PATH)
        print(f"✅ Model saved to {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"❌ Error saving model: {e}")
        return False

if __name__ == "__main__":
    print("🎨 Image Caption Generator - Training Script")
    print("=" * 50)
    
    if train_model():
        print("\n🎉 Training completed successfully!")
        print("🚀 You can now run 'python main.py' to start the web application")
    else:
        print("\n❌ Training failed. Please check the error messages above.")
