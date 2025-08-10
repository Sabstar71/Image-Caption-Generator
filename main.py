import os
from flask import Flask, render_template, request
import torch
from torchvision import transforms
from PIL import Image
from utils import EncoderCNN, DecoderRNN, Vocabulary
import logging

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model
encoder = None
decoder = None
vocab = None
transform = None

def load_model():
    """Load the trained model and vocabulary"""
    global encoder, decoder, vocab, transform
    
    try:
        # Check if model file exists
        if not os.path.exists('best_model.pth'):
            logger.error("Model file 'best_model.pth' not found. Please train the model first.")
            return False
            
        # Load checkpoint
        checkpoint = torch.load('best_model.pth', map_location='cpu')
        vocab = Vocabulary()
        vocab.word2idx = checkpoint['vocab']
        vocab.idx2word = {idx: word for word, idx in vocab.word2idx.items()}

        # Initialize models
        encoder = EncoderCNN(embed_size=256)
        decoder = DecoderRNN(embed_size=256, hidden_size=512, vocab_size=len(vocab))

        # Load state dicts
        encoder.load_state_dict(checkpoint['encoder'])
        decoder.load_state_dict(checkpoint['decoder'])

        # Set to evaluation mode
        encoder.eval()
        decoder.eval()

        # Define transform
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                               [0.229, 0.224, 0.225])
        ])
        
        logger.info("Model loaded successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

def generate_caption(image_path):
    """Generate caption for the given image"""
    try:
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            # Extract features
            features = encoder(image_tensor)
            
            # Generate caption
            sampled_ids = decoder.sample(features)
            
            # Convert to words
            caption_words = []
            for word_id in sampled_ids:
                if word_id in vocab.idx2word:
                    word = vocab.idx2word[word_id]
                    if word not in ['<start>', '<end>', '<pad>', '<SOS>', '<EOS>', '<PAD>']:
                        caption_words.append(word)
            
            caption = ' '.join(caption_words)
            
            # Clean up caption
            caption = caption.strip()
            if not caption:
                caption = "A beautiful image"
                
            return caption
            
    except Exception as e:
        logger.error(f"Error generating caption: {str(e)}")
        return "Unable to generate caption for this image."

@app.route('/', methods=['GET', 'POST'])
def index():
    error = None
    caption = None
    image_path = None
    
    if request.method == 'POST':
        try:
            # Check if file was uploaded
            if 'image' not in request.files:
                error = "No image file selected"
                return render_template('index.html', error=error)
            
            file = request.files['image']
            if file.filename == '':
                error = "No image file selected"
                return render_template('index.html', error=error)
            
            # Check file extension
            allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
            if not file.filename.lower().rsplit('.', 1)[1] in allowed_extensions:
                error = "Invalid file type. Please upload an image file (PNG, JPG, JPEG, GIF, BMP)"
                return render_template('index.html', error=error)
            
            # Save file
            filename = file.filename
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            
            # Generate caption
            if encoder is not None and decoder is not None:
                caption = generate_caption(filepath)
                image_path = filepath
            else:
                error = "Model not loaded. Please ensure the model file exists and try again."
                
        except Exception as e:
            error = f"An error occurred: {str(e)}"
            logger.error(f"Error processing upload: {str(e)}")
    
    return render_template('index.html', image_path=image_path, caption=caption, error=error)

@app.route('/health')
def health():
    """Health check endpoint"""
    model_loaded = encoder is not None and decoder is not None
    return {
        'status': 'healthy',
        'model_loaded': model_loaded,
        'upload_folder_exists': os.path.exists(UPLOAD_FOLDER)
    }

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        print("✅ Model loaded successfully!")
        print("🚀 Starting Flask application...")
        print("📱 Open your browser and go to: http://localhost:5000")
    else:
        print("❌ Failed to load model. Please ensure 'best_model.pth' exists.")
        print("💡 Run 'python model.py' to train the model first.")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
