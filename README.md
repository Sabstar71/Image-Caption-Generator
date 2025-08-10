# 🎨 AI Image Caption Generator

A beautiful web application that generates descriptive captions for images using deep learning. Built with Flask, PyTorch, and modern web technologies.

## ✨ Features

- **Beautiful Modern UI**: Responsive design with drag-and-drop file upload
- **Real-time Caption Generation**: Upload images and get instant AI-generated captions
- **Error Handling**: Robust error handling and user feedback
- **Mobile Responsive**: Works perfectly on desktop and mobile devices
- **Sample Dataset**: Includes a sample dataset for immediate testing

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python model.py
```

This will:
- Create a sample dataset (if none exists)
- Train the image captioning model
- Save the trained model as `best_model.pth`

### 3. Run the Application

```bash
python main.py
```

### 4. Open Your Browser

Navigate to `http://localhost:5000` to use the application.

## 📁 Project Structure

```
Image Caption Generator/
├── main.py              # Flask web application
├── model.py             # Model training script
├── utils.py             # Utility functions and model definitions
├── requirements.txt     # Python dependencies
├── captions.txt         # Image captions dataset
├── best_model.pth       # Trained model (created after training)
├── train_images/        # Training images directory
├── static/
│   └── uploads/        # Uploaded images storage
└── templates/
    └── index.html      # Beautiful web interface
```

## 🎯 How It Works

### Architecture
- **Encoder**: ResNet-50 CNN extracts image features
- **Decoder**: LSTM generates captions from features
- **Vocabulary**: Custom vocabulary built from training data

### Training Process
1. **Data Preparation**: Images are resized to 224x224 and normalized
2. **Feature Extraction**: ResNet-50 extracts 2048-dimensional features
3. **Caption Generation**: LSTM generates captions word by word
4. **Loss Calculation**: Cross-entropy loss between predicted and actual words

### Inference Process
1. **Image Upload**: User uploads an image through the web interface
2. **Preprocessing**: Image is resized and normalized
3. **Feature Extraction**: CNN extracts image features
4. **Caption Generation**: LSTM generates caption using greedy search
5. **Display**: Generated caption is displayed with the uploaded image

## 🛠️ Customization

### Adding Your Own Dataset

1. **Prepare Images**: Place your images in the `train_images/` directory
2. **Create Captions File**: Create a `captions.txt` file with format:
   ```
   image,caption
   image1.jpg,a beautiful sunset over the mountains
   image2.jpg,a cute cat playing with a ball
   ```
3. **Retrain Model**: Run `python model.py` to train on your data

### Model Parameters

You can adjust these parameters in `model.py`:

```python
embed_size = 256        # Embedding dimension
hidden_size = 512       # LSTM hidden size
num_epochs = 5          # Training epochs
batch_size = 32         # Batch size
learning_rate = 1e-3    # Learning rate
```

## 🎨 UI Features

- **Drag & Drop**: Upload images by dragging them onto the upload area
- **File Validation**: Supports JPG, PNG, GIF, BMP formats
- **Loading States**: Visual feedback during processing
- **Error Handling**: Clear error messages for various scenarios
- **Responsive Design**: Works on all screen sizes
- **Modern Styling**: Beautiful gradients and animations

## 🔧 Troubleshooting

### Common Issues

1. **Model not found**: Run `python model.py` first to train the model
2. **CUDA out of memory**: Reduce batch_size in model.py
3. **Import errors**: Install all dependencies with `pip install -r requirements.txt`
4. **Port already in use**: Change port in main.py or kill existing process

### Performance Tips

- Use GPU if available (CUDA will be automatically detected)
- Reduce image size for faster processing
- Increase batch_size for faster training (if memory allows)

## 📊 Sample Output

The application generates captions like:
- "a red car in the image"
- "a blue house with white windows"
- "a green tree in a park"
- "a yellow flower blooming in spring"

## 🤝 Contributing

Feel free to contribute by:
- Adding new features
- Improving the UI/UX
- Optimizing the model architecture
- Adding more datasets

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Built with PyTorch and Flask
- Uses ResNet-50 for feature extraction
- Inspired by modern image captioning research
- UI design inspired by modern web applications

---

**Happy Captioning! 🎉** "# Image-Caption-Generator" 
"# Image-Caption-Generator" 
"# Image-Caption-Generator" 
"# Image-Caption-Generator" 
"# Image-Caption-Generator" 
"# Image-Caption-Generator" 
