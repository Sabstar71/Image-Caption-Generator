import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
import os
import nltk
from nltk.tokenize import word_tokenize
import string

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Vocabulary class
class Vocabulary:
    def __init__(self, threshold=5):
        self.word2idx = {}
        self.idx2word = {}
        self.word_freq = {}
        self.idx = 0
        self.threshold = threshold
        self.add_word("<PAD>")
        self.add_word("<SOS>")
        self.add_word("<EOS>")
        self.add_word("<UNK>")

    def __len__(self):
        return len(self.word2idx)

    def add_word(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = self.idx
            self.idx2word[self.idx] = word
            self.idx += 1

    def tokenizer(self, text):
        return word_tokenize(text.lower().translate(str.maketrans('', '', string.punctuation)))

    def build_vocab(self, captions):
        for caption in captions:
            tokens = self.tokenizer(caption)
            for word in tokens:
                self.word_freq[word] = self.word_freq.get(word, 0) + 1

        for word, freq in self.word_freq.items():
            if freq >= self.threshold:
                self.add_word(word)

    def numericalize(self, text):
        tokenized_text = self.tokenizer(text)
        return [
            self.word2idx.get(token, self.word2idx["<UNK>"])
            for token in tokenized_text
        ]

# Custom Dataset
class ConceptualDataset(Dataset):
    def __init__(self, image_folder, caption_file, vocab, transform=None):
        self.df = pd.read_csv(caption_file)
        self.image_folder = image_folder
        self.vocab = vocab
        self.transform = transform
        self.captions = self.df['caption']
        self.images = self.df['image']

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        caption = self.captions[index]
        img_id = self.images[index]
        img_path = os.path.join(self.image_folder, img_id)
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        numericalized_caption = [self.vocab.word2idx["<SOS>"]]
        numericalized_caption += self.vocab.numericalize(caption)
        numericalized_caption.append(self.vocab.word2idx["<EOS>"])

        return image, torch.tensor(numericalized_caption)

# Collate function for DataLoader
def collate_fn(batch):
    # Sort batch by caption length (descending)
    batch.sort(key=lambda x: len(x[1]), reverse=True)
    images, captions = zip(*batch)
    
    # Stack images
    images = torch.stack(images, 0)
    
    # Pad captions to the same length
    max_length = max(len(cap) for cap in captions)
    padded_captions = torch.zeros(len(captions), max_length).long()
    
    for i, cap in enumerate(captions):
        padded_captions[i, :len(cap)] = cap
    
    return images, padded_captions, [len(cap) for cap in captions]

# Encoder CNN - Fixed architecture
class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet50(pretrained=True)
        for param in resnet.parameters():
            param.requires_grad = False
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.linear = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)

    def forward(self, images):
        features = self.resnet(images)
        features = features.view(features.size(0), -1)
        features = self.linear(features)
        features = self.bn(features)
        return features

# Decoder RNN - Fixed architecture
class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(0.5)
        self.vocab_size = vocab_size

    def forward(self, features, captions):
        embeddings = self.dropout(self.embed(captions[:, :-1]))
        inputs = torch.cat((features.unsqueeze(1), embeddings), 1)
        hiddens, _ = self.lstm(inputs)
        outputs = self.linear(hiddens)
        return outputs

    def sample(self, features, states=None, max_length=20):
        """Generate a caption for given image features"""
        sampled_ids = []
        inputs = features.unsqueeze(1)
        
        for i in range(max_length):
            hiddens, states = self.lstm(inputs, states)
            outputs = self.linear(hiddens.squeeze(1))
            predicted = outputs.argmax(1)
            sampled_ids.append(predicted.item())
            
            inputs = self.embed(predicted).unsqueeze(1)
            
            # Stop if we predict the end token
            if predicted.item() == self.vocab_size - 1:
                break
                
        return sampled_ids
