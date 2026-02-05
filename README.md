# GAN-based MNIST Classifier

An end-to-end Generative Adversarial Network (GAN) project for MNIST digit classification with web interface and API.

## Overview

This project implements:
- **Conditional GAN** - Generates MNIST digit images
- **Deep Classifier** - Classifies digits with high accuracy
- **Web Interface** - Flask-based UI for generation and classification
- **REST API** - Programmatic access to all features

## Features

- Multiple GAN variants (Vanilla, LSGAN, WGAN-GP)
- Conditional generation (generate specific digits)
- Classifier with optional GAN augmentation
- Real-time web interface
- RESTful API endpoints
- Latent space interpolation visualization

## Installation

```bash
# Clone the repository
cd GAN

# Install dependencies
pip install -r requirements.txt
```

## Training

Train the GAN and classifier:

```bash
# Full training (100 GAN epochs + 30 classifier epochs)
python main.py

# Quick test
python main.py --num-epochs-gan 5 --num-epochs-cls 5 --train-fraction 0.02

# With GPU
python main.py --device cuda
```

Checkpoints are saved in `checkpoints/` directory.

## Web Application

Start the Flask web interface:

```bash
# Install Flask dependencies
pip install flask flask-cors

# Start the server
python app.py
```

Open your browser at `http://localhost:5000`

## API Endpoints

### Health Check
```bash
GET /api/health
```

### Generate Digits
```bash
POST /api/generate
Content-Type: application/json

{
    "digit": 5,        // Optional: specific digit (0-9)
    "num_samples": 4   // Optional: number of samples (1-10)
}
```

### Classify Digit
```bash
POST /api/classify
Content-Type: multipart/form-data

{
    "image": <image file>
}
```

### Latent Interpolation
```bash
POST /api/interpolate
Content-Type: application/json

{
    "digit1": 0,      // Start digit (0-9)
    "digit2": 1,      // End digit (0-9)
    "steps": 8         // Number of steps (2-20)
}
```

## Project Structure

```
GAN/
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── main.py               # Training script
├── app.py                # Flask web application
├── data_loader.py        # Data loading utilities
├── generator.py          # Generator network
├── discriminator.py      # Discriminator network
├── classifier.py         # Classifier network
├── gan_trainer.py       # GAN training
├── classifier_trainer.py # Classifier training
├── metrics.py           # Evaluation metrics
├── visualization.py     # Visualization utilities
├── templates/
│   └── index.html       # Web interface
└── static/              # Static files
```

## Architecture

### Generator
- Input: 100-dim latent vector + class label
- Architecture: FC → 3 transposed conv layers
- Output: 28×28 grayscale images [-1, 1]

### Discriminator
- Input: 28×28 grayscale image + class label
- Architecture: 3 conv layers → FC
- Output: Real/fake probability

### Classifier
- Input: 28×28 grayscale image
- Architecture: 4 conv blocks → FC layers
- Output: 10 class logits

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+
- Flask 2.3+
- flask-cors 4.0+
- matplotlib 3.7+
- numpy 1.24+
- scikit-learn 1.0+

## License

MIT License

## References

1. Goodfellow et al. (2014). Generative Adversarial Networks
2. Mirza & Osindero (2014). Conditional Generative Adversarial Nets
3. Salimans et al. (2016). Improved Techniques for Training GANs
4. Arjovsky et al. (2017). Wasserstein GAN
