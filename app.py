"""
Flask Web Application for GAN-based MNIST Classifier
=====================================================
This module provides a web interface and API for:
1. Generating MNIST-like digit images using the GAN
2. Classifying handwritten digit images
"""

import torch
import torch.nn.functional as F
import numpy as np
import base64
import io
import os
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Import project modules
from generator import Generator, ConditionalGenerator
from classifier import MNISTClassifier

# Configuration
app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/generated', exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Global model instances (loaded lazily)
generator = None
classifier = None


def load_models():
    """Load trained models."""
    global generator, classifier
    
    if generator is None:
        print("Loading Generator model...")
        generator = ConditionalGenerator(latent_dim=100, num_classes=10)
        if os.path.exists('checkpoints/best_generator.pth'):
            generator.load_state_dict(torch.load('checkpoints/best_generator.pth', map_location=device)['generator_state_dict'])
        generator.to(device)
        generator.eval()
        print("Generator loaded!")
    
    if classifier is None:
        print("Loading Classifier model...")
        classifier = MNISTClassifier()
        if os.path.exists('checkpoints/best_classifier.pth'):
            classifier.load_state_dict(torch.load('checkpoints/best_classifier.pth', map_location=device)['classifier_state_dict'])
        classifier.to(device)
        classifier.eval()
        print("Classifier loaded!")


def preprocess_image(image):
    """
    Preprocess uploaded image for classification.
    
    Args:
        image: PIL Image
        
    Returns:
        Preprocessed tensor
    """
    # Resize to 28x28
    image = image.resize((28, 28))
    
    # Convert to grayscale
    if image.mode != 'L':
        image = image.convert('L')
    
    # Convert to tensor and normalize
    transform = torch.tensor(np.array(image), dtype=torch.float32)
    transform = (transform / 127.5) - 1  # Normalize to [-1, 1]
    transform = transform.unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
    
    return transform.to(device)


def tensor_to_base64(tensor):
    """
    Convert tensor to base64 encoded image.
    
    Args:
        tensor: Image tensor (C, H, W)
        
    Returns:
        Base64 encoded string
    """
    # Denormalize from [-1, 1] to [0, 255]
    tensor = (tensor + 1) / 2
    tensor = tensor.clamp(0, 1)
    
    # Convert to numpy and then to PIL
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    numpy_img = (tensor.cpu().numpy() * 255).astype(np.uint8)
    
    # Handle different number of channels
    if numpy_img.shape[0] == 1:
        numpy_img = numpy_img[0]
        pil_img = Image.fromarray(numpy_img, mode='L')
    else:
        pil_img = Image.fromarray(numpy_img.transpose(1, 2, 0), mode='RGB')
    
    # Save to buffer
    buffer = io.BytesIO()
    pil_img.save(buffer, format='PNG')
    
    # Encode to base64
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


# =====================
# API Routes
# =====================

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'device': str(device),
        'models_loaded': generator is not None and classifier is not None
    })


@app.route('/api/generate', methods=['POST'])
def generate_digit():
    """
    Generate a MNIST-like digit image.
    
    Request body:
        {
            "digit": int (0-9, optional),
            "num_samples": int (default: 1)
        }
    
    Returns:
        JSON with generated images as base64
    """
    try:
        load_models()
        
        # Parse request
        data = request.get_json() or {}
        digit = data.get('digit', None)
        num_samples = min(data.get('num_samples', 1), 10)
        
        # Generate
        with torch.no_grad():
            z = torch.randn(num_samples, 100, device=device)
            
            if digit is not None:
                labels = torch.full((num_samples,), digit, dtype=torch.long, device=device)
                images = generator(z, labels)
            else:
                images = generator(z)
        
        # Convert to base64
        images_b64 = []
        for i in range(num_samples):
            img_b64 = tensor_to_base64(images[i])
            images_b64.append({
                'id': i,
                'image': f'data:image/png;base64,{img_b64}'
            })
        
        return jsonify({
            'success': True,
            'digit_requested': digit,
            'num_samples': num_samples,
            'images': images_b64
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/classify', methods=['POST'])
def classify_digit():
    """
    Classify a handwritten digit image.
    
    Request: multipart/form-data with 'image' file
    
    Returns:
        JSON with classification results
    """
    try:
        load_models()
        
        # Check if image is provided
        if 'image' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No image provided'
            }), 400
        
        # Load and preprocess image
        file = request.files['image']
        image = Image.open(file)
        
        # Handle RGBA to RGB conversion
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            image = background
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Preprocess
        tensor = preprocess_image(image)
        
        # Classify
        with torch.no_grad():
            logits = classifier(tensor)
            probs = F.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred].item()
        
        # Get top 3 predictions
        top_probs, top_preds = torch.topk(probs[0], 3)
        
        predictions = []
        for i in range(3):
            predictions.append({
                'digit': int(top_preds[i].item()),
                'confidence': float(top_probs[i].item())
            })
        
        return jsonify({
            'success': True,
            'prediction': {
                'digit': pred,
                'confidence': confidence
            },
            'top_predictions': predictions
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/interpolate', methods=['POST'])
def interpolate_digits():
    """
    Interpolate between two digits in latent space.
    
    Request body:
        {
            "digit1": int (0-9),
            "digit2": int (0-9),
            "steps": int (default: 8)
        }
    
    Returns:
        JSON with interpolated images
    """
    try:
        load_models()
        
        data = request.get_json() or {}
        digit1 = data.get('digit1', 0)
        digit2 = data.get('digit2', 1)
        steps = min(max(data.get('steps', 8), 2), 20)
        
        with torch.no_grad():
            # Generate random vectors for each digit
            z1 = torch.randn(1, 100, device=device)
            z2 = torch.randn(1, 100, device=device)
            
            labels1 = torch.full((1,), digit1, dtype=torch.long, device=device)
            labels2 = torch.full((1,), digit2, dtype=torch.long, device=device)
            
            # Interpolate
            images = []
            for i in range(steps):
                alpha = i / (steps - 1)
                z_interp = (1 - alpha) * z1 + alpha * z2
                label = labels1 if alpha < 0.5 else labels2
                
                img = generator(z_interp, label)
                img_b64 = tensor_to_base64(img[0])
                
                images.append({
                    'step': i,
                    'alpha': float(alpha),
                    'image': f'data:image/png;base64,{img_b64}'
                })
        
        return jsonify({
            'success': True,
            'from_digit': digit1,
            'to_digit': digit2,
            'steps': steps,
            'images': images
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# =====================
# Static Routes
# =====================

@app.route('/static/<path:path>')
def serve_static(path):
    """Serve static files."""
    return send_from_directory('static', path)


# =====================
# Main
# =====================

if __name__ == '__main__':
    # Create required directories
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    # Run the app
    print("\n" + "="*60)
    print("MNIST GAN Classifier - Flask App")
    print("="*60)
    print("\nOpen your browser and navigate to:")
    print("  http://localhost:5000")
    print("\nAPI Endpoints:")
    print("  GET  /api/health              - Health check")
    print("  POST /api/generate            - Generate digits")
    print("  POST /api/classify            - Classify uploaded image")
    print("  POST /api/interpolate          - Interpolate between digits")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
