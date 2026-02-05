"""
Classifier Network Module
==========================
This module implements the Classifier network for MNIST digit classification.
The classifier can be trained on real data and optionally augmented with generated data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple


class MNISTClassifier(nn.Module):
    """
    Classifier Network for MNIST digit classification.
    
    This network classifies 28x28 grayscale images into 10 digit classes.
    It can be used as a standalone classifier or as part of the GAN training loop.
    
    Architecture:
        - Input: Image (1, 28, 28)
        - Hidden layers: Convolution -> BatchNorm -> ReLU -> MaxPool -> Dropout
        - Output: 10 classes with softmax
    """
    
    def __init__(
        self,
        image_size: int = 28,
        channels: int = 1,
        num_classes: int = 10,
        hidden_dims: list = None,
        dropout_rate: float = 0.3
    ):
        """
        Initialize the Classifier.
        
        Args:
            image_size: Size of the input image (assumed square)
            channels: Number of input channels (1 for grayscale)
            num_classes: Number of output classes (10 for MNIST)
            hidden_dims: List of hidden layer channels
            dropout_rate: Dropout probability for regularization
        """
        super(MNISTClassifier, self).__init__()
        
        self.image_size = image_size
        self.channels = channels
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Default hidden dimensions if not provided
        if hidden_dims is None:
            hidden_dims = [32, 64, 128, 256]
        
        self.hidden_dims = hidden_dims
        
        # Build convolutional layers
        self.conv_layers = nn.ModuleList()
        in_channels = channels
        
        for i, out_channels in enumerate(hidden_dims):
            # Determine padding for same spatial size
            if i == 0:
                # First layer: 28x28 -> 28x28 (with padding)
                self.conv_layers.append(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
                )
            else:
                self.conv_layers.append(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
                )
            
            self.conv_layers.append(nn.BatchNorm2d(out_channels))
            self.conv_layers.append(nn.ReLU(inplace=True))
            self.conv_layers.append(nn.MaxPool2d(2, 2))
            self.conv_layers.append(nn.Dropout2d(dropout_rate))
            
            in_channels = out_channels
        
        # Calculate flattened size after convolutions
        # Image size halves with each MaxPool2d
        final_size = image_size // (2 ** len(hidden_dims))
        flattened_size = hidden_dims[-1] * final_size * final_size
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the classifier.
        
        Args:
            x: Input image tensor of shape (batch_size, channels, image_size, image_size)
            
        Returns:
            Class logits of shape (batch_size, num_classes)
        """
        # Apply convolutional layers
        for layer in self.conv_layers:
            x = layer(x)
        
        # Apply fully connected layers
        x = self.fc_layers(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get predictions from the classifier.
        
        Args:
            x: Input image tensor
            
        Returns:
            Predicted class indices
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions from the classifier.
        
        Args:
            x: Input image tensor
            
        Returns:
            Class probabilities (softmax)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)


class DeepMNISTClassifier(nn.Module):
    """
    Deeper Classifier Network for MNIST with more layers.
    Provides higher capacity for learning complex patterns.
    """
    
    def __init__(
        self,
        image_size: int = 28,
        channels: int = 1,
        num_classes: int = 10,
        dropout_rate: float = 0.4
    ):
        """
        Initialize the Deep Classifier.
        
        Args:
            image_size: Size of the input image
            channels: Number of input channels
            num_classes: Number of output classes
            dropout_rate: Dropout probability
        """
        super(DeepMNISTClassifier, self).__init__()
        
        self.channels = channels
        self.num_classes = num_classes
        
        # Convolutional layers with residual connections
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate / 2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Dropout2d(dropout_rate)
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input image tensor
            
        Returns:
            Class logits
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.fc(x)


class LightweightClassifier(nn.Module):
    """
    Lightweight Classifier for faster training and inference.
    Suitable for resource-constrained environments.
    """
    
    def __init__(
        self,
        image_size: int = 28,
        channels: int = 1,
        num_classes: int = 10
    ):
        """
        Initialize the Lightweight Classifier.
        
        Args:
            image_size: Size of the input image
            channels: Number of input channels
            num_classes: Number of output classes
        """
        super(LightweightClassifier, self).__init__()
        
        # Simple convolutional architecture
        self.features = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input image tensor
            
        Returns:
            Class logits
        """
        x = self.features(x)
        return self.classifier(x)


class FeatureExtractorClassifier(nn.Module):
    """
    Classifier that shares features with the GAN discriminator.
    Useful for semi-supervised learning with GANs.
    """
    
    def __init__(
        self,
        image_size: int = 28,
        channels: int = 1,
        num_classes: int = 10,
        feature_dim: int = 256
    ):
        """
        Initialize the Feature Extractor Classifier.
        
        Args:
            image_size: Size of the input image
            channels: Number of input channels
            num_classes: Number of output classes
            feature_dim: Dimension of shared features
        """
        super(FeatureExtractorClassifier, self).__init__()
        
        # Shared feature extractor (can share weights with discriminator)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Flatten()
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3 * 3, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(feature_dim, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input image tensor
            
        Returns:
            Class logits
        """
        features = self.feature_extractor(x)
        return self.classifier(features)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features without classification.
        
        Args:
            x: Input image tensor
            
        Returns:
            Feature vector
        """
        return self.feature_extractor(x)


if __name__ == "__main__":
    # Test the classifiers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 64
    
    x = torch.randn(batch_size, 1, 28, 28, device=device)
    
    # Test standard classifier
    classifier = MNISTClassifier()
    classifier.to(device)
    out = classifier(x)
    print(f"Standard classifier output shape: {out.shape}")
    
    # Test deep classifier
    deep_classifier = DeepMNISTClassifier()
    deep_classifier.to(device)
    out_deep = deep_classifier(x)
    print(f"Deep classifier output shape: {out_deep.shape}")
    
    # Test lightweight classifier
    light_classifier = LightweightClassifier()
    light_classifier.to(device)
    out_light = light_classifier(x)
    print(f"Lightweight classifier output shape: {out_light.shape}")
    
    # Test feature extractor classifier
    feat_classifier = FeatureExtractorClassifier()
    feat_classifier.to(device)
    out_feat = feat_classifier(x)
    print(f"Feature extractor classifier output shape: {out_feat.shape}")
    
    print("Classifier tests passed!")
