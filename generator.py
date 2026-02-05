"""
Generator Network Module
========================
This module implements the Generator network for the GAN.
The generator takes random noise vectors and transforms them into MNIST-like images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Generator(nn.Module):
    """
    Generator Network for GAN-based MNIST generation.
    
    This network takes a latent noise vector and generates 28x28 grayscale images.
    It uses transposed convolutions with batch normalization and ReLU activations.
    
    Architecture:
        - Input: Latent vector (z_dim)
        - Hidden layers: Linear -> ReLU -> BatchNorm
        - Output: Transposed convolutions to 28x28 image
    """
    
    def __init__(
        self,
        latent_dim: int = 100,
        image_size: int = 28,
        channels: int = 1,
        hidden_dims: list = None
    ):
        """
        Initialize the Generator.
        
        Args:
            latent_dim: Dimension of the latent noise vector
            image_size: Size of the output image (assumed square)
            channels: Number of output channels (1 for grayscale)
            hidden_dims: List of hidden layer dimensions
        """
        super(Generator, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.channels = channels
        
        # Default hidden dimensions if not provided
        if hidden_dims is None:
            hidden_dims = [256, 512, 1024]
        
        self.hidden_dims = hidden_dims
        
        # Calculate the size for transposed convolutions
        # Starting from 7x7 with 4x upsampling to reach 28x28
        self.base_size = image_size // 4  # 7 for 28x28
        self.base_channels = hidden_dims[-1] // 2 if hidden_dims else 256
        
        # Build the generator model
        # Input fully connected layer
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dims[-1] * self.base_size * self.base_size),
            nn.BatchNorm1d(hidden_dims[-1] * self.base_size * self.base_size),
            nn.ReLU(True)
        )
        
        # Transposed convolution blocks
        self.deconv = nn.Sequential(
            # First transposed convolution: 7x7 -> 14x14
            nn.ConvTranspose2d(
                hidden_dims[-1] if hidden_dims else 256,
                hidden_dims[-2] if len(hidden_dims) > 1 else 128,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(hidden_dims[-2] if len(hidden_dims) > 1 else 128),
            nn.ReLU(True),
            
            # Second transposed convolution: 14x14 -> 28x28
            nn.ConvTranspose2d(
                hidden_dims[-2] if len(hidden_dims) > 1 else 128,
                channels,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.Tanh()  # Output in [-1, 1] range
        )
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the generator.
        
        Args:
            z: Latent noise tensor of shape (batch_size, latent_dim)
            
        Returns:
            Generated image tensor of shape (batch_size, channels, image_size, image_size)
        """
        # Flatten and apply fully connected layer
        out = self.fc(z)
        out = out.view(
            out.size(0),
            -1,
            self.base_size,
            self.base_size
        )
        
        # Apply transposed convolutions
        out = self.deconv(out)
        
        # Ensure output is exactly image_size x image_size
        if out.size(-1) != self.image_size:
            out = F.interpolate(out, size=(self.image_size, self.image_size), mode='bilinear', align_corners=False)
            
        return out
    
    def generate(self, num_samples: int, device: torch.device) -> torch.Tensor:
        """
        Generate random samples from the generator.
        
        Args:
            num_samples: Number of samples to generate
            device: Device to generate on
            
        Returns:
            Generated image tensor
        """
        self.eval()
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim, device=device)
            return self(z)


class ConditionalGenerator(Generator):
    """
    Conditional Generator that also takes class labels as input.
    Useful for generating specific digit classes.
    """
    
    def __init__(
        self,
        latent_dim: int = 100,
        num_classes: int = 10,
        image_size: int = 28,
        channels: int = 1,
        embedding_dim: int = 50,
        hidden_dims: list = None
    ):
        """
        Initialize the Conditional Generator.
        
        Args:
            latent_dim: Dimension of the latent noise vector
            num_classes: Number of digit classes (10 for MNIST)
            image_size: Size of the output image
            channels: Number of output channels
            embedding_dim: Dimension of class embedding
            hidden_dims: List of hidden layer dimensions
        """
        super().__init__(
            latent_dim=latent_dim + embedding_dim,
            image_size=image_size,
            channels=channels,
            hidden_dims=hidden_dims
        )
        
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        
        # Class embedding layer
        self.embedding = nn.Embedding(num_classes, embedding_dim)
        
    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with class labels.
        
        Args:
            z: Latent noise tensor of shape (batch_size, latent_dim)
            labels: Class labels tensor of shape (batch_size,)
            
        Returns:
            Generated image tensor
        """
        # Get class embeddings
        embed = self.embedding(labels)
        
        # Concatenate noise and embeddings
        z = torch.cat([z, embed], dim=1)
        
        return super().forward(z)
    
    def generate(
        self,
        num_samples: int,
        device: torch.device,
        labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Generate samples with optional class control.
        
        Args:
            num_samples: Number of samples to generate
            device: Device to generate on
            labels: Optional specific labels to generate
            
        Returns:
            Generated image tensor
        """
        self.eval()
        with torch.no_grad():
            if labels is None:
                labels = torch.randint(0, self.num_classes, (num_samples,), device=device)
            
            z = torch.randn(num_samples, self.latent_dim, device=device)
            return self(z, labels)


if __name__ == "__main__":
    # Test the generator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Test unconditional generator
    generator = Generator(latent_dim=100, image_size=28)
    generator.to(device)
    
    z = torch.randn(64, 100, device=device)
    fake_images = generator(z)
    print(f"Generator output shape: {fake_images.shape}")
    
    # Test conditional generator
    cond_generator = ConditionalGenerator(latent_dim=100, num_classes=10, image_size=28)
    cond_generator.to(device)
    
    labels = torch.randint(0, 10, (64,), device=device)
    fake_images_cond = cond_generator(z, labels)
    print(f"Conditional generator output shape: {fake_images_cond.shape}")
    
    print("Generator tests passed!")
