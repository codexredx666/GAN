"""
Discriminator Network Module
============================
This module implements the Discriminator network for the GAN.
The discriminator distinguishes between real and generated images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Discriminator(nn.Module):
    """
    Discriminator Network for GAN-based MNIST classification.
    
    This network classifies images as real or fake.
    It uses strided convolutions with LeakyReLU activations.
    
    Architecture:
        - Input: Image (channels, image_size, image_size)
        - Hidden layers: Convolution -> LeakyReLU -> Dropout
        - Output: Single value (real/fake probability)
    """
    
    def __init__(
        self,
        image_size: int = 28,
        channels: int = 1,
        hidden_dims: list = None,
        use_sigmoid: bool = True
    ):
        """
        Initialize the Discriminator.
        
        Args:
            image_size: Size of the input image (assumed square)
            channels: Number of input channels (1 for grayscale)
            hidden_dims: List of hidden layer channels
            use_sigmoid: Whether to apply sigmoid to output (for vanilla GAN)
        """
        super(Discriminator, self).__init__()
        
        self.image_size = image_size
        self.channels = channels
        self.use_sigmoid = use_sigmoid
        
        # Default hidden dimensions if not provided
        if hidden_dims is None:
            hidden_dims = [64, 128, 256]
        
        self.hidden_dims = hidden_dims
        
        # Build the discriminator model
        self.conv = nn.Sequential(
            # First convolution: 28x28 -> 14x14
            nn.Conv2d(channels, hidden_dims[0], kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            
            # Second convolution: 14x14 -> 7x7
            nn.Conv2d(hidden_dims[0], hidden_dims[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dims[1]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            
            # Third convolution: 7x7 -> 4x4
            nn.Conv2d(hidden_dims[1], hidden_dims[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dims[2]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
        )
        
        # Output layer
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dims[-1] * 3 * 3, 1),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the discriminator.
        
        Args:
            x: Input image tensor of shape (batch_size, channels, image_size, image_size)
            
        Returns:
            Discriminator output tensor of shape (batch_size, 1)
        """
        # Apply convolution layers
        conv_out = self.conv(x)
        
        # Apply fully connected layer
        out = self.fc(conv_out)
        
        # Apply sigmoid if using vanilla GAN
        if self.use_sigmoid:
            out = torch.sigmoid(out)
            
        return out
    
    def discriminate(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get raw logits without sigmoid for WGAN or other variants.
        
        Args:
            x: Input image tensor
            
        Returns:
            Raw logits without sigmoid
        """
        conv_out = self.conv(x)
        return self.fc(conv_out)


class ConditionalDiscriminator(nn.Module):
    """
    Conditional Discriminator that also takes class labels as input.
    Useful for conditional GAN training.
    """
    
    def __init__(
        self,
        image_size: int = 28,
        channels: int = 1,
        num_classes: int = 10,
        embedding_dim: int = 50,
        hidden_dims: list = None,
        use_sigmoid: bool = True
    ):
        """
        Initialize the Conditional Discriminator.
        
        Args:
            image_size: Size of the input image
            channels: Number of input channels
            num_classes: Number of digit classes
            embedding_dim: Dimension of class embedding
            hidden_dims: List of hidden layer channels
            use_sigmoid: Whether to apply sigmoid to output
        """
        super(ConditionalDiscriminator, self).__init__()
        
        self.image_size = image_size
        self.channels = channels
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.use_sigmoid = use_sigmoid
        
        # Default hidden dimensions if not provided
        if hidden_dims is None:
            hidden_dims = [64, 128, 256]
        
        self.hidden_dims = hidden_dims
        
        # Class embedding layer
        self.embedding = nn.Embedding(num_classes, embedding_dim)
        
        # Build the discriminator model
        self.conv = nn.Sequential(
            # First convolution: 28x28 -> 14x14
            nn.Conv2d(channels, hidden_dims[0], kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            
            # Second convolution: 14x14 -> 7x7
            nn.Conv2d(hidden_dims[0], hidden_dims[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dims[1]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            
            # Third convolution: 7x7 -> 3x3
            nn.Conv2d(hidden_dims[1], hidden_dims[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dims[2]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
        )
        
        # Output layer with conditional input
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dims[-1] * 3 * 3 + embedding_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )
        
    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with class labels.
        
        Args:
            x: Input image tensor
            labels: Class labels tensor
            
        Returns:
            Discriminator output
        """
        # Get class embeddings
        embed = self.embedding(labels)
        
        # Apply convolution layers
        conv_out = self.conv(x)
        
        # Concatenate conv features with embedding
        x = torch.cat([conv_out.view(conv_out.size(0), -1), embed], dim=1)
        
        # Apply fully connected layers
        out = self.fc(x)
        
        # Apply sigmoid if using vanilla GAN
        if self.use_sigmoid:
            out = torch.sigmoid(out)
            
        return out
    
    def discriminate(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Get raw logits with class conditioning.
        
        Args:
            x: Input image tensor
            labels: Class labels tensor
            
        Returns:
            Raw logits
        """
        embed = self.embedding(labels)
        conv_out = self.conv(x)
        x = torch.cat([conv_out.view(conv_out.size(0), -1), embed], dim=1)
        return self.fc(x)
        embed = self.embedding(labels)
        embed = embed.view(embed.size(0), 1, self.image_size, self.image_size)
        x = torch.cat([x, embed], dim=1)
        
        conv_out = self.conv(x)
        return self.fc(conv_out)


class PatchDiscriminator(nn.Module):
    """
    Patch Discriminator (PatchGAN) for more fine-grained discrimination.
    Instead of classifying the whole image, it classifies image patches.
    """
    
    def __init__(
        self,
        image_size: int = 28,
        channels: int = 1,
        hidden_dims: list = None,
        n_layers: int = 3
    ):
        """
        Initialize the Patch Discriminator.
        
        Args:
            image_size: Size of the input image
            channels: Number of input channels
            hidden_dims: Base number of hidden channels
            n_layers: Number of discriminator layers
        """
        super(PatchDiscriminator, self).__init__()
        
        self.channels = channels
        self.n_layers = n_layers
        
        # Default hidden dimensions
        if hidden_dims is None:
            hidden_dims = 64
        
        self.hidden_dims = hidden_dims
        
        # Build the model
        layers = []
        in_channels = channels
        
        # First layer
        layers.append(
            nn.Conv2d(in_channels, hidden_dims, kernel_size=4, stride=2, padding=1)
        )
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Middle layers
        for i in range(1, n_layers):
            layers.append(
                nn.Conv2d(
                    hidden_dims * (2 ** (i-1)),
                    hidden_dims * (2 ** i),
                    kernel_size=4,
                    stride=2,
                    padding=1
                )
            )
            layers.append(nn.BatchNorm2d(hidden_dims * (2 ** i)))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Final layers to get patch output
        layers.append(
            nn.Conv2d(hidden_dims * (2 ** (n_layers-1)), 1, kernel_size=4, stride=1, padding=1)
        )
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input image tensor
            
        Returns:
            Patch-wise discrimination output
        """
        return self.model(x)


if __name__ == "__main__":
    # Test the discriminators
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Test unconditional discriminator
    discriminator = Discriminator(image_size=28)
    discriminator.to(device)
    
    x = torch.randn(64, 1, 28, 28, device=device)
    out = discriminator(x)
    print(f"Discriminator output shape: {out.shape}")
    
    # Test conditional discriminator
    labels = torch.randint(0, 10, (64,), device=device)
    cond_discriminator = ConditionalDiscriminator(image_size=28, num_classes=10)
    cond_discriminator.to(device)
    
    out_cond = cond_discriminator(x, labels)
    print(f"Conditional discriminator output shape: {out_cond.shape}")
    
    # Test patch discriminator
    patch_disc = PatchDiscriminator(image_size=28)
    patch_disc.to(device)
    
    out_patch = patch_disc(x)
    print(f"Patch discriminator output shape: {out_patch.shape}")
    
    print("Discriminator tests passed!")
