"""
MNIST Data Loader Module
========================
This module provides data loading and preprocessing utilities for the MNIST dataset.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import sys
from typing import Optional, Tuple


class MNISTDataLoader:
    """Data loader for MNIST dataset with preprocessing and augmentation."""
    
    def __init__(
        self,
        batch_size: int = 64,
        image_size: int = 28,
        num_workers: int = 2,
        download: bool = True,
        train_fraction: float = 1.0
    ):
        """
        Initialize MNIST data loader.
        
        Args:
            batch_size: Number of samples per batch
            image_size: Target size for images (will be resized to square)
            num_workers: Number of data loading workers
            download: Whether to download the dataset
            train_fraction: Fraction of training data to use (for quick experiments)
        """
        self.batch_size = batch_size
        self.image_size = image_size
        self.num_workers = num_workers
        self.train_fraction = train_fraction
        
        # Define transformations
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
        ])
        
        # Setup data
        self.train_dataset = None
        self.test_dataset = None
        self.train_loader = None
        self.test_loader = None
        
    def _setup_data(self, download: bool = True):
        """Setup train and test datasets."""
        # Training data
        self.train_dataset = torchvision.datasets.MNIST(
            root='./data',
            train=True,
            download=download,
            transform=self.transform
        )
        
        # Test data
        self.test_dataset = torchvision.datasets.MNIST(
            root='./data',
            train=False,
            download=download,
            transform=self.transform
        )
        
    def _create_loaders(self):
        """Create train and test data loaders."""
        # Handle Windows multiprocessing
        is_windows = sys.platform == 'win32'
        num_workers = 0 if is_windows else self.num_workers
        
        # Apply train fraction if needed
        if self.train_fraction < 1.0:
            train_size = int(len(self.train_dataset) * self.train_fraction)
            indices = np.random.choice(len(self.train_dataset), train_size, replace=False)
            train_subset = Subset(self.train_dataset, indices)
        else:
            train_subset = self.train_dataset
            
        # Create data loaders
        self.train_loader = DataLoader(
            train_subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=not is_windows,
            drop_last=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=not is_windows
        )
        
    def load(self, download: bool = True) -> Tuple[DataLoader, DataLoader]:
        """
        Load MNIST dataset and return data loaders.
        
        Args:
            download: Whether to download the dataset
            
        Returns:
            Tuple of (train_loader, test_loader)
        """
        self._setup_data(download)
        self._create_loaders()
        return self.train_loader, self.test_loader


def get_mnist_loaders(
    batch_size: int = 64,
    image_size: int = 28,
    num_workers: int = 2,
    download: bool = True,
    train_fraction: float = 1.0
) -> Tuple[DataLoader, DataLoader]:
    """
    Convenience function to get MNIST data loaders.
    
    Args:
        batch_size: Number of samples per batch
        image_size: Target size for images
        num_workers: Number of data loading workers
        download: Whether to download the dataset
        train_fraction: Fraction of training data to use
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    loader = MNISTDataLoader(
        batch_size=batch_size,
        image_size=image_size,
        num_workers=num_workers,
        download=download,
        train_fraction=train_fraction
    )
    return loader.load(download=download)


if __name__ == "__main__":
    # Test the data loader
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    
    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of test batches: {len(test_loader)}")
    
    # Get a batch of data
    batch = next(iter(train_loader))
    images, labels = batch
    print(f"Image shape: {images.shape}")
    print(f"Label shape: {labels.shape}")
    print(f"Label distribution: {torch.bincount(labels)}")
