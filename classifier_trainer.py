"""
Classifier Training Module
===========================
This module implements the training loop for the MNIST classifier.
It supports training on real data, augmented data, and semi-supervised learning.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Optional, Tuple, List
from tqdm import tqdm
import numpy as np

from classifier import MNISTClassifier, DeepMNISTClassifier, LightweightClassifier
from generator import Generator, ConditionalGenerator


class ClassifierTrainer:
    """
    Trainer for MNIST digit classifier.
    
    Supports:
        - Standard supervised training
        - Training with GAN-generated augmented data
        - Semi-supervised learning
    """
    
    def __init__(
        self,
        classifier: nn.Module,
        device: torch.device,
        lr: float = 0.001,
        weight_decay: float = 1e-4,
        num_classes: int = 10
    ):
        """
        Initialize the Classifier Trainer.
        
        Args:
            classifier: Classifier network
            device: Training device (CPU or CUDA)
            lr: Learning rate
            weight_decay: L2 regularization
            num_classes: Number of output classes
        """
        self.classifier = classifier.to(device)
        self.device = device
        self.num_classes = num_classes
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.Adam(
            classifier.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
    def train_step(
        self,
        train_images: torch.Tensor,
        train_labels: torch.Tensor
    ) -> Tuple[float, float]:
        """
        Perform one training step.
        
        Args:
            train_images: Batch of training images
            train_labels: Batch of training labels
            
        Returns:
            Tuple of (loss, accuracy)
        """
        self.classifier.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        outputs = self.classifier(train_images)
        loss = self.criterion(outputs, train_labels)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        # Calculate accuracy
        with torch.no_grad():
            predictions = torch.argmax(outputs, dim=1)
            accuracy = (predictions == train_labels).float().mean()
            
        return loss.item(), accuracy.item()
    
    def evaluate(
        self,
        data_loader: DataLoader
    ) -> Dict[str, float]:
        """
        Evaluate the classifier on a dataset.
        
        Args:
            data_loader: Data loader for evaluation
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.classifier.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.classifier(images)
                loss = self.criterion(outputs, labels)
                
                # Calculate predictions
                predictions = torch.argmax(outputs, dim=1)
                
                # Accumulate metrics
                total_loss += loss.item() * images.size(0)
                total_correct += (predictions == labels).sum().item()
                total_samples += images.size(0)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate averages
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        
        return {
            'loss': avg_loss,
            'accuracy': avg_acc,
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels)
        }
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Data loader for training
            epoch: Current epoch number
            verbose: Whether to print progress
            
        Returns:
            Dictionary containing epoch metrics
        """
        epoch_loss = 0.0
        epoch_acc = 0.0
        num_batches = 0
        
        progress_bar = tqdm(
            train_loader,
            desc=f'Epoch {epoch}',
            disable=not verbose
        )
        
        for batch_idx, (images, labels) in enumerate(progress_bar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            loss, acc = self.train_step(images, labels)
            
            epoch_loss += loss
            epoch_acc += acc
            num_batches += 1
            
            progress_bar.set_postfix({
                'loss': f"{loss:.4f}",
                'acc': f"{acc:.4f}"
            })
        
        # Calculate averages
        avg_loss = epoch_loss / num_batches
        avg_acc = epoch_acc / num_batches
        
        self.history['train_loss'].append(avg_loss)
        self.history['train_acc'].append(avg_acc)
        
        return {
            'loss': avg_loss,
            'accuracy': avg_acc
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 30,
        save_path: Optional[str] = None,
        save_interval: int = 10,
        verbose: bool = True
    ) -> Dict[str, list]:
        """
        Train the classifier for multiple epochs.
        
        Args:
            train_loader: Data loader for training
            val_loader: Optional validation data loader
            num_epochs: Number of training epochs
            save_path: Path to save model checkpoints
            save_interval: Epochs between model saves
            verbose: Whether to print progress
            
        Returns:
            Training history dictionary
        """
        import os
        if save_path:
            os.makedirs(save_path, exist_ok=True)
        
        best_val_acc = 0.0
        
        for epoch in range(1, num_epochs + 1):
            # Train epoch
            train_metrics = self.train_epoch(train_loader, epoch, verbose)
            
            # Evaluate on validation set
            if val_loader:
                val_metrics = self.evaluate(val_loader)
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_acc'].append(val_metrics['accuracy'])
                
                if verbose:
                    print(f"\n  Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
                    print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
                
                # Update learning rate
                self.scheduler.step(val_metrics['accuracy'])
                
                # Save best model
                if val_metrics['accuracy'] > best_val_acc:
                    best_val_acc = val_metrics['accuracy']
                    if save_path:
                        self.save_model(f"{save_path}/best_classifier.pth")
            else:
                if verbose:
                    print(f"\n  Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
                self.scheduler.step(train_metrics['accuracy'])
            
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
            
            # Save checkpoint
            if save_path and epoch % save_interval == 0:
                self.save_checkpoint(f"{save_path}/checkpoint_epoch_{epoch}.pth")
        
        return self.history
    
    def train_with_augmentation(
        self,
        train_loader: DataLoader,
        generator: nn.Module,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 30,
        augment_ratio: float = 0.5,
        save_path: Optional[str] = None,
        verbose: bool = True
    ) -> Dict[str, list]:
        """
        Train classifier with GAN-generated augmented data.
        
        Args:
            train_loader: Data loader for real training data
            generator: GAN generator for creating augmented data
            val_loader: Optional validation data loader
            num_epochs: Number of training epochs
            augment_ratio: Ratio of augmented to real data in each batch
            save_path: Path to save model checkpoints
            verbose: Whether to print progress
            
        Returns:
            Training history dictionary
        """
        import os
        if save_path:
            os.makedirs(save_path, exist_ok=True)
        
        generator.eval()
        best_val_acc = 0.0
        
        for epoch in range(1, num_epochs + 1):
            epoch_loss = 0.0
            epoch_acc = 0.0
            num_batches = 0
            
            progress_bar = tqdm(
                train_loader,
                desc=f'Epoch {epoch} (Augmented)',
                disable=not verbose
            )
            
            for batch_idx, (real_images, real_labels) in enumerate(progress_bar):
                real_images = real_images.to(self.device)
                real_labels = real_labels.to(self.device)
                
                batch_size = real_images.size(0)
                
                # Generate augmented data
                num_augmented = int(batch_size * augment_ratio)
                if num_augmented > 0:
                    z = torch.randn(num_augmented, generator.latent_dim, device=self.device)
                    gen_labels = torch.randint(0, generator.num_classes, (num_augmented,), device=self.device)
                    fake_images = generator(z, gen_labels)
                    
                    # Combine real and augmented data
                    combined_images = torch.cat([real_images, fake_images], dim=0)
                    combined_labels = torch.cat([real_labels, gen_labels], dim=0)
                    
                    # Shuffle
                    perm = torch.randperm(combined_images.size(0))
                    combined_images = combined_images[perm]
                    combined_labels = combined_labels[perm]
                else:
                    combined_images = real_images
                    combined_labels = real_labels
                
                loss, acc = self.train_step(combined_images, combined_labels)
                
                epoch_loss += loss
                epoch_acc += acc
                num_batches += 1
                
                progress_bar.set_postfix({
                    'loss': f"{loss:.4f}",
                    'acc': f"{acc:.4f}"
                })
            
            # Calculate averages
            avg_loss = epoch_loss / num_batches
            avg_acc = epoch_acc / num_batches
            
            self.history['train_loss'].append(avg_loss)
            self.history['train_acc'].append(avg_acc)
            
            # Evaluate on validation set
            if val_loader:
                val_metrics = self.evaluate(val_loader)
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_acc'].append(val_metrics['accuracy'])
                
                if verbose:
                    print(f"\n  Train Loss: {avg_loss:.4f}, Train Acc: {avg_acc:.4f}")
                    print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
                
                self.scheduler.step(val_metrics['accuracy'])
                
                if val_metrics['accuracy'] > best_val_acc:
                    best_val_acc = val_metrics['accuracy']
                    if save_path:
                        self.save_model(f"{save_path}/best_classifier.pth")
            else:
                if verbose:
                    print(f"\n  Train Loss: {avg_loss:.4f}, Train Acc: {avg_acc:.4f}")
                self.scheduler.step(avg_acc)
            
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
        
        return self.history
    
    def save_model(self, path: str):
        """Save classifier state."""
        torch.save({
            'classifier_state_dict': self.classifier.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }, path)
        
    def save_checkpoint(self, path: str):
        """Save complete checkpoint."""
        torch.save({
            'classifier_state_dict': self.classifier.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history
        }, path)
        
    def load_checkpoint(self, path: str, load_opt: bool = True):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.classifier.load_state_dict(checkpoint['classifier_state_dict'])
        
        if load_opt and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                
        if 'history' in checkpoint:
            self.history = checkpoint['history']


if __name__ == "__main__":
    # Quick test of classifier trainer
    import os
    os.makedirs('./test_checkpoints', exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create classifier
    classifier = MNISTClassifier()
    
    # Create trainer
    trainer = ClassifierTrainer(
        classifier=classifier,
        device=device,
        lr=0.001
    )
    
    # Create dummy data loader
    from data_loader import get_mnist_loaders
    train_loader, val_loader = get_mnist_loaders(batch_size=64, download=True)
    
    # Train for one epoch
    history = trainer.train_epoch(train_loader, epoch=1, verbose=True)
    
    print(f"\nEpoch completed!")
    print(f"Train Loss: {history['loss']:.4f}")
    print(f"Train Accuracy: {history['accuracy']:.4f}")
