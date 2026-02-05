"""
Evaluation Metrics Module
=========================
This module provides comprehensive evaluation metrics for GAN and classifier evaluation.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


class ClassifierMetrics:
    """
    Comprehensive metrics for classifier evaluation.
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize classifier metrics.
        
        Args:
            num_classes: Number of classes
            class_names: Optional list of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        
    def calculate_accuracy(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """
        Calculate accuracy.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            
        Returns:
            Accuracy score
        """
        return accuracy_score(labels, predictions)
    
    def calculate_precision(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        average: str = 'weighted'
    ) -> float:
        """
        Calculate precision score.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            average: Averaging strategy ('macro', 'weighted', 'micro')
            
        Returns:
            Precision score
        """
        return precision_score(labels, predictions, average=average, zero_division=0)
    
    def calculate_recall(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        average: str = 'weighted'
    ) -> float:
        """
        Calculate recall score.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            average: Averaging strategy
            
        Returns:
            Recall score
        """
        return recall_score(labels, predictions, average=average, zero_division=0)
    
    def calculate_f1(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        average: str = 'weighted'
    ) -> float:
        """
        Calculate F1 score.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            average: Averaging strategy
            
        Returns:
            F1 score
        """
        return f1_score(labels, predictions, average=average, zero_division=0)
    
    def calculate_confusion_matrix(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> np.ndarray:
        """
        Calculate confusion matrix.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            
        Returns:
            Confusion matrix array
        """
        return confusion_matrix(labels, predictions)
    
    def calculate_per_class_accuracy(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> Dict[int, float]:
        """
        Calculate per-class accuracy.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            
        Returns:
            Dictionary mapping class index to accuracy
        """
        cm = self.calculate_confusion_matrix(predictions, labels)
        per_class_acc = {}
        
        for i in range(self.num_classes):
            if cm[i].sum() > 0:
                per_class_acc[i] = cm[i, i] / cm[i].sum()
            else:
                per_class_acc[i] = 0.0
                
        return per_class_acc
    
    def calculate_all_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray
    ) -> Dict:
        """
        Calculate all classification metrics.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            
        Returns:
            Dictionary containing all metrics
        """
        return {
            'accuracy': self.calculate_accuracy(predictions, labels),
            'precision': self.calculate_precision(predictions, labels),
            'recall': self.calculate_recall(predictions, labels),
            'f1_score': self.calculate_f1(predictions, labels),
            'confusion_matrix': self.calculate_confusion_matrix(predictions, labels),
            'per_class_accuracy': self.calculate_per_class_accuracy(predictions, labels)
        }
    
    def plot_confusion_matrix(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 8)
    ) -> plt.Figure:
        """
        Plot and optionally save confusion matrix.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            save_path: Optional path to save the figure
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        cm = self.calculate_confusion_matrix(predictions, labels)
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax
        )
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('Confusion Matrix')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    def get_classification_report(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        output_dict: bool = False
    ) -> str:
        """
        Get detailed classification report.
        
        Args:
            predictions: Predicted class indices
            labels: True class labels
            output_dict: Whether to return as dictionary
            
        Returns:
            Classification report string or dictionary
        """
        return classification_report(
            labels,
            predictions,
            target_names=self.class_names,
            output_dict=output_dict
        )


class GANMetrics:
    """
    Metrics for GAN evaluation.
    """
    
    @staticmethod
    def calculate_inception_score(
        images: torch.Tensor,
        device: torch.device,
        num_splits: int = 10,
        eps: float = 1e-16
    ) -> Tuple[float, float]:
        """
        Calculate Inception Score for generated images.
        Note: This is a simplified version using classifier instead of Inception.
        
        Args:
            images: Generated images tensor
            device: Device to run evaluation on
            num_splits: Number of splits for IS calculation
            eps: Small value for numerical stability
            
        Returns:
            Tuple of (mean IS, standard deviation)
        """
        # Use a pretrained classifier for MNIST
        from classifier import MNISTClassifier
        
        classifier = MNISTClassifier().to(device)
        classifier.eval()
        
        with torch.no_grad():
            # Get predictions
            images = images.to(device)
            probs = classifier.predict_proba(images)
            
            # Calculate KL divergence
            p = probs.mean(dim=0)
            kl_divs = torch.sum(probs * (torch.log(probs + eps) - torch.log(p + eps)), dim=1)
            
            # Calculate inception score
            mean_kl = kl_divs.mean()
            std_kl = kl_divs.std()
            
        return float(np.exp(mean_kl.item())), float(std_kl.item())
    
    @staticmethod
    def calculate_frechet_inception_distance(
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        device: torch.device
    ) -> float:
        """
        Calculate Fréchet Inception Distance.
        Note: This is a simplified version using classifier features.
        
        Args:
            real_images: Real images tensor
            fake_images: Generated images tensor
            device: Device to run evaluation on
            
        Returns:
            FID score
        """
        from classifier import MNISTClassifier
        
        classifier = MNISTClassifier().to(device)
        classifier.eval()
        
        # Extract features
        with torch.no_grad():
            real_features = classifier.feature_extractor(real_images.to(device))
            fake_features = classifier.feature_extractor(fake_images.to(device))
            
            # Calculate FID
            mu_real = real_features.mean(dim=0)
            mu_fake = fake_features.mean(dim=0)
            
            sigma_real = torch.cov(real_features.T)
            sigma_fake = torch.cov(fake_features.T)
            
            # Calculate FID
            diff = mu_real - mu_fake
            covmean = torch.sqrt(sigma_real * sigma_fake)
            
            fid = torch.sum(diff * diff) + torch.trace(sigma_real + sigma_fake - 2 * covmean)
            
        return float(fid.item())
    
    @staticmethod
    def calculate_discriminator_scores(
        discriminator: torch.nn.Module,
        real_images: torch.Tensor,
        fake_images: torch.Tensor,
        device: torch.device
    ) -> Dict[str, float]:
        """
        Calculate discriminator scores on real and fake images.
        
        Args:
            discriminator: Discriminator network
            real_images: Real images tensor
            fake_images: Generated images tensor
            device: Device to run evaluation on
            
        Returns:
            Dictionary containing score metrics
        """
        discriminator.eval()
        
        with torch.no_grad():
            real_scores = discriminator(real_images.to(device))
            fake_scores = discriminator(fake_images.to(device))
            
        return {
            'real_mean': float(real_scores.mean().item()),
            'real_std': float(real_scores.std().item()),
            'fake_mean': float(fake_scores.mean().item()),
            'fake_std': float(fake_scores.std().item()),
            'score_gap': float(abs(real_scores.mean() - fake_scores.mean()).item())
        }
    
    @staticmethod
    def generate_samples_quality_check(
        generator: torch.nn.Module,
        device: torch.device,
        num_samples: int = 1000
    ) -> Dict[str, float]:
        """
        Check the quality of generated samples using classifier.
        
        Args:
            generator: Generator network
            device: Device to run evaluation on
            num_samples: Number of samples to generate
            
        Returns:
            Dictionary containing quality metrics
        """
        from classifier import MNISTClassifier
        
        generator.eval()
        classifier = MNISTClassifier().to(device)
        classifier.eval()
        
        # Generate samples
        with torch.no_grad():
            z = torch.randn(num_samples, generator.latent_dim, device=device)
            fake_images = generator(z)
            
            # Get classifier predictions
            predictions = classifier.predict(fake_images.to(device))
            
        # Calculate diversity metrics
        unique_predictions = len(np.unique(predictions.cpu().numpy()))
        
        return {
            'num_unique_classes': unique_predictions,
            'coverage': unique_predictions / 10.0,  # 10 classes in MNIST
            'sample_diversity': unique_predictions / num_samples
        }


class TrainingVisualizer:
    """
    Visualization utilities for training progress.
    """
    
    @staticmethod
    def plot_training_history(
        history: Dict[str, List[float]],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8)
    ) -> plt.Figure:
        """
        Plot training history curves.
        
        Args:
            history: Dictionary containing training history
            save_path: Optional path to save the figure
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Plot losses
        axes[0, 0].plot(epochs, history['train_loss'], label='Train Loss', color='blue')
        if 'val_loss' in history:
            axes[0, 0].plot(epochs, history['val_loss'], label='Val Loss', color='red')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot accuracies
        axes[0, 1].plot(epochs, history['train_acc'], label='Train Acc', color='blue')
        if 'val_acc' in history:
            axes[0, 1].plot(epochs, history['val_acc'], label='Val Acc', color='red')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot learning rate
        if 'lr' in history:
            axes[1, 0].plot(epochs, history['lr'], color='green')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].grid(True)
            axes[1, 0].set_yscale('log')
        
        # Plot GAN-specific metrics
        if 'd_loss' in history and 'g_loss' in history:
            gan_epochs = range(1, len(history['d_loss']) + 1)
            axes[1, 1].plot(gan_epochs, history['d_loss'], label='D Loss', color='red')
            axes[1, 1].plot(gan_epochs, history['g_loss'], label='G Loss', color='blue')
            axes[1, 1].set_xlabel('Batch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].set_title('GAN Loss Curves')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    @staticmethod
    def plot_generated_samples(
        generator: torch.nn.Module,
        device: torch.device,
        num_samples: int = 64,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 12)
    ) -> plt.Figure:
        """
        Visualize generated samples from the generator.
        
        Args:
            generator: Generator network
            device: Device to run evaluation on
            num_samples: Number of samples to generate
            save_path: Optional path to save the figure
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        generator.eval()
        
        with torch.no_grad():
            z = torch.randn(num_samples, generator.latent_dim, device=device)
            fake_images = generator(z)
            
        # Denormalize images from [-1, 1] to [0, 1]
        fake_images = (fake_images + 1) / 2
        fake_images = fake_images.clamp(0, 1)
        
        # Create grid
        grid_size = int(np.sqrt(num_samples))
        fig, axes = plt.subplots(grid_size, grid_size, figsize=figsize)
        
        for idx, ax in enumerate(axes.flat):
            if idx < num_samples:
                ax.imshow(fake_images[idx].cpu().squeeze(), cmap='gray')
                ax.axis('off')
            else:
                ax.axis('off')
                
        plt.suptitle('Generated Samples', fontsize=16)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    @staticmethod
    def plot_real_vs_generated(
        real_images: torch.Tensor,
        generator: torch.nn.Module,
        device: torch.device,
        num_samples: int = 32,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6)
    ) -> plt.Figure:
        """
        Compare real and generated images side by side.
        
        Args:
            real_images: Real images from dataset
            generator: Generator network
            device: Device to run evaluation on
            num_samples: Number of samples per row
            save_path: Optional path to save the figure
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        generator.eval()
        
        # Get real images
        real_subset = real_images[:num_samples]
        
        # Generate fake images
        with torch.no_grad():
            z = torch.randn(num_samples, generator.latent_dim, device=device)
            fake_images = generator(z)
            
        # Denormalize
        real_subset = (real_subset + 1) / 2
        fake_images = (fake_images + 1) / 2
        
        fig, axes = plt.subplots(2, num_samples, figsize=figsize)
        
        # Plot real images
        for idx in range(num_samples):
            axes[0, idx].imshow(real_subset[idx].cpu().squeeze(), cmap='gray')
            axes[0, idx].axis('off')
            
        # Plot generated images
        for idx in range(num_samples):
            axes[1, idx].imshow(fake_images[idx].cpu().squeeze(), cmap='gray')
            axes[1, idx].axis('off')
            
        axes[0, 0].set_ylabel('Real', fontsize=12)
        axes[1, 0].set_ylabel('Generated', fontsize=12)
        
        plt.suptitle('Real vs Generated Samples', fontsize=16)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig


if __name__ == "__main__":
    # Test the metrics
    from classifier import MNISTClassifier
    
    # Create classifier metrics
    metrics = ClassifierMetrics(num_classes=10)
    
    # Create dummy predictions and labels
    predictions = np.random.randint(0, 10, 100)
    labels = np.random.randint(0, 10, 100)
    
    # Calculate metrics
    all_metrics = metrics.calculate_all_metrics(predictions, labels)
    print("Accuracy:", all_metrics['accuracy'])
    print("Precision:", all_metrics['precision'])
    print("Recall:", all_metrics['recall'])
    print("F1 Score:", all_metrics['f1_score'])
    
    # Plot confusion matrix
    fig = metrics.plot_confusion_matrix(predictions, labels)
    plt.close()
    
    print("Metrics tests passed!")
