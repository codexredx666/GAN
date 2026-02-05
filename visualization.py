"""
Visualization Utilities Module
==============================
This module provides comprehensive visualization utilities for the GAN and classifier.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Optional, List, Tuple, Dict
import os


class ImageVisualizer:
    """
    Utilities for visualizing images and generated samples.
    """
    
    @staticmethod
    def denormalize(images: torch.Tensor) -> torch.Tensor:
        """
        Denormalize images from [-1, 1] to [0, 1] range.
        
        Args:
            images: Normalized image tensor
            
        Returns:
            Denormalized image tensor
        """
        return (images + 1) / 2
    
    @staticmethod
    def save_image_grid(
        images: torch.Tensor,
        save_path: str,
        nrow: int = 8,
        padding: int = 2,
        normalize: bool = True,
        range: Optional[Tuple[float, float]] = None,
        cmap: str = 'gray'
    ):
        """
        Save a grid of images.
        
        Args:
            images: Image tensor (B, C, H, W)
            save_path: Path to save the image
            nrow: Number of images per row
            padding: Padding between images
            normalize: Whether to normalize images
            range: Value range for normalization
            cmap: Colormap for grayscale images
        """
        from torchvision.utils import save_image as tv_save_image
        
        if normalize:
            images = ImageVisualizer.denormalize(images)
            
        tv_save_image(
            images,
            save_path,
            nrow=nrow,
            padding=padding,
            normalize=True,
            range=(0, 1),
            cmap=cmap
        )
    
    @staticmethod
    def plot_image_grid(
        images: torch.Tensor,
        title: str = '',
        figsize: Tuple[int, int] = (12, 12),
        nrow: int = 8,
        cmap: str = 'gray',
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot a grid of images.
        
        Args:
            images: Image tensor (B, C, H, W)
            title: Figure title
            figsize: Figure size
            nrow: Number of images per row
            cmap: Colormap
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        images = ImageVisualizer.denormalize(images)
        images = images.cpu()
        
        num_images = images.size(0)
        ncol = (num_images + nrow - 1) // nrow
        
        fig, axes = plt.subplots(nrow, ncol, figsize=figsize)
        
        if num_images == 1:
            axes = np.array([axes])
        
        axes = axes.flatten()
        
        for idx in range(len(axes)):
            if idx < num_images:
                axes[idx].imshow(images[idx].squeeze(), cmap=cmap)
                axes[idx].axis('off')
            else:
                axes[idx].axis('off')
        
        fig.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    @staticmethod
    def plot_side_by_side(
        images1: torch.Tensor,
        images2: torch.Tensor,
        title1: str = 'Real',
        title2: str = 'Generated',
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot two sets of images side by side.
        
        Args:
            images1: First set of images
            images2: Second set of images
            title1: Title for first set
            title2: Title for second set
            figsize: Figure size
            save_path: Optional path to save
            
        Returns:
            Matplotlib figure
        """
        images1 = ImageVisualizer.denormalize(images1)
        images2 = ImageVisualizer.denormalize(images2)
        
        fig, (ax1, ax2) = plt.subplots(2, min(len(images1), len(images2)), figsize=figsize)
        
        # Plot real images
        for idx in range(min(len(images1), 5)):
            ax1[idx].imshow(images1[idx].squeeze().cpu(), cmap='gray')
            ax1[idx].axis('off')
            
        # Plot generated images
        for idx in range(min(len(images2), 5)):
            ax2[idx].imshow(images2[idx].squeeze().cpu(), cmap='gray')
            ax2[idx].axis('off')
            
        ax1[0].set_ylabel(title1, fontsize=12)
        ax2[0].set_ylabel(title2, fontsize=12)
        
        return fig
    
    @staticmethod
    def visualize_interpolation(
        generator: nn.Module,
        device: torch.device,
        num_steps: int = 10,
        save_path: Optional[str] = None
    ):
        """
        Visualize latent space interpolation between two random points.
        
        Args:
            generator: Generator network
            device: Device
            num_steps: Number of interpolation steps
            save_path: Optional path to save
            
        Returns:
            Matplotlib figure
        """
        generator.eval()
        
        # Generate two random points
        z1 = torch.randn(1, generator.latent_dim, device=device)
        z2 = torch.randn(1, generator.latent_dim, device=device)
        
        # Interpolate
        alphas = torch.linspace(0, 1, num_steps)
        interpolated_z = []
        
        for alpha in alphas:
            z_interp = (1 - alpha) * z1 + alpha * z2
            interpolated_z.append(z_interp)
            
        interpolated_z = torch.cat(interpolated_z, dim=0)
        
        # Generate images
        with torch.no_grad():
            images = generator(interpolated_z)
            
        # Plot
        fig, axes = plt.subplots(1, num_steps, figsize=(15, 3))
        
        for idx, ax in enumerate(axes):
            img = images[idx].cpu().squeeze()
            img = (img + 1) / 2  # Denormalize
            ax.imshow(img, cmap='gray')
            ax.axis('off')
            ax.set_title(f'α={alphas[idx]:.1f}')
            
        plt.suptitle('Latent Space Interpolation')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig


class TrainingCurveVisualizer:
    """
    Visualizer for training curves and metrics.
    """
    
    @staticmethod
    def plot_gan_losses(
        d_losses: List[float],
        g_losses: List[float],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        Plot GAN generator and discriminator losses.
        
        Args:
            d_losses: List of discriminator losses
            g_losses: List of generator losses
            save_path: Optional path to save
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(d_losses, label='Discriminator Loss', alpha=0.7)
        ax.plot(g_losses, label='Generator Loss', alpha=0.7)
        
        ax.set_xlabel('Batch')
        ax.set_ylabel('Loss')
        ax.set_title('GAN Training Losses')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    @staticmethod
    def plot_gan_accuracies(
        d_real_acc: List[float],
        d_fake_acc: List[float],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        Plot GAN discriminator accuracies.
        
        Args:
            d_real_acc: Discriminator accuracy on real images
            d_fake_acc: Discriminator accuracy on fake images
            save_path: Optional path to save
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(d_real_acc, label='Real Accuracy', alpha=0.7)
        ax.plot(d_fake_acc, label='Fake Accuracy', alpha=0.7)
        
        ax.set_xlabel('Batch')
        ax.set_ylabel('Accuracy')
        ax.set_title('Discriminator Accuracies')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    @staticmethod
    def plot_classifier_metrics(
        train_losses: List[float],
        train_accs: List[float],
        val_losses: Optional[List[float]] = None,
        val_accs: Optional[List[float]] = None,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 5)
    ) -> plt.Figure:
        """
        Plot classifier training metrics.
        
        Args:
            train_losses: Training losses
            train_accs: Training accuracies
            val_losses: Validation losses
            val_accs: Validation accuracies
            save_path: Optional path to save
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        epochs = range(1, len(train_losses) + 1)
        
        # Plot losses
        ax1.plot(epochs, train_losses, label='Train Loss', alpha=0.7)
        if val_losses:
            ax1.plot(epochs, val_losses, label='Val Loss', alpha=0.7)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot accuracies
        ax2.plot(epochs, train_accs, label='Train Accuracy', alpha=0.7)
        if val_accs:
            ax2.plot(epochs, val_accs, label='Val Accuracy', alpha=0.7)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    @staticmethod
    def plot_lr_schedule(
        lrs: List[float],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 4)
    ) -> plt.Figure:
        """
        Plot learning rate schedule.
        
        Args:
            lrs: Learning rates per epoch
            save_path: Optional path to save
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        epochs = range(1, len(lrs) + 1)
        ax.plot(epochs, lrs, 'b-', linewidth=2)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig


class ComparisonVisualizer:
    """
    Visualizer for comparing different models or training strategies.
    """
    
    @staticmethod
    def compare_training_runs(
        histories: Dict[str, Dict],
        metric: str = 'accuracy',
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        Compare training runs on a specific metric.
        
        Args:
            histories: Dictionary mapping run names to history dicts
            metric: Metric to compare
            save_path: Optional path to save
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))
        
        for idx, (run_name, history) in enumerate(histories.items()):
            if metric in history:
                values = history[metric]
                epochs = range(1, len(values) + 1)
                ax.plot(epochs, values, label=run_name, color=colors[idx], alpha=0.8)
                
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'Comparison of Training Runs ({metric})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    @staticmethod
    def plot_per_class_accuracy(
        per_class_acc: Dict[int, float],
        class_names: Optional[List[str]] = None,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        Plot per-class accuracy.
        
        Args:
            per_class_acc: Dictionary mapping class index to accuracy
            class_names: Optional list of class names
            save_path: Optional path to save
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        classes = list(per_class_acc.keys())
        accuracies = list(per_class_acc.values())
        
        if class_names is None:
            class_names = [str(c) for c in classes]
        
        colors = plt.cm.RdYlGn(np.array(accuracies))
        
        bars = ax.bar(classes, accuracies, color=colors, edgecolor='black')
        
        ax.set_xticks(classes)
        ax.set_xticklabels(class_names)
        ax.set_xlabel('Class')
        ax.set_ylabel('Accuracy')
        ax.set_title('Per-Class Accuracy')
        ax.set_ylim(0, 1.1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{acc:.2f}', ha='center', va='bottom', fontsize=9)
        
        ax.grid(True, alpha=0.3, axis='y')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig


def create_summary_visualization(
    save_dir: str,
    train_history: Dict,
    test_metrics: Dict,
    generator: nn.Module,
    device: torch.device,
    train_loader
):
    """
    Create a comprehensive summary visualization.
    
    Args:
        save_dir: Directory to save visualizations
        train_history: Training history dictionary
        test_metrics: Test metrics dictionary
        generator: Trained generator
        device: Device
        train_loader: Training data loader
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Plot training curves
    TrainingCurveVisualizer.plot_classifier_metrics(
        train_history.get('train_loss', []),
        train_history.get('train_acc', []),
        train_history.get('val_loss', []),
        train_history.get('val_acc', []),
        save_path=f"{save_dir}/training_summary.png"
    )
    
    # Generate and save sample images
    generator.eval()
    with torch.no_grad():
        z = torch.randn(64, generator.latent_dim, device=device)
        fake_images = generator(z)
        
    ImageVisualizer.save_image_grid(
        fake_images,
        f"{save_dir}/sample_generations.png",
        nrow=8
    )
    
    # Plot per-class accuracy if available
    if 'per_class_accuracy' in test_metrics:
        ComparisonVisualizer.plot_per_class_accuracy(
            test_metrics['per_class_accuracy'],
            save_path=f"{save_dir}/per_class_accuracy.png"
        )
    
    print(f"Summary visualizations saved to {save_dir}")


if __name__ == "__main__":
    # Test visualization utilities
    import torch.nn as nn
    from generator import Generator
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = Generator(latent_dim=100, image_size=28).to(device)
    
    # Test image grid
    with torch.no_grad():
        z = torch.randn(16, 100, device=device)
        images = generator(z)
        
    fig = ImageVisualizer.plot_image_grid(images, title="Generated Samples", nrow=4)
    plt.close()
    
    # Test GAN loss plot
    d_losses = np.random.randn(100).cumsum()
    g_losses = np.random.randn(100).cumsum()
    fig = TrainingCurveVisualizer.plot_gan_losses(d_losses, g_losses)
    plt.close()
    
    print("Visualization tests passed!")
