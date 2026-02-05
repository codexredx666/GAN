"""
GAN Training Module
===================
This module implements the training loop for the GAN.
It handles both generator and discriminator training with various GAN variants.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
from tqdm import tqdm
import numpy as np

from generator import Generator, ConditionalGenerator
from discriminator import Discriminator, ConditionalDiscriminator


class GANTrainer:
    """
    Trainer for Generative Adversarial Networks.
    
    Supports:
        - Vanilla GAN with BCE loss
        - Least Squares GAN (LSGAN)
        - Wasserstein GAN with Gradient Penalty (WGAN-GP)
    """
    
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        device: torch.device,
        lr_g: float = 0.0002,
        lr_d: float = 0.0002,
        betas: Tuple[float, float] = (0.5, 0.999),
        gan_type: str = 'vanilla',  # 'vanilla', 'lsgan', 'wgan-gp'
        lambda_gp: float = 10.0
    ):
        """
        Initialize the GAN Trainer.
        
        Args:
            generator: Generator network
            discriminator: Discriminator network
            device: Training device (CPU or CUDA)
            lr_g: Learning rate for generator
            lr_d: Learning rate for discriminator
            betas: Adam optimizer beta parameters
            gan_type: Type of GAN loss ('vanilla', 'lsgan', 'wgan-gp')
            lambda_gp: Gradient penalty coefficient for WGAN-GP
        """
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.device = device
        self.gan_type = gan_type
        self.lambda_gp = lambda_gp
        
        # Optimizers
        self.optimizer_G = optim.Adam(
            generator.parameters(),
            lr=lr_g,
            betas=betas
        )
        self.optimizer_D = optim.Adam(
            discriminator.parameters(),
            lr=lr_d,
            betas=betas
        )
        
        # Loss functions
        if gan_type == 'lsgan':
            self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.BCELoss()
            
        # Training history
        self.history = {
            'd_loss': [],
            'g_loss': [],
            'd_real_acc': [],
            'd_fake_acc': [],
            'gp': []
        }
        
    def _calculate_gradient_penalty(
        self,
        real_samples: torch.Tensor,
        fake_samples: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate gradient penalty for WGAN-GP.
        
        Args:
            real_samples: Real image samples
            fake_samples: Generated fake samples
            
        Returns:
            Gradient penalty scalar
        """
        # Random weight for interpolation
        alpha = torch.rand(real_samples.size(0), 1, 1, 1, device=self.device)
        
        # Interpolate between real and fake samples
        interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
        
        # Get discriminator output for interpolates
        d_interpolates = self.discriminator(interpolates)
        
        # Get gradients with respect to interpolates
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Calculate gradient penalty
        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return gradient_penalty
        
    def train_step(
        self,
        real_images: torch.Tensor,
        batch_size: int
    ) -> Dict[str, float]:
        """
        Perform one training step for both generator and discriminator.
        
        Args:
            real_images: Batch of real images
            batch_size: Batch size
            
        Returns:
            Dictionary containing loss values
        """
        # Ground truth labels
        real_labels = torch.ones(batch_size, 1, device=self.device)
        fake_labels = torch.zeros(batch_size, 1, device=self.device)
        
        # =====================
        # Train Discriminator
        # =====================
        self.optimizer_D.zero_grad()
        
        # Real images
        if self.gan_type == 'wgan-gp':
            d_real = self.discriminator.discriminate(real_images)
            d_loss_real = -torch.mean(d_real)
        else:
            d_real = self.discriminator(real_images)
            d_loss_real = self.criterion(d_real, real_labels)
            
        # Fake images
        z = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
        fake_images = self.generator(z)
        
        if self.gan_type == 'wgan-gp':
            d_fake = self.discriminator.discriminate(fake_images.detach())
            d_loss_fake = torch.mean(d_fake)
        else:
            d_fake = self.discriminator(fake_images.detach())
            d_loss_fake = self.criterion(d_fake, fake_labels)
            
        # Gradient penalty for WGAN-GP
        gp = 0
        if self.gan_type == 'wgan-gp':
            gp = self._calculate_gradient_penalty(real_images, fake_images)
            d_loss = d_loss_real + d_loss_fake + self.lambda_gp * gp
        else:
            d_loss = d_loss_real + d_loss_fake
            
        # Backward pass and optimize
        d_loss.backward()
        self.optimizer_D.step()
        
        # =====================
        # Train Generator
        # =====================
        # Skip generator training every few steps for faster training
        self.optimizer_G.zero_grad()
        
        # Generate fake images
        z = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
        fake_images = self.generator(z)
        
        if self.gan_type == 'wgan-gp':
            g_loss = -torch.mean(self.discriminator.discriminate(fake_images))
        else:
            g_output = self.discriminator(fake_images)
            g_loss = self.criterion(g_output, real_labels)
            
        # Backward pass and optimize
        g_loss.backward()
        self.optimizer_G.step()
        
        # Calculate discriminator accuracy
        with torch.no_grad():
            if self.gan_type == 'wgan-gp':
                d_real_acc = (d_real > 0).float().mean()
                d_fake_acc = (d_fake < 0).float().mean()
            else:
                d_real_acc = (d_real > 0.5).float().mean()
                d_fake_acc = (d_fake < 0.5).float().mean()
        
        # Record history
        self.history['d_loss'].append(d_loss.item())
        self.history['g_loss'].append(g_loss.item())
        self.history['d_real_acc'].append(d_real_acc.item())
        self.history['d_fake_acc'].append(d_fake_acc.item())
        if self.gan_type == 'wgan-gp':
            self.history['gp'].append(gp.item())
            
        return {
            'd_loss': d_loss.item(),
            'g_loss': g_loss.item(),
            'd_real_acc': d_real_acc.item(),
            'd_fake_acc': d_fake_acc.item(),
            'gp': gp.item() if self.gan_type == 'wgan-gp' else 0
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
            Dictionary containing average epoch metrics
        """
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = {
            'd_loss': 0.0,
            'g_loss': 0.0,
            'd_real_acc': 0.0,
            'd_fake_acc': 0.0,
            'gp': 0.0
        }
        
        progress_bar = tqdm(
            train_loader,
            desc=f'Epoch {epoch}',
            disable=not verbose
        )
        
        for batch_idx, (real_images, _) in enumerate(progress_bar):
            batch_size = real_images.size(0)
            real_images = real_images.to(self.device)
            
            losses = self.train_step(real_images, batch_size)
            
            # Accumulate losses
            for key in epoch_losses:
                epoch_losses[key] += losses[key]
            
            # Update progress bar
            progress_bar.set_postfix({
                'D_loss': f"{losses['d_loss']:.4f}",
                'G_loss': f"{losses['g_loss']:.4f}"
            })
        
        # Calculate averages
        num_batches = len(train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
            
        return epoch_losses
    
    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int,
        save_path: str,
        save_interval: int = 10,
        verbose: bool = True
    ) -> Dict[str, list]:
        """
        Train the GAN for multiple epochs.
        
        Args:
            train_loader: Data loader for training
            num_epochs: Number of training epochs
            save_path: Path to save model checkpoints
            save_interval: Epochs between model saves
            verbose: Whether to print progress
            
        Returns:
            Training history dictionary
        """
        import os
        os.makedirs(save_path, exist_ok=True)
        
        best_g_loss = float('inf')
        
        for epoch in range(1, num_epochs + 1):
            epoch_losses = self.train_epoch(train_loader, epoch, verbose)
            
            if verbose:
                print(f"\nEpoch {epoch}/{num_epochs}")
                print(f"  D Loss: {epoch_losses['d_loss']:.4f}")
                print(f"  G Loss: {epoch_losses['g_loss']:.4f}")
                print(f"  D Real Acc: {epoch_losses['d_real_acc']:.4f}")
                print(f"  D Fake Acc: {epoch_losses['d_fake_acc']:.4f}")
                if self.gan_type == 'wgan-gp':
                    print(f"  Gradient Penalty: {epoch_losses['gp']:.4f}")
            
            # Save best generator
            if epoch_losses['g_loss'] < best_g_loss:
                best_g_loss = epoch_losses['g_loss']
                self.save_generator(f"{save_path}/best_generator.pth")
                
            # Save checkpoint
            if epoch % save_interval == 0:
                self.save_checkpoint(f"{save_path}/checkpoint_epoch_{epoch}.pth")
                
        return self.history
    
    def save_generator(self, path: str):
        """Save generator state."""
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'optimizer_state_dict': self.optimizer_G.state_dict()
        }, path)
        
    def save_discriminator(self, path: str):
        """Save discriminator state."""
        torch.save({
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_state_dict': self.optimizer_D.state_dict()
        }, path)
        
    def save_checkpoint(self, path: str):
        """Save complete checkpoint."""
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'history': self.history
        }, path)
        
    def load_checkpoint(self, path: str, load_opt: bool = True):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        
        if load_opt and 'optimizer_G_state_dict' in checkpoint:
            self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
            self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
            
        if 'history' in checkpoint:
            self.history = checkpoint['history']


class ConditionalGANTrainer(GANTrainer):
    """
    Trainer for Conditional GANs with class labels.
    """
    
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        device: torch.device,
        lr_g: float = 0.0002,
        lr_d: float = 0.0002,
        betas: Tuple[float, float] = (0.5, 0.999),
        gan_type: str = 'vanilla',
        lambda_gp: float = 10.0
    ):
        super().__init__(
            generator,
            discriminator,
            device,
            lr_g,
            lr_d,
            betas,
            gan_type,
            lambda_gp
        )
        
    def train_step(
        self,
        real_images: torch.Tensor,
        real_labels: torch.Tensor,
        batch_size: int
    ) -> Dict[str, float]:
        """
        Perform one training step with class labels.
        
        Args:
            real_images: Batch of real images
            real_labels: Class labels for real images
            batch_size: Batch size
            
        Returns:
            Dictionary containing loss values
        """
        real_labels = real_labels.to(self.device)
        
        # Ground truth labels
        real_targets = torch.ones(batch_size, 1, device=self.device)
        fake_targets = torch.zeros(batch_size, 1, device=self.device)
        
        # =====================
        # Train Discriminator
        # =====================
        self.optimizer_D.zero_grad()
        
        # Real images with labels
        if self.gan_type == 'wgan-gp':
            d_real = self.discriminator.discriminate(real_images, real_labels)
            d_loss_real = -torch.mean(d_real)
        else:
            d_real = self.discriminator(real_images, real_labels)
            d_loss_real = self.criterion(d_real, real_targets)
            
        # Fake images
        z = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
        fake_labels = torch.randint(0, self.generator.num_classes, (batch_size,), device=self.device)
        fake_images = self.generator(z, fake_labels)
        
        if self.gan_type == 'wgan-gp':
            d_fake = self.discriminator.discriminate(fake_images.detach(), fake_labels)
            d_loss_fake = torch.mean(d_fake)
        else:
            d_fake = self.discriminator(fake_images.detach(), fake_labels)
            d_loss_fake = self.criterion(d_fake, fake_targets)
            
        # Gradient penalty for WGAN-GP
        gp = 0
        if self.gan_type == 'wgan-gp':
            gp = self._calculate_gradient_penalty(real_images, fake_images)
            d_loss = d_loss_real + d_loss_fake + self.lambda_gp * gp
        else:
            d_loss = d_loss_real + d_loss_fake
            
        d_loss.backward()
        self.optimizer_D.step()
        
        # =====================
        # Train Generator
        # =====================
        self.optimizer_G.zero_grad()
        
        # Generate fake images with labels
        z = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
        gen_labels = torch.randint(0, self.generator.num_classes, (batch_size,), device=self.device)
        fake_images = self.generator(z, gen_labels)
        
        if self.gan_type == 'wgan-gp':
            g_loss = -torch.mean(self.discriminator.discriminate(fake_images, gen_labels))
        else:
            g_output = self.discriminator(fake_images, gen_labels)
            g_loss = self.criterion(g_output, real_targets)
            
        g_loss.backward()
        self.optimizer_G.step()
        
        # Calculate discriminator accuracy
        with torch.no_grad():
            if self.gan_type == 'wgan-gp':
                d_real_acc = (d_real > 0).float().mean()
                d_fake_acc = (d_fake < 0).float().mean()
            else:
                d_real_acc = (d_real > 0.5).float().mean()
                d_fake_acc = (d_fake < 0.5).float().mean()
        
        # Record history
        self.history['d_loss'].append(d_loss.item())
        self.history['g_loss'].append(g_loss.item())
        self.history['d_real_acc'].append(d_real_acc.item())
        self.history['d_fake_acc'].append(d_fake_acc.item())
        if self.gan_type == 'wgan-gp':
            self.history['gp'].append(gp.item())
            
        return {
            'd_loss': d_loss.item(),
            'g_loss': g_loss.item(),
            'd_real_acc': d_real_acc.item(),
            'd_fake_acc': d_fake_acc.item(),
            'gp': gp.item() if self.gan_type == 'wgan-gp' else 0
        }
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Train for one epoch with class labels.
        """
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = {
            'd_loss': 0.0,
            'g_loss': 0.0,
            'd_real_acc': 0.0,
            'd_fake_acc': 0.0,
            'gp': 0.0
        }
        
        progress_bar = tqdm(
            train_loader,
            desc=f'Epoch {epoch}',
            disable=not verbose
        )
        
        for batch_idx, (real_images, real_labels) in enumerate(progress_bar):
            batch_size = real_images.size(0)
            real_images = real_images.to(self.device)
            
            losses = self.train_step(real_images, real_labels, batch_size)
            
            for key in epoch_losses:
                epoch_losses[key] += losses[key]
                
            progress_bar.set_postfix({
                'D_loss': f"{losses['d_loss']:.4f}",
                'G_loss': f"{losses['g_loss']:.4f}"
            })
        
        num_batches = len(train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
            
        return epoch_losses


if __name__ == "__main__":
    # Quick test of GAN trainer
    import os
    os.makedirs('./test_checkpoints', exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create networks
    generator = Generator(latent_dim=100, image_size=28)
    discriminator = Discriminator(image_size=28)
    
    # Create trainer
    trainer = GANTrainer(
        generator=generator,
        discriminator=discriminator,
        device=device,
        gan_type='vanilla'
    )
    
    # Create dummy data loader
    from data_loader import get_mnist_loaders
    train_loader, _ = get_mnist_loaders(batch_size=64, download=True)
    
    # Train for one epoch
    history = trainer.train_epoch(train_loader, epoch=1, verbose=True)
    
    print(f"\nEpoch completed!")
    print(f"D Loss: {history['d_loss']:.4f}")
    print(f"G Loss: {history['g_loss']:.4f}")
    print(f"D Real Acc: {history['d_real_acc']:.4f}")
    print(f"D Fake Acc: {history['d_fake_acc']:.4f}")
