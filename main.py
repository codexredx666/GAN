"""
Main Training Script
====================
This is the main entry point for training the GAN-based MNIST classifier.
It coordinates the complete training pipeline including:
1. GAN training (generator and discriminator)
2. Classifier training (with optional GAN augmentation)
3. Evaluation and visualization
"""

import torch
import torch.nn as nn
import argparse
import os
import random
import numpy as np
from datetime import datetime
from typing import Optional, Dict

# Import project modules
from data_loader import get_mnist_loaders
from generator import Generator, ConditionalGenerator
from discriminator import Discriminator, ConditionalDiscriminator
from classifier import MNISTClassifier, DeepMNISTClassifier
from gan_trainer import GANTrainer, ConditionalGANTrainer
from classifier_trainer import ClassifierTrainer
from metrics import (
    ClassifierMetrics,
    GANMetrics,
    TrainingVisualizer
)


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='GAN-based MNIST Classifier')
    
    # Training settings
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        choices=['cuda', 'cpu'], help='Device to train on')
    parser.add_argument('--save-dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    
    # Data settings
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--num-workers', type=int, default=2, help='Number of data loading workers')
    parser.add_argument('--train-fraction', type=float, default=1.0,
                        help='Fraction of training data to use')
    
    # GAN settings
    parser.add_argument('--gan-type', type=str, default='vanilla',
                        choices=['vanilla', 'lsgan', 'wgan-gp'],
                        help='Type of GAN loss')
    parser.add_argument('--latent-dim', type=int, default=100, help='Latent noise dimension')
    parser.add_argument('--lr-g', type=float, default=0.0002, help='Generator learning rate')
    parser.add_argument('--lr-d', type=float, default=0.0002, help='Discriminator learning rate')
    parser.add_argument('--num-epochs-gan', type=int, default=100, help='Number of GAN training epochs')
    parser.add_argument('--gan-save-interval', type=int, default=10,
                        help='Save GAN checkpoint every N epochs')
    
    # Classifier settings
    parser.add_argument('--classifier-type', type=str, default='standard',
                        choices=['standard', 'deep'],
                        help='Type of classifier')
    parser.add_argument('--lr-cls', type=float, default=0.001, help='Classifier learning rate')
    parser.add_argument('--num-epochs-cls', type=int, default=30,
                        help='Number of classifier training epochs')
    parser.add_argument('--use-augmentation', action='store_true',
                        help='Use GAN-generated augmented data for classifier training')
    parser.add_argument('--augment-ratio', type=float, default=0.5,
                        help='Ratio of augmented to real data in batches')
    
    # Evaluation settings
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Only run evaluation, skip training')
    parser.add_argument('--generate-samples', action='store_true',
                        help='Generate and visualize samples after training')
    
    return parser.parse_args()


class GANTrainerPipeline:
    """
    Complete pipeline for GAN-based classifier training.
    """
    
    def __init__(self, args: argparse.Namespace):
        """
        Initialize the training pipeline.
        
        Args:
            args: Command line arguments
        """
        self.args = args
        self.device = torch.device(args.device)
        
        # Set random seed
        set_seed(args.seed)
        
        # Create save directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.save_dir = os.path.join(args.save_dir, f'mnist_gan_{timestamp}')
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Initialize components
        self.generator = None
        self.discriminator = None
        self.classifier = None
        self.gan_trainer = None
        self.classifier_trainer = None
        
    def setup_gan(self):
        """Setup generator and discriminator."""
        print("Setting up GAN...")
        
        # Create conditional GAN components
        self.generator = ConditionalGenerator(
            latent_dim=self.args.latent_dim,
            num_classes=10,
            image_size=28
        ).to(self.device)
        
        self.discriminator = ConditionalDiscriminator(
            image_size=28,
            num_classes=10
        ).to(self.device)
        
        print(f"Generator parameters: {sum(p.numel() for p in self.generator.parameters())}")
        print(f"Discriminator parameters: {sum(p.numel() for p in self.discriminator.parameters())}")
        
    def setup_classifier(self):
        """Setup classifier."""
        print("Setting up Classifier...")
        
        if self.args.classifier_type == 'deep':
            self.classifier = DeepMNISTClassifier(num_classes=10).to(self.device)
        else:
            self.classifier = MNISTClassifier(num_classes=10).to(self.device)
            
        print(f"Classifier parameters: {sum(p.numel() for p in self.classifier.parameters())}")
        
    def train_gan(self, train_loader) -> Dict:
        """
        Train the GAN.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Training history dictionary
        """
        print("\n" + "="*50)
        print("Training GAN...")
        print("="*50)
        
        # Create GAN trainer
        self.gan_trainer = ConditionalGANTrainer(
            generator=self.generator,
            discriminator=self.discriminator,
            device=self.device,
            lr_g=self.args.lr_g,
            lr_d=self.args.lr_d,
            gan_type=self.args.gan_type
        )
        
        # Train GAN
        history = self.gan_trainer.train(
            train_loader=train_loader,
            num_epochs=self.args.num_epochs_gan,
            save_path=self.save_dir,
            save_interval=self.args.gan_save_interval,
            verbose=True
        )
        
        # Save final models
        self.gan_trainer.save_generator(f"{self.save_dir}/final_generator.pth")
        self.gan_trainer.save_discriminator(f"{self.save_dir}/final_discriminator.pth")
        
        # Plot training curves
        TrainingVisualizer.plot_training_history(
            history,
            save_path=f"{self.save_dir}/gan_training_history.png"
        )
        
        return history
        
    def train_classifier(self, train_loader, val_loader=None) -> Dict:
        """
        Train the classifier.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            
        Returns:
            Training history dictionary
        """
        print("\n" + "="*50)
        print("Training Classifier...")
        print("="*50)
        
        # Create classifier trainer
        self.classifier_trainer = ClassifierTrainer(
            classifier=self.classifier,
            device=self.device,
            lr=self.args.lr_cls,
            num_classes=10
        )
        
        # Train with or without augmentation
        if self.args.use_augmentation:
            history = self.classifier_trainer.train_with_augmentation(
                train_loader=train_loader,
                generator=self.generator,
                val_loader=val_loader,
                num_epochs=self.args.num_epochs_cls,
                augment_ratio=self.args.augment_ratio,
                save_path=self.save_dir,
                verbose=True
            )
        else:
            history = self.classifier_trainer.train(
                train_loader=train_loader,
                val_loader=val_loader,
                num_epochs=self.args.num_epochs_cls,
                save_path=self.save_dir,
                verbose=True
            )
            
        # Save final classifier
        self.classifier_trainer.save_model(f"{self.save_dir}/final_classifier.pth")
        
        # Plot training curves
        TrainingVisualizer.plot_training_history(
            history,
            save_path=f"{self.save_dir}/classifier_training_history.png"
        )
        
        return history
        
    def evaluate(self, test_loader) -> Dict:
        """
        Evaluate the trained models.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Evaluation metrics dictionary
        """
        print("\n" + "="*50)
        print("Evaluation...")
        print("="*50)
        
        # Evaluate classifier
        metrics = ClassifierMetrics(num_classes=10)
        results = self.classifier_trainer.evaluate(test_loader)
        
        print(f"\nClassifier Results:")
        print(f"  Test Loss: {results['loss']:.4f}")
        print(f"  Test Accuracy: {results['accuracy']:.4f}")
        
        # Calculate detailed metrics
        all_metrics = metrics.calculate_all_metrics(
            results['predictions'],
            results['labels']
        )
        
        print(f"  Precision: {all_metrics['precision']:.4f}")
        print(f"  Recall: {all_metrics['recall']:.4f}")
        print(f"  F1 Score: {all_metrics['f1_score']:.4f}")
        
        # Plot confusion matrix
        metrics.plot_confusion_matrix(
            results['predictions'],
            results['labels'],
            save_path=f"{self.save_dir}/confusion_matrix.png"
        )
        
        # Evaluate GAN quality
        gan_metrics = GANMetrics()
        
        # Generate samples for evaluation
        self.generator.eval()
        with torch.no_grad():
            z = torch.randn(1000, self.generator.latent_dim, device=self.device)
            fake_images = self.generator(z)
            
        # Get real images for comparison
        real_iter = iter(test_loader)
        real_images, _ = next(real_iter)
        
        # Calculate FID
        fid = gan_metrics.calculate_frechet_inception_distance(
            real_images[:100],
            fake_images[:100],
            self.device
        )
        print(f"\nGAN Quality Metrics:")
        print(f"  FID Score: {fid:.4f}")
        
        # Calculate sample quality
        quality = gan_metrics.generate_samples_quality_check(
            self.generator,
            self.device,
            num_samples=1000
        )
        print(f"  Unique Classes Generated: {quality['num_unique_classes']}/10")
        print(f"  Class Coverage: {quality['coverage']*100:.1f}%")
        
        return {
            'classifier_metrics': all_metrics,
            'gan_metrics': {
                'fid': fid,
                'quality': quality
            }
        }
        
    def visualize_samples(self, train_loader):
        """
        Visualize generated samples.
        
        Args:
            train_loader: Training data loader for real samples
        """
        print("\n" + "="*50)
        print("Generating Visualizations...")
        print("="*50)
        
        # Get real images
        real_iter = iter(train_loader)
        real_images, _ = next(real_iter)
        
        # Plot generated samples
        TrainingVisualizer.plot_generated_samples(
            self.generator,
            self.device,
            num_samples=64,
            save_path=f"{self.save_dir}/generated_samples.png"
        )
        
        # Plot real vs generated
        TrainingVisualizer.plot_real_vs_generated(
            real_images,
            self.generator,
            self.device,
            num_samples=16,
            save_path=f"{self.save_dir}/real_vs_generated.png"
        )
        
        print(f"Saved visualizations to {self.save_dir}")
        
    def run(self):
        """Run the complete training pipeline."""
        print("="*50)
        print("GAN-based MNIST Classifier Training")
        print("="*50)
        print(f"Device: {self.device}")
        print(f"Save directory: {self.save_dir}")
        
        # Load data
        print("\nLoading MNIST dataset...")
        train_loader, test_loader = get_mnist_loaders(
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            download=True,
            train_fraction=self.args.train_fraction
        )
        
        # Setup components
        self.setup_gan()
        self.setup_classifier()
        
        if not self.args.evaluate_only:
            # Train GAN
            gan_history = self.train_gan(train_loader)
            
            # Train Classifier
            cls_history = self.train_classifier(train_loader, test_loader)
        else:
            # Load trained models
            self.load_models()
            
        # Evaluate
        results = self.evaluate(test_loader)
        
        # Visualize
        if self.args.generate_samples or not self.args.evaluate_only:
            self.visualize_samples(train_loader)
            
        print("\n" + "="*50)
        print("Training Complete!")
        print(f"Results saved to: {self.save_dir}")
        print("="*50)
        
        return results
        
    def load_models(self):
        """Load trained models from checkpoints."""
        print("Loading trained models...")
        
        # Load generator
        gen_path = f"{self.save_dir}/best_generator.pth"
        if os.path.exists(gen_path):
            self.gan_trainer = ConditionalGANTrainer(
                generator=self.generator,
                discriminator=self.discriminator,
                device=self.device,
                gan_type=self.args.gan_type
            )
            self.gan_trainer.load_checkpoint(gen_path)
            print("Loaded generator from checkpoint")
        
        # Load classifier
        cls_path = f"{self.save_dir}/best_classifier.pth"
        if os.path.exists(cls_path):
            self.classifier_trainer = ClassifierTrainer(
                classifier=self.classifier,
                device=self.device,
                num_classes=10
            )
            self.classifier_trainer.load_checkpoint(cls_path)
            print("Loaded classifier from checkpoint")


def main():
    """Main entry point."""
    args = parse_args()
    pipeline = GANTrainerPipeline(args)
    results = pipeline.run()
    return results


if __name__ == "__main__":
    main()
