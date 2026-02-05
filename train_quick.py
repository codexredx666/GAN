"""Quick training script for Flask deployment"""
import sys
import os

print('='*60)
print('Quick Training for Flask Deployment')
print('='*60)

from data_loader import get_mnist_loaders
from generator import ConditionalGenerator
from discriminator import ConditionalDiscriminator
from classifier import MNISTClassifier
from gan_trainer import ConditionalGANTrainer
from classifier_trainer import ClassifierTrainer
import torch

# Setup
device = torch.device('cpu')
os.makedirs('checkpoints', exist_ok=True)

# Load data
train_loader, test_loader = get_mnist_loaders(batch_size=64, download=False, train_fraction=0.02)
print(f'Training batches: {len(train_loader)}')

# Create models
generator = ConditionalGenerator(latent_dim=100, num_classes=10)
discriminator = ConditionalDiscriminator(image_size=28, num_classes=10)
classifier = MNISTClassifier()

# GAN Trainer
gan_trainer = ConditionalGANTrainer(
    generator, discriminator, device,
    lr_g=0.0002, lr_d=0.0002, gan_type='vanilla'
)

# Train GAN
print('\nTraining GAN (10 epochs)...')
for epoch in range(1, 11):
    history = gan_trainer.train_epoch(train_loader, epoch=epoch, verbose=True)
    print(f'  Epoch {epoch}: D={history["d_loss"]:.4f}, G={history["g_loss"]:.4f}')

# Save
gan_trainer.save_generator('checkpoints/best_generator.pth')
gan_trainer.save_discriminator('checkpoints/best_discriminator.pth')
print('\nGAN models saved!')

# Classifier Trainer
cls_trainer = ClassifierTrainer(classifier, device, lr=0.001)

# Train classifier
print('\nTraining Classifier (5 epochs)...')
for epoch in range(1, 6):
    history = cls_trainer.train_epoch(train_loader, epoch=epoch, verbose=True)
    print(f'  Epoch {epoch}: loss={history["loss"]:.4f}, acc={history["accuracy"]:.4f}')

# Save
cls_trainer.save_model('checkpoints/best_classifier.pth')
print saved!')

print('('\nClassifier model='*60)
print('Training Complete!')
print('Restart Flask app to use trained models.')
print('='*60)
