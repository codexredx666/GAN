"""
Quick Training Test - GAN + Classifier
"""
import sys
import os

print('='*60)
print('Running Quick Training Test (3 epochs each)')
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
os.makedirs('./checkpoints_test', exist_ok=True)

# Load data (small subset for speed)
train_loader, test_loader = get_mnist_loaders(batch_size=64, download=False, train_fraction=0.05)

print(f'Training batches: {len(train_loader)}')
print(f'Test batches: {len(test_loader)}')

# Create models
generator = ConditionalGenerator(latent_dim=100, num_classes=10)
discriminator = ConditionalDiscriminator(image_size=28, num_classes=10)
classifier = MNISTClassifier()

# GAN Trainer
gan_trainer = ConditionalGANTrainer(
    generator, discriminator, device,
    lr_g=0.0002, lr_d=0.0002, gan_type='vanilla'
)

# Train GAN for 3 epochs
print('\nTraining GAN (3 epochs)...')
for epoch in range(1, 4):
    history = gan_trainer.train_epoch(train_loader, epoch=epoch, verbose=False)
    print(f'  Epoch {epoch}: D_loss={history["d_loss"]:.4f}, G_loss={history["g_loss"]:.4f}')

# Save generator
gan_trainer.save_generator('./checkpoints_test/generator.pth')

# Classifier Trainer
cls_trainer = ClassifierTrainer(classifier, device, lr=0.001)

# Train classifier for 3 epochs
print('\nTraining Classifier (3 epochs)...')
for epoch in range(1, 4):
    history = cls_trainer.train_epoch(train_loader, epoch=epoch, verbose=False)
    print(f'  Epoch {epoch}: loss={history["loss"]:.4f}, acc={history["accuracy"]:.4f}')

# Save classifier
cls_trainer.save_model('./checkpoints_test/classifier.pth')

# Evaluate
print('\nEvaluating on test set...')
results = cls_trainer.evaluate(test_loader)
print(f'Test Accuracy: {results["accuracy"]:.4f}')
print(f'Test Loss: {results["loss"]:.4f}')

print('\n' + '='*60)
print('Training Test Complete!')
print('='*60)
