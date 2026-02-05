"""
Quick test script to validate the MNIST GAN project.
"""
import sys
print("="*60, file=sys.stderr)
print("MNIST GAN Project - Validation Test", file=sys.stderr)
print("="*60, file=sys.stderr)

# Test 1: Imports
print("[1/5] Testing imports...", file=sys.stderr)
from data_loader import get_mnist_loaders
from generator import Generator, ConditionalGenerator
from discriminator import Discriminator, ConditionalDiscriminator
from classifier import MNISTClassifier, DeepMNISTClassifier
from gan_trainer import GANTrainer
from classifier_trainer import ClassifierTrainer
from metrics import ClassifierMetrics
import torch
import numpy as np
print("    ✓ All imports successful", file=sys.stderr)

# Test 2: Data Loading
print("[2/5] Testing data loader...", file=sys.stderr)
train_loader, test_loader = get_mnist_loaders(batch_size=32, download=False, train_fraction=0.01)
batch = next(iter(train_loader))
print(f"    ✓ Data loaded: images {batch[0].shape}, labels {batch[1].shape}", file=sys.stderr)

# Test 3: Network Creation
print("[3/5] Testing networks...", file=sys.stderr)
device = torch.device("cpu")

gen = ConditionalGenerator(latent_dim=100, num_classes=10, image_size=28)
disc = ConditionalDiscriminator(image_size=28, num_classes=10)
cls = MNISTClassifier()

print(f"    ✓ Generator: {sum(p.numel() for p in gen.parameters())} params", file=sys.stderr)
print(f"    ✓ Discriminator: {sum(p.numel() for p in disc.parameters())} params", file=sys.stderr)
print(f"    ✓ Classifier: {sum(p.numel() for p in cls.parameters())} params", file=sys.stderr)

# Test 4: Forward Passes
print("[4/5] Testing forward passes...", file=sys.stderr)
z = torch.randn(4, 100)
labels = torch.randint(0, 10, (4,))
fake = gen(z, labels)
out = disc(fake, labels)
cls_out = cls(fake)
print(f"    ✓ Generator output: {fake.shape}", file=sys.stderr)
print(f"    ✓ Discriminator output: {out.shape}", file=sys.stderr)
print(f"    ✓ Classifier output: {cls_out.shape}", file=sys.stderr)

# Test 5: Metrics
print("[5/5] Testing metrics...", file=sys.stderr)
metrics = ClassifierMetrics(num_classes=10)
preds = np.random.randint(0, 10, 100)
labels_test = np.random.randint(0, 10, 100)
acc = metrics.calculate_accuracy(preds, labels_test)
print(f"    ✓ Metrics working (accuracy: {acc:.2%})", file=sys.stderr)

print("="*60, file=sys.stderr)
print("ALL TESTS PASSED - Project is ready!", file=sys.stderr)
print("="*60, file=sys.stderr)
print("\nTo train the model:", file=sys.stderr)
print("  python main.py", file=sys.stderr)
print("="*60, file=sys.stderr)
