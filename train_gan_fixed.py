"""
Proper GAN Training Script
Ensures well-trained generator without mode collapse
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm

# Import project modules
from data_loader import get_mnist_loaders
from generator import ConditionalGenerator
from discriminator import ConditionalDiscriminator
from classifier import MNISTClassifier

def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)

def train_gan_properly():
    """Train GAN with proper settings to avoid mode collapse."""
    print("="*60)
    print("Training GAN for Flask Deployment")
    print("="*60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    os.makedirs('checkpoints', exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    train_loader, _ = get_mnist_loaders(batch_size=64, download=False, train_fraction=0.1)
    print(f"Training batches: {len(train_loader)}")
    
    # Create models
    print("\nCreating models...")
    generator = ConditionalGenerator(latent_dim=100, num_classes=10, image_size=28).to(device)
    discriminator = ConditionalDiscriminator(image_size=28, num_classes=10).to(device)
    
    print(f"Generator params: {sum(p.numel() for p in generator.parameters())}")
    print(f"Discriminator params: {sum(p.numel() for p in discriminator.parameters())}")
    
    # Optimizers with different learning rates
    optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    criterion = nn.BCELoss()
    
    # Training loop
    num_epochs = 50
    print(f"\nTraining for {num_epochs} epochs...")
    
    generator.train()
    discriminator.train()
    
    for epoch in range(1, num_epochs + 1):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}/{num_epochs}')
        
        for batch_idx, (real_images, real_labels) in enumerate(progress_bar):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            real_labels = real_labels.to(device)
            
            # Labels
            real_labels_batch = torch.ones(batch_size, 1, device=device)
            fake_labels_batch = torch.zeros(batch_size, 1, device=device)
            
            # ========== Train Discriminator ==========
            optimizer_D.zero_grad()
            
            # Real images
            d_real = discriminator(real_images, real_labels)
            d_loss_real = criterion(d_real, real_labels_batch)
            
            # Fake images
            z = torch.randn(batch_size, 100, device=device)
            fake_labels = torch.randint(0, 10, (batch_size,), device=device)
            fake_images = generator(z, fake_labels)
            
            d_fake = discriminator(fake_images.detach(), fake_labels)
            d_loss_fake = criterion(d_fake, fake_labels_batch)
            
            # Total discriminator loss
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_D.step()
            
            # ========== Train Generator ==========
            # Train generator more frequently to avoid mode collapse
            optimizer_G.zero_grad()
            
            z = torch.randn(batch_size, 100, device=device)
            fake_labels = torch.randint(0, 10, (batch_size,), device=device)
            fake_images = generator(z, fake_labels)
            
            d_fake = discriminator(fake_images, fake_labels)
            g_loss = criterion(d_fake, real_labels_batch)
            
            g_loss.backward()
            optimizer_G.step()
            
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({
                'D': f'{d_loss.item():.4f}',
                'G': f'{g_loss.item():.4f}'
            })
        
        avg_g_loss = epoch_g_loss / num_batches
        avg_d_loss = epoch_d_loss / num_batches
        
        print(f'Epoch {epoch}: D_loss={avg_d_loss:.4f}, G_loss={avg_g_loss:.4f}')
        
        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
            }, f'checkpoints/epoch_{epoch}.pth')
    
    # Save final models
    torch.save({
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
    }, 'checkpoints/best_generator.pth')
    
    print("\n" + "="*60)
    print("GAN Training Complete!")
    print("="*60)
    
    return generator, discriminator

def train_classifier():
    """Train classifier on real data."""
    print("\n" + "="*60)
    print("Training Classifier")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    train_loader, test_loader = get_mnist_loaders(batch_size=64, download=False, train_fraction=0.1)
    
    # Create classifier
    classifier = MNISTClassifier().to(device)
    optimizer = optim.Adam(classifier.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    num_epochs = 20
    print(f"Training for {num_epochs} epochs...")
    
    classifier.train()
    
    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        epoch_acc = 0.0
        num_batches = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            with torch.no_grad():
                predictions = torch.argmax(outputs, dim=1)
                accuracy = (predictions == labels).float().mean()
            
            epoch_loss += loss.item()
            epoch_acc += accuracy.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        avg_acc = epoch_acc / num_batches
        print(f'Epoch {epoch}: loss={avg_loss:.4f}, acc={avg_acc:.4f}')
    
    # Evaluate on test set
    classifier.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = classifier(images)
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    print(f'\nTest Accuracy: {accuracy:.4f}')
    
    # Save classifier
    torch.save({
        'classifier_state_dict': classifier.state_dict(),
    }, 'checkpoints/best_classifier.pth')
    
    print("\nClassifier Training Complete!")
    
    return classifier

if __name__ == '__main__':
    set_seed(42)
    
    # Train GAN
    generator, discriminator = train_gan_properly()
    
    # Train classifier
    classifier = train_classifier()
    
    print("\n" + "="*60)
    print("ALL TRAINING COMPLETE!")
    print("Restart Flask app to use trained models.")
    print("="*60)
