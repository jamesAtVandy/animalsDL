"""
Training script for the Dog Classifier (Tory or Not)

Uses transfer learning with ResNet18 and data augmentation.
"""
import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from dog_classifier import DogClassifier, CLASS_NAMES

# Configuration
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), 'dog_model.pt')
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.001
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Data transforms with augmentation for training
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Validation/test transform (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def train():
    print(f"Using device: {DEVICE}")
    print(f"Data directory: {DATA_DIR}")
    
    # Check data directories
    tory_dir = os.path.join(DATA_DIR, 'tory')
    other_dir = os.path.join(DATA_DIR, 'other')
    
    if not os.path.exists(tory_dir) or not os.path.exists(other_dir):
        print("ERROR: Please create data/tory and data/other directories with images")
        return
    
    tory_count = len([f for f in os.listdir(tory_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    other_count = len([f for f in os.listdir(other_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    print(f"Found {tory_count} Tory images and {other_count} other images")
    
    if tory_count == 0 or other_count == 0:
        print("ERROR: Need images in both tory and other directories")
        return
    
    # Load datasets - ImageFolder expects subfolders as class names
    # Structure: data/not_tory/*, data/tory/*
    # We need to rename 'other' to 'not_tory' for proper ordering
    dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
    
    # Print class mapping
    print(f"Class to index mapping: {dataset.class_to_idx}")
    
    # Split into train and validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    # Initialize model
    model = DogClassifier(num_classes=2).to(DEVICE)
    
    # Freeze backbone initially for faster training
    model.freeze_backbone()
    
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    
    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total if val_total > 0 else 0
        
        print(f"Epoch {epoch+1}/{EPOCHS}: Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        # Unfreeze all layers after epoch 5 for fine-tuning
        if epoch == 4:
            print("Unfreezing all layers for fine-tuning...")
            model.unfreeze_all()
            optimizer = Adam(model.parameters(), lr=LEARNING_RATE * 0.1)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> Saved best model with {val_acc:.2f}% validation accuracy")
    
    print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()
