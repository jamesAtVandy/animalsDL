"""
Dog Classifier Model using Transfer Learning (ResNet18)

Binary classification: Tory (the dog) vs Not Tory
"""
import torch
import torch.nn as nn
from torchvision import models

class DogClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Load pretrained ResNet18
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        # Replace the final fully connected layer
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)
    
    def freeze_backbone(self):
        """Freeze all layers except the final classifier"""
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.fc.parameters():
            param.requires_grad = True
    
    def unfreeze_all(self):
        """Unfreeze all layers for fine-tuning"""
        for param in self.model.parameters():
            param.requires_grad = True


def get_model(pretrained_path=None, device='cpu'):
    """Load model, optionally from a saved state"""
    model = DogClassifier(num_classes=2)
    
    if pretrained_path:
        model.load_state_dict(torch.load(pretrained_path, map_location=device))
    
    return model.to(device)


# Class labels
CLASS_NAMES = ['not_tory', 'tory']
