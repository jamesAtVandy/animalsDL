"""
Inference module for Dog Classifier (Tory or Not)

Provides functions to load the model and make predictions on images.
"""
import os
import io
import base64
import torch
from PIL import Image
from torchvision import transforms

# Import model
from ml.dog_classifier import DogClassifier, CLASS_NAMES

# Paths
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'dog_model.pt')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Image preprocessing (same as validation transform)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Global model instance (loaded once)
_model = None


def load_model():
    """Load the trained model (singleton pattern)"""
    global _model
    
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please train the model first.")
        
        _model = DogClassifier(num_classes=2)
        _model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        _model.to(DEVICE)
        _model.eval()
        print(f"Model loaded from {MODEL_PATH}")
    
    return _model


def predict_from_path(image_path: str) -> dict:
    """Make a prediction from an image file path"""
    image = Image.open(image_path).convert('RGB')
    return _predict(image)


def predict_from_base64(base64_string: str) -> dict:
    """Make a prediction from a base64 encoded image"""
    # Handle data URL format (e.g., "data:image/jpeg;base64,...")
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    image_data = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_data)).convert('RGB')
    return _predict(image)


def _predict(image: Image.Image) -> dict:
    """Internal prediction function"""
    model = load_model()
    
    # Preprocess image
    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = probabilities.max(1)
    
    predicted_class = CLASS_NAMES[predicted_idx.item()]
    confidence_score = confidence.item()
    
    # Determine if it's Tory
    is_tory = predicted_class == 'tory'
    
    return {
        'prediction': 'Tory' if is_tory else 'Not Tory',
        'is_tory': is_tory,
        'confidence': round(confidence_score * 100, 2),
        'class_name': predicted_class
    }


if __name__ == "__main__":
    # Test inference
    import sys
    if len(sys.argv) > 1:
        result = predict_from_path(sys.argv[1])
        print(f"Prediction: {result['prediction']} ({result['confidence']}% confidence)")
    else:
        print("Usage: python inference.py <image_path>")
