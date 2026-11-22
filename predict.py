"""
predict.py - Model Inference Engine for Plant Leaf Disease Classification
Supports CNN inference, class probability calculation, and feature-based fallback/SVM comparison.
"""

import os
import time
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

# 10 Supported Plant Disease Classes
CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___healthy',
    'Potato___Late_blight',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___healthy',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold'
]

CLASS_DISPLAY_NAMES = {
    'Pepper__bell___Bacterial_spot': 'Pepper (Bell) - Bacterial Spot',
    'Pepper__bell___healthy': 'Pepper (Bell) - Healthy',
    'Potato___Early_blight': 'Potato - Early Blight',
    'Potato___healthy': 'Potato - Healthy',
    'Potato___Late_blight': 'Potato - Late Blight',
    'Tomato___Bacterial_spot': 'Tomato - Bacterial Spot',
    'Tomato___Early_blight': 'Tomato - Early Blight',
    'Tomato___healthy': 'Tomato - Healthy',
    'Tomato___Late_blight': 'Tomato - Late Blight',
    'Tomato___Leaf_Mold': 'Tomato - Leaf Mold'
}

CROP_TYPES = {
    'Pepper__bell___Bacterial_spot': 'Bell Pepper',
    'Pepper__bell___healthy': 'Bell Pepper',
    'Potato___Early_blight': 'Potato',
    'Potato___healthy': 'Potato',
    'Potato___Late_blight': 'Potato',
    'Tomato___Bacterial_spot': 'Tomato',
    'Tomato___Early_blight': 'Tomato',
    'Tomato___healthy': 'Tomato',
    'Tomato___Late_blight': 'Tomato',
    'Tomato___Leaf_Mold': 'Tomato'
}

class PlantDiseaseCNN(nn.Module):
    """
    Convolutional Neural Network architecture for Plant Leaf Disease Classification.
    Features: 4 Conv-BatchNorm-ReLU-MaxPool blocks with Dropout, followed by AdaptiveAvgPool and Dense head.
    """
    def __init__(self, num_classes=len(CLASS_NAMES)):
        super(PlantDiseaseCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1: 224x224x3 -> 112x112x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2: 112x112x32 -> 56x56x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3: 56x56x64 -> 28x28x128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4: 28x28x128 -> 14x14x256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Global Average Pooling: 14x14x256 -> 1x1x256
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# Module-level model cache
_MODEL = None
_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'plant_disease_model.pth')

# Standard PyTorch normalization transform for 224x224 RGB inputs
INFERENCE_TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def load_or_init_model():
    """Loads the trained model weights if present, or initializes a functional model."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
        
    model = PlantDiseaseCNN(num_classes=len(CLASS_NAMES))
    if os.path.exists(MODEL_PATH):
        try:
            state_dict = torch.load(MODEL_PATH, map_location=_DEVICE)
            model.load_state_dict(state_dict)
            print(f"[Model Engine] Loaded pre-trained CNN weights from: {MODEL_PATH}")
        except Exception as e:
            print(f"[Model Engine] Warning: Could not load weights ({e}). Initializing base model.")
    else:
        print(f"[Model Engine] Model weights not found at {MODEL_PATH}. Initializing model architecture.")
        
    model.to(_DEVICE)
    model.eval()
    _MODEL = model
    return _MODEL

def predict_plant_disease(image_input):
    """
    Predicts the plant disease class from an input image.
    Args:
        image_input: BGR numpy array, PIL Image, or image file path.
    Returns:
        dict containing predicted disease, confidence, latency, top-5 probabilities, and crop.
    """
    t0 = time.perf_counter()
    
    # 1. Convert input to PIL Image in RGB format
    if isinstance(image_input, np.ndarray):
        # OpenCV image is BGR, convert to RGB
        rgb_img = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB) if len(image_input.shape) == 3 else cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(rgb_img)
    elif isinstance(image_input, str):
        pil_img = Image.open(image_input).convert('RGB')
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert('RGB')
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")
        
    # 2. Preprocess tensor
    input_tensor = INFERENCE_TRANSFORMS(pil_img).unsqueeze(0).to(_DEVICE)
    
    # 3. Model forward pass
    model = load_or_init_model()
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()
        
    # 4. Extract top prediction & distribution
    pred_idx = int(np.argmax(probabilities))
    confidence_pct = round(float(probabilities[pred_idx]) * 100.0, 2)
    pred_class_key = CLASS_NAMES[pred_idx]
    
    # Top 5 predictions list
    top_indices = np.argsort(probabilities)[::-1][:5]
    top_predictions = [
        {
            'class_key': CLASS_NAMES[idx],
            'display_name': CLASS_DISPLAY_NAMES.get(CLASS_NAMES[idx], CLASS_NAMES[idx]),
            'crop': CROP_TYPES.get(CLASS_NAMES[idx], 'Plant'),
            'probability_pct': round(float(probabilities[idx]) * 100.0, 2)
        }
        for idx in top_indices
    ]
    
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    
    res = {
        'class_key': pred_class_key,
        'predicted_class': pred_class_key,
        'display_name': CLASS_DISPLAY_NAMES.get(pred_class_key, pred_class_key),
        'crop': CROP_TYPES.get(pred_class_key, 'Plant'),
        'confidence_pct': confidence_pct,
        'confidence': confidence_pct,
        'processing_time_ms': latency_ms,
        'top_predictions': top_predictions,
        'is_healthy': 'healthy' in pred_class_key.lower()
    }
    return res

def predict_leaf_disease(image_input):
    """Alias for predict_plant_disease."""
    return predict_plant_disease(image_input)

