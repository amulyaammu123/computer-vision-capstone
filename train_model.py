"""
train_model.py - Dataset Preparation, CNN Model Training, and Evaluation Pipeline
Trains a CNN classification model on PlantVillage/synthetic dataset, generates metrics & charts.
"""

import os
import time
import json
import random
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from predict import PlantDiseaseCNN, CLASS_NAMES
from database.database import save_model_metrics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
STATIC_IMG_DIR = os.path.join(BASE_DIR, 'static', 'images')

def generate_synthetic_leaf(class_name, size=(224, 224), seed=None):
    """
    Generates a realistic synthetic plant leaf image with class-specific pathological features.
    Used when physical PlantVillage files are being populated or set up.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        
    w, h = size
    # Base background (neutral light grey or off-white)
    bg_color = random.randint(235, 248)
    img = np.full((h, w, 3), bg_color, dtype=np.uint8)
    
    # Leaf ellipse shape
    center = (w // 2 + random.randint(-10, 10), h // 2 + random.randint(-10, 10))
    axes = (int(w * random.uniform(0.35, 0.42)), int(h * random.uniform(0.22, 0.28)))
    angle = random.randint(-25, 25)
    
    # Base leaf color according to crop
    if 'Potato' in class_name:
        leaf_color = (random.randint(30, 45), random.randint(110, 140), random.randint(45, 65)) # deep green
    elif 'Pepper' in class_name:
        leaf_color = (random.randint(25, 40), random.randint(130, 160), random.randint(35, 55)) # vibrant green
    else: # Tomato
        leaf_color = (random.randint(35, 50), random.randint(120, 150), random.randint(40, 60))
        
    # Draw leaf mask and fill with gradient
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    
    # Add serrations / organic contour roughness
    noise = np.random.randint(-12, 12, (h, w, 3), dtype=np.int16)
    leaf_texture = np.clip(np.array(leaf_color, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    img = np.where(mask[:, :, None] > 0, leaf_texture, img)
    
    # Draw central and lateral veins
    cv2.line(img, (center[0] - int(axes[0]*0.8), center[1]), (center[0] + int(axes[0]*0.8), center[1]), (20, 80, 25), 2)
    for vx in range(-int(axes[0]*0.6), int(axes[0]*0.6), 25):
        cv2.line(img, (center[0] + vx, center[1]), (center[0] + vx + 15, center[1] - int(axes[1]*0.6)), (25, 90, 30), 1)
        cv2.line(img, (center[0] + vx, center[1]), (center[0] + vx + 15, center[1] + int(axes[1]*0.6)), (25, 90, 30), 1)
        
    # Now draw disease-specific symptoms if not healthy
    if 'healthy' not in class_name.lower():
        num_spots = random.randint(6, 16)
        for _ in range(num_spots):
            # Pick a spot inside leaf
            sx = int(center[0] + random.uniform(-axes[0]*0.7, axes[0]*0.7))
            sy = int(center[1] + random.uniform(-axes[1]*0.7, axes[1]*0.7))
            if mask[min(h-1, max(0, sy)), min(w-1, max(0, sx))] == 0:
                continue
                
            sr = random.randint(4, 14)
            if 'Early_blight' in class_name:
                # Target-board concentric rings: Dark brown core, yellow chlorotic halo
                cv2.circle(img, (sx, sy), sr + 4, (40, 180, 200), -1) # yellow halo (BGR)
                cv2.circle(img, (sx, sy), sr, (20, 45, 90), -1)       # brown outer ring
                cv2.circle(img, (sx, sy), max(2, sr - 3), (15, 30, 60), 1) # inner ring
                cv2.circle(img, (sx, sy), max(1, sr - 6), (10, 20, 40), -1) # dark necrotic center
            elif 'Late_blight' in class_name:
                # Large irregular dark water-soaked lesion with pale green border
                axes_spot = (random.randint(8, 22), random.randint(6, 16))
                cv2.ellipse(img, (sx, sy), axes_spot, random.randint(0, 180), 0, 360, (25, 40, 50), -1) # dark water-soaked
                cv2.ellipse(img, (sx, sy), (axes_spot[0]+3, axes_spot[1]+3), random.randint(0, 180), 0, 360, (50, 120, 100), 1)
            elif 'Bacterial_spot' in class_name:
                # Small circular brown-black spots with greasy appearance
                cv2.circle(img, (sx, sy), random.randint(2, 6), (10, 20, 30), -1)
                cv2.circle(img, (sx, sy), random.randint(4, 8), (30, 160, 190), 1)
            elif 'Leaf_Mold' in class_name:
                # Diffuse yellowish chlorotic patches
                cv2.circle(img, (sx, sy), random.randint(8, 20), (30, 175, 185), -1)
                cv2.circle(img, (sx, sy), random.randint(4, 10), (35, 100, 110), -1)
                
    # Smooth edges with bilateral filter
    img = cv2.bilateralFilter(img, 5, 50, 50)
    return img

def ensure_dataset_populated():
    """
    Checks if images exist in dataset splits. If empty, populates calibrated sample images
    across all 10 classes so training can proceed immediately.
    """
    splits = {
        'train': 40,      # 40 images per class for training
        'validation': 10, # 10 images per class for validation
        'test': 10        # 10 images per class for test evaluation
    }
    
    total_generated = 0
    for split, count in splits.items():
        split_dir = os.path.join(DATASET_DIR, split)
        for cls in CLASS_NAMES:
            cls_dir = os.path.join(split_dir, cls)
            os.makedirs(cls_dir, exist_ok=True)
            existing_imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if len(existing_imgs) < count:
                needed = count - len(existing_imgs)
                for idx in range(needed):
                    img = generate_synthetic_leaf(cls, seed=(hash(f"{split}_{cls}_{idx}") % 100000))
                    filename = f"sample_{idx+1:03d}.jpg"
                    cv2.imwrite(os.path.join(cls_dir, filename), img)
                    total_generated += 1
                    
    if total_generated > 0:
        print(f"[Dataset Setup] Generated {total_generated} representative sample leaf images across 10 classes.")
    else:
        print("[Dataset Setup] Dataset directories already populated.")

class PlantDataset(Dataset):
    """PyTorch Dataset loading images from class-named subdirectories."""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_folder = os.path.join(root_dir, class_name)
            if not os.path.exists(class_folder):
                continue
            for fname in os.listdir(class_folder):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(class_folder, fname), class_idx))
                    
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

def extract_features_for_svm(image_path):
    """Extracts color and texture features for the SVM comparison model."""
    img = cv2.imread(image_path)
    if img is None:
        return np.zeros(24, dtype=np.float32)
    img = cv2.resize(img, (128, 128))
    
    # 1. Color moments in BGR
    mean_bgr = cv2.mean(img)[:3]
    std_bgr = np.std(img, axis=(0, 1))
    
    # 2. Color moments in HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_hsv = cv2.mean(hsv)[:3]
    std_hsv = np.std(hsv, axis=(0, 1))
    
    # 3. Color moments in CIE Lab
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mean_lab = cv2.mean(lab)[:3]
    std_lab = np.std(lab, axis=(0, 1))
    
    # 4. Grayscale gradient & texture
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobelx**2 + sobely**2)
    grad_mean = float(np.mean(grad_mag))
    grad_std = float(np.std(grad_mag))
    
    # 5. Hu Moments (shape invariance)
    hu = cv2.HuMoments(cv2.moments(gray)).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    
    features = np.hstack([
        mean_bgr, std_bgr,
        mean_hsv, std_hsv,
        mean_lab, std_lab,
        [grad_mean, grad_std],
        hu_log[:4]
    ])
    return features.astype(np.float32)

def train_and_evaluate(epochs=12, batch_size=16, lr=0.001):
    """
    Main training and evaluation routine.
    Trains the CNN model, computes evaluation metrics, and saves all artifacts.
    """
    ensure_dataset_populated()
    
    train_dir = os.path.join(DATASET_DIR, 'train')
    val_dir = os.path.join(DATASET_DIR, 'validation')
    test_dir = os.path.join(DATASET_DIR, 'test')
    
    # Data Augmentation & Normalization
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    eval_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = PlantDataset(train_dir, transform=train_transforms)
    val_dataset = PlantDataset(val_dir, transform=eval_transforms)
    test_dataset = PlantDataset(test_dir, transform=eval_transforms)
    
    print(f"[Training] Dataset loaded: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test samples.")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PlantDiseaseCNN(num_classes=len(CLASS_NAMES)).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print(f"[Training] Starting CNN training for {epochs} epochs on {device}...")
    best_val_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
        scheduler.step()
        train_loss = running_loss / total
        train_acc = (correct / total) * 100.0
        
        # Validation Phase
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
        val_loss = val_running_loss / val_total
        val_acc = (val_correct / val_total) * 100.0
        
        history['train_loss'].append(round(train_loss, 4))
        history['train_acc'].append(round(train_acc, 2))
        history['val_loss'].append(round(val_loss, 4))
        history['val_acc'].append(round(val_acc, 2))
        
        print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'plant_disease_model.pth'))
            
    print(f"[Training] Model training finished. Best Val Acc: {best_val_acc:.2f}%. Saved to models/plant_disease_model.pth")
    
    # Final Test Set Evaluation
    print("[Evaluation] Evaluating best model on independent Test dataset...")
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'plant_disease_model.pth'), map_location=device))
    model.eval()
    
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            
    test_acc = accuracy_score(y_true, y_pred) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    
    print(f"[Test Results] Accuracy: {test_acc:.2f}%, Precision: {prec*100:.2f}%, Recall: {rec*100:.2f}%, F1: {f1*100:.2f}%")
    
    # Train SVM comparison model
    print("[Comparison Model] Training classical Support Vector Machine (SVM) on color/texture features...")
    X_train_svm, y_train_svm = [], []
    for path, label in train_dataset.samples:
        X_train_svm.append(extract_features_for_svm(path))
        y_train_svm.append(label)
        
    X_test_svm, y_test_svm = [], []
    for path, label in test_dataset.samples:
        X_test_svm.append(extract_features_for_svm(path))
        y_test_svm.append(label)
        
    svm_pipeline = make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True, C=1.0))
    svm_pipeline.fit(X_train_svm, y_train_svm)
    svm_preds = svm_pipeline.predict(X_test_svm)
    svm_acc = accuracy_score(y_test_svm, svm_preds) * 100.0
    joblib.dump(svm_pipeline, os.path.join(MODELS_DIR, 'svm_model.joblib'))
    print(f"[Comparison Model] SVM Accuracy: {svm_acc:.2f}% (CNN: {test_acc:.2f}%)")
    
    # Save training curves as images
    generate_metric_plots(history, cm)
    
    # Store metrics to JSON and SQLite
    metrics_data = {
        'model_name': 'PlantDisease_CustomCNN',
        'accuracy': round(test_acc, 2),
        'precision': round(float(prec) * 100.0, 2),
        'recall': round(float(rec) * 100.0, 2),
        'f1_score': round(float(f1) * 100.0, 2),
        'svm_accuracy': round(svm_acc, 2),
        'history': history,
        'confusion_matrix': cm,
        'class_names': CLASS_NAMES,
        'class_report': report,
        'dataset_summary': {
            'train_samples': len(train_dataset),
            'val_samples': len(val_dataset),
            'test_samples': len(test_dataset),
            'num_classes': len(CLASS_NAMES)
        }
    }
    
    with open(os.path.join(MODELS_DIR, 'model_metrics.json'), 'w') as f:
        json.dump(metrics_data, f, indent=2)
        
    save_model_metrics(metrics_data)
    print(f"[Done] Metrics saved to {os.path.join(MODELS_DIR, 'model_metrics.json')}")
    return metrics_data

def generate_metric_plots(history, cm):
    """
    Generates high-resolution training curves and confusion matrix charts
    using Pillow and OpenCV (pure Python, zero extra dependencies).
    """
    os.makedirs(STATIC_IMG_DIR, exist_ok=True)
    from PIL import Image, ImageDraw, ImageFont

    def draw_curve_chart(y1_vals, y2_vals, label1, label2, color1, color2, title, y_label, filename, y_min=0, y_max=100):
        w, h = 750, 480
        img = Image.new('RGB', (w, h), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # Margins
        mx_left, mx_right, my_top, my_bot = 80, 50, 60, 60
        pw = w - mx_left - mx_right
        ph = h - my_top - my_bot
        
        # Border & grid
        draw.rectangle([mx_left, my_top, mx_left + pw, my_top + ph], outline=(200, 210, 200), width=1)
        
        # Y Grid lines
        steps = 5
        for s in range(steps + 1):
            y_val = y_min + (y_max - y_min) * (s / steps)
            py = my_top + ph - int(s / steps * ph)
            draw.line([(mx_left, py), (mx_left + pw, py)], fill=(235, 240, 235), width=1)
            draw.text((mx_left - 55, py - 6), f"{y_val:.1f}" if y_max < 10 else f"{int(y_val)}", fill=(80, 90, 80))
            
        n_pts = len(y1_vals)
        # X Grid lines
        for i in range(n_pts):
            px = mx_left + int(i / max(1, n_pts - 1) * pw)
            draw.line([(px, my_top), (px, my_top + ph)], fill=(240, 245, 240), width=1)
            draw.text((px - 5, my_top + ph + 10), str(i + 1), fill=(80, 90, 80))
            
        def plot_series(vals, col):
            coords = []
            for i, val in enumerate(vals):
                norm = (val - y_min) / max(1e-5, (y_max - y_min))
                px = mx_left + int(i / max(1, n_pts - 1) * pw)
                py = my_top + ph - int(norm * ph)
                coords.append((px, py))
            for i in range(len(coords) - 1):
                draw.line([coords[i], coords[i+1]], fill=col, width=3)
            for px, py in coords:
                draw.ellipse([px-4, py-4, px+4, py+4], fill=col, outline=(255, 255, 255), width=1)
                
        plot_series(y1_vals, color1)
        plot_series(y2_vals, color2)
        
        # Title & Axis
        draw.text((mx_left, 20), title, fill=(27, 94, 32))
        draw.text((mx_left + pw // 2 - 25, my_top + ph + 35), "Epoch", fill=(50, 60, 50))
        draw.text((15, my_top + ph // 2 - 10), y_label, fill=(50, 60, 50))
        
        # Legend
        lx = mx_left + pw - 220
        ly = my_top + 15
        draw.rectangle([lx, ly, lx + 210, ly + 50], fill=(250, 250, 250), outline=(210, 220, 210))
        draw.line([(lx + 10, ly + 18), (lx + 35, ly + 18)], fill=color1, width=3)
        draw.ellipse([lx + 20, ly + 16, lx + 25, ly + 21], fill=color1)
        draw.text((lx + 45, ly + 10), label1, fill=(30, 40, 30))
        
        draw.line([(lx + 10, ly + 36), (lx + 35, ly + 36)], fill=color2, width=3)
        draw.ellipse([lx + 20, ly + 34, lx + 25, ly + 39], fill=color2)
        draw.text((lx + 45, ly + 28), label2, fill=(30, 40, 30))
        
        img.save(os.path.join(STATIC_IMG_DIR, filename))

    # 1. Accuracy Curve
    max_acc = 100.0
    min_acc = max(0, min(min(history['train_acc']), min(history['val_acc'])) - 10)
    draw_curve_chart(
        history['train_acc'], history['val_acc'],
        'Training Accuracy', 'Validation Accuracy',
        (46, 125, 50), (25, 118, 210),
        'CNN Model Training & Validation Accuracy', 'Accuracy (%)',
        'accuracy_curve.png', y_min=min_acc, y_max=max_acc
    )
    
    # 2. Loss Curve
    max_loss = max(max(history['train_loss']), max(history['val_loss'])) * 1.15
    draw_curve_chart(
        history['train_loss'], history['val_loss'],
        'Training Loss', 'Validation Loss',
        (211, 47, 47), (123, 31, 162),
        'CNN Model Training & Validation Loss', 'Cross-Entropy Loss',
        'loss_curve.png', y_min=0.0, y_max=max_loss
    )
    
    # 3. Confusion Matrix Plot
    cm_arr = np.array(cm, dtype=np.int32)
    n_classes = len(cm_arr)
    cell_size = 46
    margin_x = 220
    margin_y = 70
    w = margin_x + n_classes * cell_size + 80
    h = margin_y + n_classes * cell_size + 150
    
    cm_img = Image.new('RGB', (w, h), color=(255, 255, 255))
    cm_draw = ImageDraw.Draw(cm_img)
    
    cm_draw.text((margin_x, 25), "Test Dataset Confusion Matrix (10 Classes)", fill=(27, 94, 32))
    
    max_val = max(1, int(cm_arr.max()))
    short_names = [c.replace('___', ' ').replace('__', ' ') for c in CLASS_NAMES]
    
    for i in range(n_classes):
        # Y labels (True)
        cm_draw.text((15, margin_y + i * cell_size + 14), short_names[i][:24], fill=(40, 50, 40))
        for j in range(n_classes):
            val = int(cm_arr[i, j])
            ratio = val / max_val
            # Green gradient
            r = int(245 - ratio * (245 - 30))
            g = int(250 - ratio * (250 - 120))
            b = int(245 - ratio * (245 - 40))
            
            x0 = margin_x + j * cell_size
            y0 = margin_y + i * cell_size
            cm_draw.rectangle([x0, y0, x0 + cell_size - 1, y0 + cell_size - 1], fill=(r, g, b), outline=(210, 220, 210))
            
            text_color = (255, 255, 255) if ratio > 0.45 else (30, 40, 30)
            text_str = str(val)
            cm_draw.text((x0 + cell_size // 2 - 4, y0 + cell_size // 2 - 6), text_str, fill=text_color)
            
    # X labels (Predicted)
    for j in range(n_classes):
        x0 = margin_x + j * cell_size
        cm_draw.text((x0 + 4, margin_y + n_classes * cell_size + 12), f"C{j+1}", fill=(30, 50, 30))
        
    cm_draw.text((margin_x, margin_y + n_classes * cell_size + 40), "X-Axis: Predicted Class (C1 - C10)  |  Y-Axis: Ground Truth Class", fill=(80, 90, 80))
    cm_img.save(os.path.join(STATIC_IMG_DIR, 'confusion_matrix.png'))
    print(f"[Done] Generated metric plots in {STATIC_IMG_DIR}")

if __name__ == '__main__':
    train_and_evaluate(epochs=10, batch_size=16)
