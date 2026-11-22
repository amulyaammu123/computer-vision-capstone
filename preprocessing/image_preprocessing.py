"""
image_preprocessing.py - OpenCV Leaf Preprocessing Module
Implements resizing, Gaussian blur, HSV conversion, thresholding, morphological filtering, and contour detection.
"""

import cv2
import numpy as np
import base64
import os

def read_image(image_input):
    """
    Reads an image from a file path, file-like object, or bytes.
    Returns: BGR numpy image array.
    """
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image file not found: {image_input}")
        img = cv2.imread(image_input)
        if img is None:
            raise ValueError(f"Could not decode image from file: {image_input}")
        return img
    elif isinstance(image_input, bytes):
        nparr = np.frombuffer(image_input, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image from byte buffer.")
        return img
    elif hasattr(image_input, 'read'):
        data = image_input.read()
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image from stream.")
        return img
    elif isinstance(image_input, np.ndarray):
        return image_input.copy()
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

def mat_to_base64(img_bgr, ext=".jpg"):
    """Encodes a BGR/Gray OpenCV image as a base64 Data URL for web display."""
    if img_bgr is None:
        return ""
    success, buffer = cv2.imencode(ext, img_bgr)
    if not success:
        return ""
    encoded = base64.b64encode(buffer).decode('utf-8')
    mime = "image/jpeg" if ext.lower() in [".jpg", ".jpeg"] else "image/png"
    return f"data:{mime};base64,{encoded}"

def encode_cv2_image_to_base64(img_bgr, ext=".jpg"):
    """Alias for mat_to_base64 for API interoperability."""
    return mat_to_base64(img_bgr, ext)

def preprocess_leaf_pipeline(image_input, target_size=(224, 224)):
    """
    Executes the complete 8-step preprocessing sequence required by Module 2.
    Returns:
        dict containing processed images (both numpy arrays and base64 URLs) and metadata.
    """
    # 1. Read input image
    original = read_image(image_input)
    
    # 2. Resize to 224x224 pixels
    resized = cv2.resize(original, target_size, interpolation=cv2.INTER_AREA)
    
    # 3. Apply Gaussian Blur to remove noise
    gaussian_blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    
    # 4. Convert to HSV colour space
    hsv_image = cv2.cvtColor(gaussian_blurred, cv2.COLOR_BGR2HSV)
    
    # 5. Apply HSV thresholding to separate leaf from background
    lower_green = np.array([15, 30, 25])
    upper_green = np.array([95, 255, 255])
    mask1 = cv2.inRange(hsv_image, lower_green, upper_green)
    
    # Secondary mask for darker brown necrotic lesions
    lower_brown = np.array([5, 40, 20])
    upper_brown = np.array([25, 255, 180])
    mask2 = cv2.inRange(hsv_image, lower_brown, upper_brown)
    
    raw_threshold = cv2.bitwise_or(mask1, mask2)
    
    # If the background is bright white, suppress pure white background
    v_channel = hsv_image[:, :, 2]
    s_channel = hsv_image[:, :, 1]
    is_not_white = ~((v_channel > 210) & (s_channel < 35))
    binary_threshold = cv2.bitwise_and(raw_threshold, raw_threshold, mask=is_not_white.astype(np.uint8)*255)
    
    # 6. Morphological opening and closing to remove noise and fill small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph_open = cv2.morphologyEx(binary_threshold, cv2.MORPH_OPEN, kernel, iterations=1)
    morph_closed = cv2.morphologyEx(morph_open, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # 7. Apply contour detection to identify the leaf boundary
    contours, _ = cv2.findContours(morph_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    leaf_mask = np.zeros_like(morph_closed)
    if contours:
        large_contours = [c for c in contours if cv2.contourArea(c) > 100]
        if large_contours:
            cv2.drawContours(leaf_mask, large_contours, -1, 255, thickness=cv2.FILLED)
        else:
            largest_c = max(contours, key=cv2.contourArea)
            cv2.drawContours(leaf_mask, [largest_c], -1, 255, thickness=cv2.FILLED)
    else:
        leaf_mask = morph_closed
        
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # 8. Extract the leaf region using the binary mask
    segmented_leaf = cv2.bitwise_and(resized, resized, mask=leaf_mask)
    
    contour_display = resized.copy()
    if contours:
        cv2.drawContours(contour_display, contours, -1, (0, 255, 0), 2)
        
    hsv_display = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
    
    return {
        'original': original,
        'resized': resized,
        'gaussian': gaussian_blurred,
        'hsv': hsv_image,
        'hsv_display': hsv_display,
        'binary_threshold': binary_threshold,
        'morphological': morph_closed,
        'leaf_mask': leaf_mask,
        'segmented_leaf': segmented_leaf,
        'contour_display': contour_display,
        'b64_original': mat_to_base64(original),
        'b64_resized': mat_to_base64(resized),
        'b64_gaussian': mat_to_base64(gaussian_blurred),
        'b64_hsv': mat_to_base64(hsv_display),
        'b64_threshold': mat_to_base64(binary_threshold),
        'b64_morphological': mat_to_base64(morph_closed),
        'b64_segmented': mat_to_base64(segmented_leaf),
        'b64_contour': mat_to_base64(contour_display)
    }

def process_image_pipeline(image_input, target_size=(224, 224)):
    """
    Standard wrapper executing the complete 8-step preprocessing sequence.
    Returns structured dict with individual images and ordered intermediate_stages_b64 for UI.
    """
    res = preprocess_leaf_pipeline(image_input, target_size=target_size)
    
    stages = {
        '1_original': {
            'title': '1. Original Image',
            'description': 'Input specimen before transformation',
            'image_base64': res['b64_original']
        },
        '2_resized': {
            'title': '2. Resized (224x224)',
            'description': 'Dimension standardization for CNN input',
            'image_base64': res['b64_resized']
        },
        '3_gaussian_blur': {
            'title': '3. Gaussian Blur',
            'description': '5x5 kernel noise reduction & smoothing',
            'image_base64': res['b64_gaussian']
        },
        '4_hsv_color': {
            'title': '4. HSV Color Space',
            'description': 'Hue-Saturation-Value chromatic separation',
            'image_base64': res['b64_hsv']
        },
        '5_hsv_threshold': {
            'title': '5. HSV Binary Mask',
            'description': 'Thresholding leaf canopy from background',
            'image_base64': res['b64_threshold']
        },
        '6_morphological': {
            'title': '6. Morphological Clean',
            'description': 'Opening (noise) & Closing (hole filling)',
            'image_base64': res['b64_morphological']
        },
        '7_leaf_contour': {
            'title': '7. Leaf Boundary Contours',
            'description': 'Contour hierarchy boundary tracing',
            'image_base64': res['b64_contour']
        },
        '8_leaf_segmented': {
            'title': '8. Final Leaf Segmentation',
            'description': 'Clean foreground leaf tissue extraction',
            'image_base64': res['b64_segmented']
        }
    }
    
    res['resized_image'] = res['resized']
    res['intermediate_stages_b64'] = stages
    return res
