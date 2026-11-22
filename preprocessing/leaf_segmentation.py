"""
leaf_segmentation.py - Dedicated Leaf Boundary and Area Segmentation Module
Extracts leaf geometric metrics, background suppression, and foreground mask.
"""

import cv2
import numpy as np

def segment_leaf_otsu(img_bgr):
    """
    Alternative robust segmentation using Otsu's thresholding on excess green index (ExG).
    ExG = 2*G - R - B, optimal for plant leaves on diverse backgrounds.
    """
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    exg = 2 * g - r - b
    
    # Normalize ExG to 0-255 uint8
    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Otsu thresholding
    _, thresh = cv2.threshold(exg_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Clean mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Keep largest contour (the leaf)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(cleaned)
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)
    else:
        mask = cleaned
        
    return mask

def get_leaf_geometry(leaf_mask):
    """
    Computes geometric properties of the segmented leaf:
    Total pixels, bounding box, aspect ratio, solidity, and equivalent diameter.
    """
    total_pixels = int(np.sum(leaf_mask > 0))
    if total_pixels == 0:
        return {
            'total_pixels': 0,
            'aspect_ratio': 1.0,
            'solidity': 0.0,
            'equiv_diameter': 0.0,
            'bbox': (0, 0, 0, 0)
        }
        
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {
            'total_pixels': total_pixels,
            'aspect_ratio': 1.0,
            'solidity': 0.0,
            'equiv_diameter': 0.0,
            'bbox': (0, 0, 0, 0)
        }
        
    largest_c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_c)
    aspect_ratio = float(w) / float(h) if h > 0 else 1.0
    
    hull = cv2.convexHull(largest_c)
    hull_area = cv2.contourArea(hull)
    solidity = float(total_pixels) / float(hull_area) if hull_area > 0 else 1.0
    equiv_diameter = np.sqrt(4 * total_pixels / np.pi)
    
    return {
        'total_pixels': total_pixels,
        'aspect_ratio': round(aspect_ratio, 2),
        'solidity': round(solidity, 2),
        'equiv_diameter': round(equiv_diameter, 1),
        'bbox': (x, y, w, h)
    }

def segment_leaf_exg(img_bgr):
    """
    Extracts leaf boundary and geometry using Excess Green (ExG) and Otsu thresholding.
    Returns:
        dict containing leaf_pixels, leaf_area_ratio, bounding_box, leaf_segmented, and mask.
    """
    mask = segment_leaf_otsu(img_bgr)
    geom = get_leaf_geometry(mask)
    h, w = img_bgr.shape[:2]
    total_img_pixels = h * w
    leaf_pixels = geom['total_pixels']
    ratio = round(leaf_pixels / max(1, total_img_pixels), 4)
    leaf_segmented = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
    return {
        'mask': mask,
        'leaf_segmented': leaf_segmented,
        'leaf_pixels': leaf_pixels,
        'leaf_area_ratio': ratio,
        'bounding_box': geom['bbox'],
        'geometry': geom
    }

