"""
severity_estimation.py - Disease Localization and Severity Estimation Module
Separates infected lesion spots from healthy leaf tissue and calculates metric severity percentage.
"""

import cv2
import numpy as np
import base64

# Configurable severity category thresholds (Percentage of infected leaf area)
DEFAULT_SEVERITY_THRESHOLDS = {
    'healthy': 0.5,     # <= 0.5% is treated as Healthy / natural leaf variations
    'mild': 10.0,       # 0.5% to 10.0%
    'moderate': 30.0    # 10.0% to 30.0%, > 30% is Severe
}

def classify_severity_category(severity_pct, thresholds=None):
    """
    Classifies the severity percentage into standard agricultural categories.
    """
    th = thresholds or DEFAULT_SEVERITY_THRESHOLDS
    if severity_pct <= th.get('healthy', 0.5):
        return "Healthy"
    elif severity_pct < th.get('mild', 10.0):
        return "Mild"
    elif severity_pct <= th.get('moderate', 30.0):
        return "Moderate"
    else:
        return "Severe"

def localize_disease_lesions(img_bgr, leaf_mask):
    """
    Detects infected necrotic and chlorotic lesion regions inside the leaf mask.
    Methodology:
      1. Analyze leaf interior in CIE L*a*b* and HSV color spaces.
      2. Healthy leaf tissue exhibits strong negative a* (green) and high hue in 35-85 range.
      3. Diseased tissue exhibits:
         - Chlorosis: yellowing (H: 15-32, higher a* value closer to 128)
         - Necrosis: brown/black necrotic cells (H: 5-20, low V, or a* > 130 in OpenCV Lab)
         - Bacterial water-soaked spots: dark grey/brown depressions.
      4. Morphological opening and closing filters single-pixel noise and groups lesions.
    """
    leaf_pixels = cv2.bitwise_and(img_bgr, img_bgr, mask=leaf_mask)
    
    # 1. CIE L*a*b* conversion (OpenCV: L in [0, 255], a* in [0, 255] centered at 128)
    lab = cv2.cvtColor(leaf_pixels, cv2.COLOR_BGR2LAB)
    L_chan = lab[:, :, 0]
    a_chan = lab[:, :, 1]
    
    # 2. HSV color space conversion
    hsv = cv2.cvtColor(leaf_pixels, cv2.COLOR_BGR2HSV)
    H_chan = hsv[:, :, 0]
    S_chan = hsv[:, :, 1]
    V_chan = hsv[:, :, 2]
    
    # Healthy leaf color bounds in HSV: Green hues (35 - 85) with healthy saturation
    is_healthy_green = (H_chan >= 36) & (H_chan <= 85) & (S_chan >= 40) & (leaf_mask > 0)
    
    # Candidate Infected regions:
    # A. Necrotic/Dark Brown spots: low hue (5-25), low-mid value, or elevated a* in Lab
    is_necrotic = (
        ((H_chan >= 5) & (H_chan <= 25) & (S_chan >= 40) & (V_chan <= 180)) |
        ((a_chan > 134) & (leaf_mask > 0)) |
        ((L_chan < 60) & (leaf_mask > 0) & (S_chan > 30))
    ) & (leaf_mask > 0)
    
    # B. Chlorotic Yellowing: Hue 18-34 with high brightness
    is_chlorotic = (H_chan >= 18) & (H_chan <= 35) & (S_chan >= 50) & (V_chan >= 90) & (leaf_mask > 0)
    
    # Combine lesion indicators
    raw_lesion_mask = (is_necrotic | is_chlorotic).astype(np.uint8) * 255
    raw_lesion_mask = cv2.bitwise_and(raw_lesion_mask, raw_lesion_mask, mask=(~is_healthy_green).astype(np.uint8)*255)
    
    # 3. Morphological filtering to clean single-pixel noise
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned_lesions = cv2.morphologyEx(raw_lesion_mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
    
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_lesions = cv2.morphologyEx(cleaned_lesions, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    
    # Ensure lesions do not bleed outside the leaf boundary
    final_lesion_mask = cv2.bitwise_and(cleaned_lesions, leaf_mask)
    return final_lesion_mask

def estimate_disease_severity(img_bgr, leaf_mask=None, predicted_class=None, thresholds=None):
    """
    Calculates disease severity percentage based on leaf area and infected area.
    Formula:
        Disease Severity (%) = (Infected Leaf Area / Total Leaf Area) * 100
    Returns:
        dict containing pixel metrics, severity %, category, overlays, and side-by-side visualization.
    """
    if leaf_mask is None:
        from preprocessing.image_preprocessing import preprocess_leaf_pipeline
        prep = preprocess_leaf_pipeline(img_bgr)
        leaf_mask = prep['leaf_mask']
        img_bgr = prep['resized']
    else:
        if img_bgr.shape[:2] != leaf_mask.shape[:2]:
            leaf_mask = cv2.resize(leaf_mask, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            
    # 1. Total Leaf Pixels
    total_leaf_pixels = int(np.sum(leaf_mask > 0))
    if total_leaf_pixels == 0:
        total_leaf_pixels = img_bgr.shape[0] * img_bgr.shape[1]
        leaf_mask = np.full(img_bgr.shape[:2], 255, dtype=np.uint8)
        
    # Segmented leaf
    leaf_segmented = cv2.bitwise_and(img_bgr, img_bgr, mask=leaf_mask)
    
    # 2. Detect infected lesion regions
    is_healthy_prediction = predicted_class is not None and 'healthy' in predicted_class.lower()
    
    if is_healthy_prediction:
        infected_mask = np.zeros_like(leaf_mask)
        infected_pixels = 0
        severity_pct = 0.0
        severity_level = "Healthy"
    else:
        infected_mask = localize_disease_lesions(img_bgr, leaf_mask)
        infected_pixels = int(np.sum(infected_mask > 0))
        
        # 4. Calculate Severity Percentage: (A_inf / A_leaf) * 100
        severity_pct = (float(infected_pixels) / float(total_leaf_pixels)) * 100.0
        severity_pct = round(min(100.0, max(0.0, severity_pct)), 2)
        severity_level = classify_severity_category(severity_pct, thresholds)
    
    # 5. Generate Highlighted Overlay Visualizations
    highlighted_img = img_bgr.copy()
    contours, _ = cv2.findContours(infected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Red translucent overlay over infected pixels
    overlay_img = img_bgr.copy()
    red_layer = np.zeros_like(img_bgr)
    red_layer[infected_mask > 0] = [0, 0, 230] # BGR Red
    overlay_blend = cv2.addWeighted(img_bgr, 0.65, red_layer, 0.35, 0)
    highlighted_img = np.where(infected_mask[:, :, None] > 0, overlay_blend, highlighted_img)
    cv2.drawContours(highlighted_img, contours, -1, (0, 0, 255), 2)
    
    # 6. Side-by-Side Visualization (Original vs Infected Region Highlighted)
    h, w = img_bgr.shape[:2]
    side_by_side = np.zeros((h, w * 2 + 10, 3), dtype=np.uint8)
    side_by_side[:, :w] = img_bgr
    side_by_side[:, w:w+10] = (240, 240, 240)
    side_by_side[:, w+10:] = highlighted_img
    
    def to_b64(mat):
        _, buf = cv2.imencode('.jpg', mat)
        return f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"
        
    return {
        'total_leaf_pixels': total_leaf_pixels,
        'infected_pixels': infected_pixels,
        'healthy_pixels': total_leaf_pixels - infected_pixels,
        'severity_pct': severity_pct,
        'severity_level': severity_level,
        'description': f"Estimated {severity_pct}% infected surface area ({severity_level})",
        'leaf_segmented': leaf_segmented,
        'infected_mask': infected_mask,
        'highlighted_image': highlighted_img,
        'overlay_image': highlighted_img,
        'side_by_side': side_by_side,
        'side_by_side_image': side_by_side,
        'b64_infected_mask': to_b64(infected_mask),
        'b64_highlighted': to_b64(highlighted_img),
        'b64_overlay': to_b64(highlighted_img),
        'b64_side_by_side': to_b64(side_by_side)
    }
