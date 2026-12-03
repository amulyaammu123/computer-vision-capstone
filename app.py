"""
app.py - Real-Time Plant Leaf Disease Detection and Severity Estimation System
Flask Web Application with REST APIs, Computer Vision, Deep Learning, and Real-Time Webcam Support.
"""

import os
import sys
import time
import json
import uuid
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, send_from_directory

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import (
    init_db, insert_analysis, get_all_analyses, get_analysis_by_id,
    delete_analysis, get_summary_stats, get_latest_model_metrics
)
from preprocessing.image_preprocessing import process_image_pipeline, encode_cv2_image_to_base64
from preprocessing.leaf_segmentation import segment_leaf_exg
from severity.severity_estimation import estimate_disease_severity
from predict import predict_leaf_disease, CLASS_NAMES

# Initialize Flask App
app = Flask(__name__)
app.secret_key = 'plant_leaf_disease_detection_secret_key_2026'

# Configure upload and storage folders
UPLOAD_FOLDER = os.path.join(PROJECT_ROOT, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Load Treatment Knowledge Base
TREATMENTS_FILE = os.path.join(PROJECT_ROOT, 'recommendations', 'disease_treatments.json')
TREATMENTS_DATA = {}
if os.path.exists(TREATMENTS_FILE):
    try:
        with open(TREATMENTS_FILE, 'r', encoding='utf-8') as f:
            TREATMENTS_DATA = json.load(f)
    except Exception as e:
        print(f"[Warning] Failed to load treatments: {e}")

# Initialize SQLite database schema
init_db()


def get_crop_type(class_name):
    """Infers crop type from class name."""
    if 'Tomato' in class_name:
        return 'Tomato'
    elif 'Potato' in class_name:
        return 'Potato'
    elif 'Pepper' in class_name:
        return 'Bell Pepper'
    return 'Plant Leaf'


def get_treatment_for_class(class_name):
    """Retrieves treatment recommendations for a given class name with fallback."""
    if class_name in TREATMENTS_DATA:
        return TREATMENTS_DATA[class_name]
    
    # Try normalized match
    for k, v in TREATMENTS_DATA.items():
        if k.lower() == class_name.lower() or k.replace('___', '_').lower() == class_name.replace('___', '_').lower():
            return v
            
    # Generic fallback
    return {
        "display_name": class_name.replace('___', ' - ').replace('_', ' '),
        "crop": get_crop_type(class_name),
        "scientific_name": "Unspecified pathogen",
        "pathogen_type": "Pathogen / Physiological",
        "symptoms": "Leaf tissue discoloration, spotting, chlorosis, or wilting observed.",
        "causes": "Environmental stress, high humidity, insect vector, or fungal/bacterial inoculum.",
        "management_practices": [
            "Isolate affected plants to prevent spread to healthy foliage.",
            "Sterilize all pruning and handling equipment.",
            "Ensure proper soil drainage and avoid overhead watering."
        ],
        "preventive_measures": [
            "Rotate crops annually with non-susceptible botanical families.",
            "Maintain optimal plant spacing for air circulation.",
            "Use certified disease-resistant seeds."
        ],
        "general_treatment_guidance": "Consult a local agricultural extension specialist for positive laboratory diagnosis and registered crop-safe treatment regimens.",
        "severity_actions": {
            "Mild (<10%)": "Remove affected leaves and monitor remaining foliage closely.",
            "Moderate (10-30%)": "Apply appropriate registered protective fungicide or bactericide spray.",
            "Severe (>30%)": "Isolate or rogue out severely diseased plants to preserve field health."
        },
        "disclaimer": "Verify pesticide selection, dosage, and post-harvest intervals (PHI) with local agricultural extension officers and product labels."
    }


def decode_image_payload(request_obj):
    """
    Decodes an image from either a multipart/form-data upload or a JSON base64 string.
    Returns (bgr_image, filename_stem, error_message).
    """
    # 1. JSON payload with base64 data
    if request_obj.is_json:
        data = request_obj.get_json()
        image_data = data.get('image') or data.get('image_base64')
        if not image_data:
            return None, None, "No image data found in JSON payload"
        
        try:
            if ',' in image_data:
                image_data = image_data.split(',', 1)[1]
            img_bytes = base64.b64decode(image_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                return None, None, "Failed to decode base64 image data"
            stem = f"webcam_{uuid.uuid4().hex[:8]}"
            return img, stem, None
        except Exception as e:
            return None, None, f"Base64 decode error: {str(e)}"
            
    # 2. Multipart form file
    if 'image' in request_obj.files:
        file = request_obj.files['image']
        if file.filename == '':
            return None, None, "No selected file"
        
        try:
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img is None:
                return None, None, "Invalid image format"
            stem = f"upload_{uuid.uuid4().hex[:8]}"
            return img, stem, None
        except Exception as e:
            return None, None, f"File read error: {str(e)}"
            
    # 3. Form data containing base64 string (webcam form submit)
    if 'image_data' in request_obj.form:
        raw_b64 = request_obj.form['image_data']
        try:
            if ',' in raw_b64:
                raw_b64 = raw_b64.split(',', 1)[1]
            img_bytes = base64.b64decode(raw_b64)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                return None, None, "Failed to decode form base64 image"
            stem = f"webcam_{uuid.uuid4().hex[:8]}"
            return img, stem, None
        except Exception as e:
            return None, None, f"Form base64 error: {str(e)}"
            
    return None, None, "No image provided. Please upload an image file or capture a webcam photo."


# ==========================================
# WEB PAGE ROUTES
# ==========================================

@app.route('/')
def index():
    """Home Dashboard: Summary cards, charts, and recent analysis history."""
    stats = get_summary_stats()
    latest_metrics = get_latest_model_metrics()
    return render_template('index.html', stats=stats, metrics=latest_metrics)


@app.route('/detection')
def detection():
    """Disease Detection Interface: Upload and Webcam capture options."""
    return render_template('detection.html', classes=CLASS_NAMES)


@app.route('/results/<int:analysis_id>')
def results(analysis_id):
    """Detailed Analysis Results Page with printable report."""
    record = get_analysis_by_id(analysis_id)
    if not record:
        flash("Analysis record not found.", "warning")
        return redirect(url_for('history'))
        
    treatment = get_treatment_for_class(record['predicted_disease'])
    return render_template('results.html', analysis=record, treatment=treatment)


@app.route('/history')
def history():
    """Analysis History: Searchable and filterable table of past analyses."""
    records = get_all_analyses(limit=200)
    return render_template('history.html', records=records)


@app.route('/performance')
def performance():
    """Model Performance: Accuracy, precision, recall, F1, confusion matrix, and training curves."""
    metrics = get_latest_model_metrics()
    return render_template('performance.html', metrics=metrics)


@app.route('/treatments')
def treatments():
    """Treatment Recommendations: Interactive disease-specific agronomic guidance hub."""
    selected_disease = request.args.get('disease', '')
    return render_template('treatments.html', treatments=TREATMENTS_DATA, selected_disease=selected_disease)


# ==========================================
# REST API ROUTES
# ==========================================

@app.route('/predict', methods=['POST'])
@app.route('/upload', methods=['POST'])
def predict_endpoint():
    """
    Main Analysis Endpoint:
    1. Preprocesses image through 8-stage OpenCV pipeline
    2. Classifies disease using PyTorch CNN model
    3. Estimates infected region localization and severity percentage
    4. Fetches disease treatment recommendations
    5. Saves analysis to SQLite database
    6. Returns structured JSON payload
    """
    t_start = time.time()
    
    img, stem, error = decode_image_payload(request)
    if error:
        return jsonify({'success': False, 'error': error}), 400
        
    source = 'webcam' if 'webcam' in stem else 'upload'
    
    # 1. Save Original Image
    orig_filename = f"{stem}_orig.jpg"
    orig_rel_path = f"uploads/{orig_filename}"
    orig_full_path = os.path.join(UPLOAD_FOLDER, orig_filename)
    cv2.imwrite(orig_full_path, img)
    
    # 2. Run Preprocessing Pipeline (8 stages + intermediate base64 representations)
    pipeline_res = process_image_pipeline(img)
    prep_filename = f"{stem}_prep.jpg"
    prep_rel_path = f"uploads/{prep_filename}"
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, prep_filename), pipeline_res['resized_image'])
    
    # 3. Run CNN Disease Classification
    cnn_res = predict_leaf_disease(img)
    predicted_class = cnn_res['predicted_class']
    display_name = cnn_res['display_name']
    confidence = cnn_res['confidence']
    top_predictions = cnn_res['top_predictions']
    crop_type = get_crop_type(predicted_class)
    
    # 4. Run Disease Localization & Severity Estimation
    # Configurable severity thresholds from JSON or form request (or defaults)
    req_json = request.get_json(silent=True) if request.is_json else {}
    thresholds = {
        'mild': float((req_json.get('threshold_mild') if req_json else None) or request.form.get('threshold_mild', 10.0)),
        'moderate': float((req_json.get('threshold_moderate') if req_json else None) or request.form.get('threshold_moderate', 30.0))
    }
    
    sev_res = estimate_disease_severity(img, predicted_class=predicted_class, thresholds=thresholds)
    
    # Save segmented and localized overlay images
    seg_filename = f"{stem}_seg.jpg"
    seg_rel_path = f"uploads/{seg_filename}"
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, seg_filename), sev_res['leaf_segmented'])
    
    loc_filename = f"{stem}_loc.jpg"
    loc_rel_path = f"uploads/{loc_filename}"
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, loc_filename), sev_res['overlay_image'])
    
    # Side-by-side comparison image
    sbs_filename = f"{stem}_sbs.jpg"
    sbs_rel_path = f"uploads/{sbs_filename}"
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, sbs_filename), sev_res['side_by_side'])
    
    # 5. Fetch Treatment Recommendations
    treatment = get_treatment_for_class(predicted_class)
    
    total_time_ms = round((time.time() - t_start) * 1000.0, 2)
    
    # 6. Save Record to SQLite Database
    db_record = {
        'filename': orig_filename,
        'predicted_disease': predicted_class,
        'confidence': confidence,
        'severity_pct': sev_res['severity_pct'],
        'severity_level': sev_res['severity_level'],
        'total_leaf_pixels': sev_res['total_leaf_pixels'],
        'infected_pixels': sev_res['infected_pixels'],
        'processing_time_ms': total_time_ms,
        'source': source,
        'original_image_path': orig_rel_path,
        'processed_image_path': prep_rel_path,
        'segmented_image_path': seg_rel_path,
        'localized_image_path': loc_rel_path,
        'crop_type': crop_type,
        'notes': f"Analyzed via {source} at {total_time_ms}ms"
    }
    new_id = insert_analysis(db_record)
    
    # Return structured JSON response
    return jsonify({
        'success': True,
        'id': new_id,
        'prediction': {
            'class': predicted_class,
            'display_name': display_name,
            'crop': crop_type,
            'confidence': confidence,
            'top_predictions': top_predictions,
            'is_healthy': 'healthy' in predicted_class.lower()
        },
        'severity': {
            'severity_pct': sev_res['severity_pct'],
            'severity_level': sev_res['severity_level'],
            'total_leaf_pixels': sev_res['total_leaf_pixels'],
            'infected_pixels': sev_res['infected_pixels'],
            'healthy_pixels': sev_res['healthy_pixels'],
            'description': sev_res['description'],
            'formula': "(Infected Leaf Pixels / Total Leaf Pixels) × 100",
            'thresholds': thresholds
        },
        'images': {
            'original': f"/static/{orig_rel_path}",
            'processed': f"/static/{prep_rel_path}",
            'segmented': f"/static/{seg_rel_path}",
            'localized': f"/static/{loc_rel_path}",
            'side_by_side': f"/static/{sbs_rel_path}",
            'intermediate_stages': pipeline_res['intermediate_stages_b64']
        },
        'treatment': treatment,
        'performance': {
            'processing_time_ms': total_time_ms,
            'source': source
        }
    })


@app.route('/preprocess', methods=['POST'])
def preprocess_endpoint():
    """Returns the 8 intermediate OpenCV preprocessing stages with descriptions."""
    img, stem, error = decode_image_payload(request)
    if error:
        return jsonify({'success': False, 'error': error}), 400
        
    pipeline_res = process_image_pipeline(img)
    return jsonify({
        'success': True,
        'stages': pipeline_res['intermediate_stages_b64']
    })


@app.route('/segment', methods=['POST'])
def segment_endpoint():
    """Extracts leaf boundary and geometry using Excess Green (ExG) and Otsu thresholding."""
    img, stem, error = decode_image_payload(request)
    if error:
        return jsonify({'success': False, 'error': error}), 400
        
    seg_res = segment_leaf_exg(img)
    return jsonify({
        'success': True,
        'leaf_pixels': seg_res['leaf_pixels'],
        'leaf_area_ratio': seg_res['leaf_area_ratio'],
        'bounding_box': seg_res['bounding_box'],
        'leaf_segmented_b64': encode_cv2_image_to_base64(seg_res['leaf_segmented']),
        'mask_b64': encode_cv2_image_to_base64(seg_res['mask'])
    })


@app.route('/severity', methods=['POST'])
def severity_endpoint():
    """Computes lesion localization and disease severity percentage."""
    img, stem, error = decode_image_payload(request)
    if error:
        return jsonify({'success': False, 'error': error}), 400
        
    disease_hint = request.form.get('disease') or 'Tomato___Early_blight'
    sev_res = estimate_disease_severity(img, predicted_class=disease_hint)
    
    return jsonify({
        'success': True,
        'severity_pct': sev_res['severity_pct'],
        'severity_level': sev_res['severity_level'],
        'total_leaf_pixels': sev_res['total_leaf_pixels'],
        'infected_pixels': sev_res['infected_pixels'],
        'overlay_b64': encode_cv2_image_to_base64(sev_res['overlay_image']),
        'side_by_side_b64': encode_cv2_image_to_base64(sev_res['side_by_side'])
    })


@app.route('/recommend', methods=['GET', 'POST'])
def recommend_endpoint():
    """Retrieves treatment guidelines for a requested disease class."""
    if request.method == 'POST':
        disease = request.json.get('disease') if request.is_json else request.form.get('disease')
    else:
        disease = request.args.get('disease')
        
    if not disease:
        return jsonify({'success': False, 'error': 'No disease specified'}), 400
        
    treatment = get_treatment_for_class(disease)
    return jsonify({'success': True, 'disease': disease, 'treatment': treatment})


@app.route('/api/stats', methods=['GET'])
def api_stats():
    """Returns dynamic KPI counters and charts data for dashboard updates."""
    stats = get_summary_stats()
    return jsonify({'success': True, 'stats': stats})


@app.route('/api/history/delete/<int:analysis_id>', methods=['POST', 'DELETE'])
def delete_history_item(analysis_id):
    """Deletes an analysis record from SQLite."""
    delete_analysis(analysis_id)
    if request.is_json or request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return jsonify({'success': True, 'deleted_id': analysis_id})
    flash(f"Analysis #{analysis_id} deleted successfully.", "info")
    return redirect(url_for('history'))


# Clean up uploads directory route
@app.route('/static/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    print("[Starting Application] Real-Time Plant Leaf Disease Detection System")
    print("Available at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)

