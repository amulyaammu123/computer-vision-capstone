"""
test_application.py - Automated Unit & Integration Tests
Validates Computer Vision, PyTorch ML Inference, Severity Math, Treatment Engine, and Flask APIs.
"""

import os
import sys
import unittest
import json
import cv2
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.image_preprocessing import process_image_pipeline
from preprocessing.leaf_segmentation import segment_leaf_exg
from severity.severity_estimation import estimate_disease_severity
from database.database import init_db, insert_analysis, get_analysis_by_id, get_summary_stats
from app import app


class TestPlantDiseaseSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create sample synthetic leaf images for tests."""
        cls.w, cls.h = 224, 224
        
        # 1. Healthy green leaf
        cls.healthy_leaf = np.full((cls.h, cls.w, 3), 245, dtype=np.uint8) # light background
        cv2.ellipse(cls.healthy_leaf, (112, 112), (75, 45), 0, 0, 360, (35, 140, 50), -1) # green leaf
        
        # 2. Diseased leaf with brown necrotic spots
        cls.diseased_leaf = cls.healthy_leaf.copy()
        # Add necrotic brown spots
        cv2.circle(cls.diseased_leaf, (90, 100), 12, (20, 50, 95), -1)
        cv2.circle(cls.diseased_leaf, (135, 115), 15, (20, 50, 95), -1)
        cv2.circle(cls.diseased_leaf, (110, 130), 10, (20, 50, 95), -1)

        # Flask test client
        app.config['TESTING'] = True
        cls.client = app.test_client()

    def test_01_preprocessing_pipeline_stages(self):
        """Test OpenCV 8-stage image preprocessing pipeline."""
        res = process_image_pipeline(self.healthy_leaf)
        self.assertIn('intermediate_stages_b64', res)
        stages = res['intermediate_stages_b64']
        
        expected_stages = [
            '1_original', '2_resized', '3_gaussian_blur',
            '4_hsv_color', '5_hsv_threshold', '6_morphological',
            '7_leaf_contour', '8_leaf_segmented'
        ]
        for stage in expected_stages:
            self.assertIn(stage, stages, f"Missing preprocessing stage: {stage}")
            self.assertTrue(stages[stage]['image_base64'].startswith('data:image/jpeg;base64,'))
            
        # Verify resized dimensions
        self.assertEqual(res['resized_image'].shape, (224, 224, 3))

    def test_02_leaf_segmentation(self):
        """Test Otsu & Excess Green (ExG) segmentation."""
        seg_res = segment_leaf_exg(self.healthy_leaf)
        self.assertIn('leaf_pixels', seg_res)
        self.assertGreater(seg_res['leaf_pixels'], 500, "Segmented leaf pixel count too small")
        self.assertGreater(seg_res['leaf_area_ratio'], 0.05, "Leaf area ratio unreasonable")
        self.assertEqual(seg_res['mask'].shape, (self.h, self.w))

    def test_03_severity_estimation_math(self):
        """
        Test disease localization & severity percentage formula:
        Severity (%) = (Infected Pixels / Total Leaf Pixels) * 100
        """
        # Healthy leaf should have low/zero severity
        healthy_res = estimate_disease_severity(self.healthy_leaf, predicted_class='Tomato___healthy')
        self.assertEqual(healthy_res['severity_level'], 'Healthy')
        self.assertLessEqual(healthy_res['severity_pct'], 1.0)
        
        # Diseased leaf should calculate positive infected area
        diseased_res = estimate_disease_severity(self.diseased_leaf, predicted_class='Tomato___Early_blight')
        self.assertGreater(diseased_res['infected_pixels'], 0)
        self.assertGreater(diseased_res['severity_pct'], 0.0)
        self.assertIn(diseased_res['severity_level'], ['Mild', 'Moderate', 'Severe'])
        
        # Check formula consistency
        calc_pct = round((diseased_res['infected_pixels'] / max(1, diseased_res['total_leaf_pixels'])) * 100.0, 2)
        self.assertEqual(diseased_res['severity_pct'], calc_pct)

    def test_04_treatment_knowledge_base(self):
        """Verify disease recommendations schema."""
        treatments_path = os.path.join(PROJECT_ROOT, 'recommendations', 'disease_treatments.json')
        self.assertTrue(os.path.exists(treatments_path), "disease_treatments.json does not exist")
        
        with open(treatments_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.assertIn('Tomato___Early_blight', data)
        sample = data['Tomato___Early_blight']
        for field in ['symptoms', 'causes', 'management_practices', 'preventive_measures', 'general_treatment_guidance', 'severity_actions', 'disclaimer']:
            self.assertIn(field, sample, f"Missing treatment field: {field}")

    def test_05_database_operations(self):
        """Test SQLite record creation, retrieval, and stats calculation."""
        record = {
            'filename': 'test_leaf.jpg',
            'predicted_disease': 'Tomato___Early_blight',
            'confidence': 97.4,
            'severity_pct': 14.5,
            'severity_level': 'Moderate (10-30%)',
            'total_leaf_pixels': 10500,
            'infected_pixels': 1522,
            'processing_time_ms': 22.4,
            'source': 'test',
            'original_image_path': 'uploads/test_orig.jpg',
            'processed_image_path': 'uploads/test_prep.jpg',
            'segmented_image_path': 'uploads/test_seg.jpg',
            'localized_image_path': 'uploads/test_loc.jpg',
            'crop_type': 'Tomato',
            'notes': 'Unit test dummy scan'
        }
        rec_id = insert_analysis(record)
        self.assertIsInstance(rec_id, int)
        
        fetched = get_analysis_by_id(rec_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched['predicted_disease'], 'Tomato___Early_blight')
        
        stats = get_summary_stats()
        self.assertGreaterEqual(stats['total_analyzed'], 1)

    def test_06_flask_routes(self):
        """Test web server routes."""
        # 1. Dashboard
        r1 = self.client.get('/')
        self.assertEqual(r1.status_code, 200)
        
        # 2. Detection Page
        r2 = self.client.get('/detection')
        self.assertEqual(r2.status_code, 200)
        
        # 3. History
        r3 = self.client.get('/history')
        self.assertEqual(r3.status_code, 200)
        
        # 4. Performance
        r4 = self.client.get('/performance')
        self.assertEqual(r4.status_code, 200)

        # 5. Treatments Page
        r_treat = self.client.get('/treatments')
        self.assertEqual(r_treat.status_code, 200)
        self.assertIn(b'Treatment', r_treat.data)

        # 6. API Recommend
        r5 = self.client.get('/recommend?disease=Tomato___Early_blight')
        self.assertEqual(r5.status_code, 200)
        res_data = r5.get_json()
        self.assertTrue(res_data['success'])
        self.assertEqual(res_data['treatment']['crop'], 'Tomato')


if __name__ == '__main__':
    unittest.main()

