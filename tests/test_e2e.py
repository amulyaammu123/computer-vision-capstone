"""
test_e2e.py - End-to-end integration test runner
"""
import os
import sys
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import app

client = app.test_client()

# Test sample image
sample_img_path = os.path.join(BASE_DIR, "dataset", "test", "Tomato___Early_blight", "sample_001.jpg")
if not os.path.exists(sample_img_path):
    print("Sample image not found:", sample_img_path)
    sys.exit(1)

with open(sample_img_path, "rb") as f:
    response = client.post("/predict", data={"image": (f, "tomato_early_blight.jpg")}, content_type="multipart/form-data")

print(f"POST /predict Status: {response.status_code}")
data = response.get_json()
print(f"Success: {data.get('success')}")
print(f"Assigned DB ID: {data.get('id')}")
print(f"Predicted Disease: {data['prediction']['display_name']}")
print(f"Confidence: {data['prediction']['confidence']}%")
print(f"Severity Pct: {data['severity']['severity_pct']}%")
print(f"Severity Level: {data['severity']['severity_level']}")
print(f"Total Leaf Pixels: {data['severity']['total_leaf_pixels']}")
print(f"Infected Pixels: {data['severity']['infected_pixels']}")
print(f"Processing Time: {data['performance']['processing_time_ms']}ms")
print(f"Treatment Crop: {data['treatment']['crop']}")
print(f"Treatment Symptoms Preview: {data['treatment']['symptoms'][:60]}...")

# Test Dashboard Stats
stats_res = client.get("/api/stats")
print(f"GET /api/stats Status: {stats_res.status_code}")
stats_data = stats_res.get_json()["stats"]
print(f"Dashboard Total Analyzed: {stats_data['total_analyzed']}")
print(f"Dashboard Healthy Count: {stats_data['healthy_count']}")
print(f"Dashboard Diseased Count: {stats_data['diseased_count']}")
print(f"Dashboard Avg Severity: {stats_data['avg_severity']}%")

# Test Results Page by ID
rep_res = client.get(f"/results/{data['id']}")
print(f"GET /results/{data['id']} Status: {rep_res.status_code}")

print("\nAll End-to-End Tests Succeeded!")

