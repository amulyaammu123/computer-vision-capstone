# Real-Time Plant Leaf Disease Detection, Severity Estimation and Treatment Recommendation System

An enterprise-grade agricultural AI application integrating **Computer Vision**, **Deep Convolutional Neural Networks (CNN)**, and **Pathology Analytics** to detect plant leaf diseases, calculate infection severity percentage, and provide actionable treatment recommendations in real time.

---

## 1. System Architecture Overview

```
                      +-----------------------------------+
                      |      Leaf Image Acquisition       |
                      |   (Upload JPG/PNG / Live Webcam)  |
                      +-----------------+-----------------+
                                        |
                                        v
                 +---------------------------------------------+
                 |    Module 2: OpenCV Preprocessing (8 Stages)|
                 |  1. Original       -> 2. Resize (224x224)   |
                 |  3. Gaussian Blur  -> 4. HSV Color Space    |
                 |  5. HSV Threshold  -> 6. Morphology Open/Cl |
                 |  7. Leaf Contour   -> 8. Leaf Segmentation  |
                 +----------------------+----------------------+
                                        |
                    +-------------------+-------------------+
                    |                                       |
                    v                                       v
    +-------------------------------+   +---------------------------------------+
    |   Module 3: Classification    |   | Module 4: Localization & Severity     |
    | PyTorch Deep CNN (10 Classes) |   | Independent Lesion Segmentation       |
    | Confidence Score & Top-5      |   | Severity (%) = (A_inf / A_leaf) * 100 |
    +---------------+---------------+   +-------------------+-------------------+
                    |                                       |
                    +-------------------+-------------------+
                                        |
                                        v
                 +---------------------------------------------+
                 |  Module 5: Agronomic Treatment Recommender  |
                 |  Symptoms, Causes, Cultural & Chemical      |
                 |  Management, Preventive Measures            |
                 +----------------------+----------------------+
                                        |
                                        v
                 +---------------------------------------------+
                 |   Modern Green & White Dashboard + SQLite   |
                 |   Real-Time Video FPS, Full Diagnosis PDF   |
                 +---------------------------------------------+
```

---

## 2. Key Modules & Technical Capabilities

### Module 1: Leaf Image Acquisition
- **Option A (File Upload):** Drag-and-drop or file selector supporting JPG, JPEG, and PNG formats up to 16 MB with client-side preview, validation, and replacement.
- **Option B (Webcam Capture):** Live video feed utilizing the HTML5 `MediaDevices.getUserMedia` API with `Start Camera`, `Capture Image`, and `Stop Camera` controls.
- **Real-Time Continuous Analysis:** Automated frame polling with a configurable interval slider (500ms – 3000ms), live FPS meter, and round-trip inference latency reporting.

### Module 2: Leaf Preprocessing & Segmentation (OpenCV Pipeline)
Implements an 8-stage image transformation sequence:
1. **Original Image Ingestion**
2. **Standardization:** Aspect-preserving resize to 224 × 224 pixels.
3. **Noise Reduction:** Gaussian Blur ($5 \times 5$ kernel, $\sigma = 0$) and Bilateral filtering.
4. **Color Transformation:** BGR to HSV (Hue-Saturation-Value) color space.
5. **Color Thresholding:** In-range HSV segmentation isolating botanical greens and chlorotic tissues from backgrounds.
6. **Morphology:** Morphological opening (noise removal) followed by closing (hole filling) with an elliptical structuring element.
7. **Contour Extraction:** Hierarchical boundary detection with convex hull smoothing.
8. **Final Leaf Masking:** Bitwise extraction of the pure leaf region.

All 8 intermediate stages are visualized directly in the dashboard UI.

### Module 3: Disease Classification (PyTorch CNN)
- **Deep Convolutional Architecture:** 4 convolutional blocks with batch normalization, Leaky ReLU, max-pooling, and dropout (0.3).
- **Supported Classes (PlantVillage Solanaceae):**
  - `Tomato___healthy`
  - `Tomato___Early_blight`
  - `Tomato___Late_blight`
  - `Tomato___Leaf_Mold`
  - `Tomato___Bacterial_spot`
  - `Tomato___Target_Spot`
  - `Potato___healthy`
  - `Potato___Early_blight`
  - `Potato___Late_blight`
  - `Pepper__bell___Bacterial_spot`
- **Output:** Predicted class label, pathogen type, and top-5 classification probabilities with confidence percentages.
- **Comparison Model:** Classical Support Vector Machine (SVM) with RBF kernel evaluated on 24-dimensional color moments (BGR, HSV, Lab), Sobel gradients, and Hu invariant shape moments.

### Module 4: Disease Localization & Severity Estimation
- **Independent Lesion Segmentation:** Lesion detection operates independently from classification, isolating necrotic, chlorotic, and water-soaked lesions inside the leaf mask using color space differential analysis in CIE $L^*a^*b^*$ and HSV.
- **Visual Highlighting:** Suspended lesion boundaries are rendered via bright red contours ($2\text{px}$) and translucent colored overlays ($\alpha = 0.45$).
- **Severity Mathematical Formula:**
  $$\text{Disease Severity (\%)} = \left( \frac{\text{Infected Leaf Area (pixels)}}{\text{Total Leaf Area (pixels)}} \right) \times 100$$
- **Configurable Categorization Tiers:**
  - **Healthy:** $\le 0.5\%$
  - **Mild:** $< 10\%$ (User-adjustable)
  - **Moderate:** $10\% - 30\%$ (User-adjustable)
  - **Severe:** $> 30\%$

### Module 5: Treatment & Agronomic Advisory Engine
Rule-based recommendation engine referencing `recommendations/disease_treatments.json`:
- **Observable Symptoms:** Key diagnostic morphological markers.
- **Pathogen Etiology & Causes:** Temperature, humidity, irrigation vectors.
- **Cultural Management:** Pruning, spacing, canopy aeration, equipment sterilization.
- **Preventive Measures:** Crop rotation, certified resistant hybrids, mulching.
- **General Guidance:** Protective vs systemic fungicides/bactericides, bio-fungicides.
- **Severity-Specific Actions:** Immediate interventions tailored to the calculated severity percentage.
- **Agricultural Compliance Disclaimer:** Formal advisory to cross-reference recommendations with licensed extension agents.

---

## 3. Technology Stack

- **Backend:** Python 3.13, Flask 3.1
- **Computer Vision:** OpenCV (`opencv-python-headless`), NumPy, Pillow
- **Machine Learning:** PyTorch (`torch`, `torchvision`), Scikit-learn (`scikit-learn`, `joblib`)
- **Database:** SQLite (`plant_disease.db`)
- **Frontend:** HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3, FontAwesome 6, Chart.js

---

## 4. Project Directory Structure

```
plant_leaf_disease_detection/
|-- app.py                         # Flask web application & REST routes
|-- predict.py                     # PyTorch CNN inference engine & class definitions
|-- train_model.py                 # Training script, dataset setup, metrics & plots
|-- requirements.txt               # Python package dependencies
|-- README.md                      # Comprehensive project documentation
|
|-- dataset/                       # PlantVillage image partitions
|   |-- train/                     # Training split (10 classes)
|   |-- validation/                # Validation split (10 classes)
|   +-- test/                      # Independent test evaluation split (10 classes)
|
|-- models/
|   |-- plant_disease_model.pth    # Trained PyTorch CNN weights
|   |-- svm_model.joblib           # Trained baseline SVM model
|   +-- model_metrics.json         # Evaluation metrics & confusion matrix data
|
|-- preprocessing/
|   |-- image_preprocessing.py     # 8-stage OpenCV image pipeline
|   +-- leaf_segmentation.py       # Otsu + Excess Green (ExG) segmentation
|
|-- severity/
|   +-- severity_estimation.py     # Lesion localization, overlays, & severity math
|
|-- recommendations/
|   +-- disease_treatments.json    # Agronomic treatment knowledge base
|
|-- database/
|   |-- database.py                # SQLite schema, queries, & analytics
|   +-- plant_disease.db           # SQLite database file
|
|-- templates/
|   |-- base.html                  # Responsive layout & agricultural theme
|   |-- index.html                 # Dashboard with KPIs & Chart.js graphs
|   |-- detection.html             # Upload & live webcam detection view
|   |-- results.html               # Comprehensive printable pathology report
|   |-- history.html               # Searchable, filterable archive of past scans
|   +-- performance.html           # Model evaluation, confusion matrix, & curves
|
|-- static/
|   |-- css/style.css              # Agricultural green & white theme styles
|   |-- js/script.js               # Webcam stream, real-time FPS, & async AJAX
|   |-- images/                    # Generated curves & confusion matrix plots
|   +-- uploads/                   # Uploaded specimens and overlay outputs
|
+-- tests/
    +-- test_application.py        # Automated test suite (CV, ML, severity, APIs)
```

---

## 5. Getting Started & Installation

### Prerequisites
- Python 3.10+ (Tested on Python 3.13)
- Modern web browser (Chrome, Edge, Firefox) with camera permissions enabled

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Model Training & Evaluation (Optional if weights exist)
```bash
python train_model.py
```
This automatically verifies the dataset, trains the CNN model, trains the baseline SVM, evaluates performance on the test split, saves model weights to `models/plant_disease_model.pth`, and renders evaluation curves in `static/images/`.

### Step 3: Run the Flask Web Application
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 6. REST API Endpoints

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Home dashboard with KPI summary cards & analytics |
| `/detection` | `GET` | Interactive detection interface (Upload & Webcam) |
| `/predict` | `POST` | Primary analysis endpoint (classification, severity, recommendations) |
| `/preprocess` | `POST` | Returns all 8 intermediate OpenCV preprocessing stages |
| `/segment` | `POST` | Returns Otsu/ExG segmented leaf and boundary geometry |
| `/severity` | `POST` | Computes lesion localization overlay and severity percentage |
| `/recommend` | `GET/POST`| Retrieves treatment recommendations by disease class |
| `/history` | `GET` | Searchable analysis history archive |
| `/results/<id>` | `GET` | Detailed diagnosis report and printable patient card |
| `/performance` | `GET` | Model evaluation metrics, curves, and SVM benchmark |
| `/api/stats` | `GET` | Dynamic JSON counters for dashboard telemetry |
| `/api/history/delete/<id>` | `POST` | Deletes an analysis record from SQLite |

---

## 7. Running the Automated Test Suite

To verify computer vision pipelines, severity calculations, ML inference, and API endpoints:
```bash
python -m unittest tests/test_application.py
```

