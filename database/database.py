"""
database.py - SQLite Database Management for Plant Leaf Disease Detection System
"""

import sqlite3
import os
import json
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plant_disease.db')

def get_connection():
    """Returns a SQLite database connection with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database tables if they do not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Table for leaf disease analyses
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            filename TEXT,
            predicted_disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            severity_pct REAL NOT NULL,
            severity_level TEXT NOT NULL,
            total_leaf_pixels INTEGER NOT NULL,
            infected_pixels INTEGER NOT NULL,
            processing_time_ms REAL NOT NULL,
            source TEXT DEFAULT 'upload',
            original_image_path TEXT,
            processed_image_path TEXT,
            segmented_image_path TEXT,
            localized_image_path TEXT,
            crop_type TEXT,
            notes TEXT
        )
    ''')
    
    # Table for model evaluation metrics
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            evaluation_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            accuracy REAL,
            precision_val REAL,
            recall_val REAL,
            f1_score REAL,
            confusion_matrix TEXT,
            class_report TEXT,
            dataset_summary TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def insert_analysis(record):
    """Inserts an analysis record into the database and returns the new ID."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO analyses (
            filename, predicted_disease, confidence, severity_pct,
            severity_level, total_leaf_pixels, infected_pixels,
            processing_time_ms, source, original_image_path,
            processed_image_path, segmented_image_path, localized_image_path,
            crop_type, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        record.get('filename', 'leaf.jpg'),
        record.get('predicted_disease', 'Unknown'),
        float(record.get('confidence', 0.0)),
        float(record.get('severity_pct', 0.0)),
        record.get('severity_level', 'Healthy'),
        int(record.get('total_leaf_pixels', 0)),
        int(record.get('infected_pixels', 0)),
        float(record.get('processing_time_ms', 0.0)),
        record.get('source', 'upload'),
        record.get('original_image_path', ''),
        record.get('processed_image_path', ''),
        record.get('segmented_image_path', ''),
        record.get('localized_image_path', ''),
        record.get('crop_type', 'Plant'),
        record.get('notes', '')
    ))
    
    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return new_id

def get_all_analyses(limit=100):
    """Retrieves all analysis records sorted by most recent."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM analyses ORDER BY timestamp DESC LIMIT ?', (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

def get_analysis_by_id(analysis_id):
    """Retrieves a single analysis record by its primary key ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM analyses WHERE id = ?', (analysis_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def delete_analysis(analysis_id):
    """Deletes an analysis record by ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM analyses WHERE id = ?', (analysis_id,))
    conn.commit()
    conn.close()
    return True

def get_summary_stats():
    """Calculates summary statistics for the home dashboard cards and charts."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Total count
    cursor.execute('SELECT COUNT(*) as total FROM analyses')
    total = cursor.fetchone()['total']
    
    if total == 0:
        conn.close()
        return {
            'total_analyzed': 0,
            'healthy_count': 0,
            'diseased_count': 0,
            'avg_severity': 0.0,
            'severity_counts': {'Healthy': 0, 'Mild': 0, 'Moderate': 0, 'Severe': 0},
            'disease_distribution': {},
            'recent_analyses': []
        }
        
    # Healthy vs Diseased
    cursor.execute("SELECT COUNT(*) as healthy FROM analyses WHERE predicted_disease LIKE '%healthy%' OR severity_level = 'Healthy'")
    healthy_count = cursor.fetchone()['healthy']
    diseased_count = total - healthy_count
    
    # Average severity
    cursor.execute('SELECT AVG(severity_pct) as avg_sev FROM analyses')
    avg_severity = round(cursor.fetchone()['avg_sev'] or 0.0, 2)
    
    # Severity breakdown
    cursor.execute('SELECT severity_level, COUNT(*) as count FROM analyses GROUP BY severity_level')
    sev_rows = cursor.fetchall()
    severity_counts = {'Healthy': 0, 'Mild': 0, 'Moderate': 0, 'Severe': 0}
    for r in sev_rows:
        level = r['severity_level']
        if level in severity_counts:
            severity_counts[level] = r['count']
        elif 'Mild' in level:
            severity_counts['Mild'] += r['count']
        elif 'Moderate' in level:
            severity_counts['Moderate'] += r['count']
        elif 'Severe' in level:
            severity_counts['Severe'] += r['count']
        else:
            severity_counts['Healthy'] += r['count']
            
    # Disease distribution
    cursor.execute('SELECT predicted_disease, COUNT(*) as count FROM analyses GROUP BY predicted_disease ORDER BY count DESC LIMIT 8')
    dist_rows = cursor.fetchall()
    disease_distribution = {r['predicted_disease']: r['count'] for r in dist_rows}
    
    # Recent 6 records
    cursor.execute('SELECT * FROM analyses ORDER BY timestamp DESC LIMIT 6')
    recent_analyses = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    return {
        'total_analyzed': total,
        'healthy_count': healthy_count,
        'diseased_count': diseased_count,
        'avg_severity': avg_severity,
        'severity_counts': severity_counts,
        'disease_distribution': disease_distribution,
        'recent_analyses': recent_analyses
    }

def save_model_metrics(metrics):
    """Saves model evaluation metrics into the database."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO model_metrics (
            model_name, accuracy, precision_val, recall_val, f1_score,
            confusion_matrix, class_report, dataset_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        metrics.get('model_name', 'PlantVillage_CNN'),
        float(metrics.get('accuracy', 0.0)),
        float(metrics.get('precision', 0.0)),
        float(metrics.get('recall', 0.0)),
        float(metrics.get('f1_score', 0.0)),
        json.dumps(metrics.get('confusion_matrix', [])),
        json.dumps(metrics.get('class_report', {})),
        json.dumps(metrics.get('dataset_summary', {}))
    ))
    conn.commit()
    conn.close()

def get_latest_metrics():
    """Retrieves the most recent model evaluation metrics from DB or JSON file."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM model_metrics ORDER BY evaluation_date DESC LIMIT 1')
    row = cursor.fetchone()
    conn.close()
    
    # Check if models/model_metrics.json exists to enrich with svm_accuracy & class names
    json_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'model_metrics.json')
    json_data = {}
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                json_data = json.load(f)
        except Exception:
            pass
            
    if row:
        data = dict(row)
        data['confusion_matrix'] = json.loads(data['confusion_matrix']) if data['confusion_matrix'] else []
        data['class_report'] = json.loads(data['class_report']) if data['class_report'] else {}
        data['dataset_summary'] = json.loads(data['dataset_summary']) if data['dataset_summary'] else {}
        if 'svm_accuracy' in json_data:
            data['svm_accuracy'] = json_data['svm_accuracy']
        return data
        
    if json_data:
        return json_data
        
    return None

def get_latest_model_metrics():
    """Alias for get_latest_metrics."""
    return get_latest_metrics()


# Auto-initialize database on import
init_db()
