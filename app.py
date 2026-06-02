# ============================================
# Flask Web App — Welding Quality System
# Module 1: SVR Quality Prediction
# Module 2: CNN Binary Defect Detection
# Module 3: CNN Multi-class Defect Classification
# ============================================

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

app = Flask(__name__)

# -----------------------------------------------
# Load Models
# -----------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# SVR
try:
    svr_model  = joblib.load(os.path.join(BASE_DIR, 'welding_model.pkl'))
    svr_scaler = joblib.load(os.path.join(BASE_DIR, 'welding_scaler.pkl'))
    svr_loaded = True
    print("✅ SVR model loaded")
except Exception as e:
    svr_loaded = False
    print(f"⚠️ SVR model not loaded: {e}")

# CNN Binary
try:
    import tensorflow as tf
    cnn_binary_model  = tf.keras.models.load_model(os.path.join(BASE_DIR, 'welding_cnn_binary.keras'))
    cnn_binary_loaded = True
    print("✅ CNN Binary model loaded")
except Exception as e:
    cnn_binary_loaded = False
    print(f"⚠️ CNN Binary model not loaded: {e}")

# CNN Multiclass
try:
    import tensorflow as tf
    cnn_multi_model  = tf.keras.models.load_model(os.path.join(BASE_DIR, 'welding_cnn_multiclass.keras'))
    cnn_multi_loaded = True
    print("✅ CNN Multiclass model loaded")
except Exception as e:
    cnn_multi_loaded = False
    print(f"⚠️ CNN Multiclass model not loaded: {e}")

material_map = {"Steel": 0, "Aluminum": 1, "Stainless Steel": 2}

multi_labels = {
    0: 'Burn Through',
    1: 'Contamination',
    2: 'Good Weld',
    3: 'Lack of Fusion',
    4: 'Lack of Penetration',
    5: 'Misalignment'
}

# -----------------------------------------------
# Helper Functions
# -----------------------------------------------
def svr_predict(material, thickness, current, voltage):
    mat_code = material_map[material]
    input_df = pd.DataFrame(
        [[mat_code, thickness, current, voltage]],
        columns=["Material", "Thickness", "Current", "Voltage"]
    )
    scaled  = svr_scaler.transform(input_df)
    quality = svr_model.predict(scaled)[0]
    quality = float(np.clip(quality, 0, 100))
    risk    = "LOW" if quality >= 75 else "MEDIUM" if quality >= 55 else "HIGH"
    return round(quality, 2), risk

def svr_optimize(material, thickness):
    best_q, best_c, best_v = -1, 60, 15
    for c in np.arange(60, 201, 5):
        for v in np.arange(15, 36, 1):
            mat_code = material_map[material]
            input_df = pd.DataFrame(
                [[mat_code, thickness, c, v]],
                columns=["Material", "Thickness", "Current", "Voltage"]
            )
            scaled = svr_scaler.transform(input_df)
            q = float(svr_model.predict(scaled)[0])
            if q > best_q:
                best_q, best_c, best_v = q, c, v
    risk = "LOW" if best_q >= 75 else "MEDIUM" if best_q >= 55 else "HIGH"
    return int(best_c), int(best_v), round(float(best_q), 2), risk

def preprocess_image(img_file):
    from PIL import Image
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    img       = Image.open(img_file).convert('RGB').resize((128, 128))
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def cnn_binary_predict(img_file):
    img_array  = preprocess_image(img_file)
    pred       = cnn_binary_model.predict(img_array, verbose=0)[0][0]
    # class indices: bad_weld=0, good_weld=1
    is_good    = pred > 0.5
    label      = 'Good Weld' if is_good else 'Bad Weld'
    confidence = float(pred * 100) if is_good else float((1 - pred) * 100)
    return label, round(confidence, 1), not is_good

def cnn_multi_predict(img_file):
    img_array  = preprocess_image(img_file)
    preds      = cnn_multi_model.predict(img_array, verbose=0)[0]
    class_idx  = int(np.argmax(preds))
    confidence = float(np.max(preds)) * 100
    label      = multi_labels[class_idx]
    is_defect  = label != 'Good Weld'
    return label, round(confidence, 1), is_defect

# -----------------------------------------------
# Routes
# -----------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_quality', methods=['POST'])
def predict_quality():
    try:
        data      = request.json
        material  = data['material']
        thickness = float(data['thickness'])
        current   = float(data['current'])
        voltage   = float(data['voltage'])
        quality, risk = svr_predict(material, thickness, current, voltage)
        return jsonify({'quality': quality, 'risk': risk})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/optimize', methods=['POST'])
def optimize():
    try:
        data      = request.json
        material  = data['material']
        thickness = float(data['thickness'])
        current   = float(data['current'])
        voltage   = float(data['voltage'])
        quality, risk = svr_predict(material, thickness, current, voltage)
        best_c, best_v, best_q, best_risk = svr_optimize(material, thickness)
        return jsonify({
            'current_quality' : quality,
            'current_risk'    : risk,
            'best_current'    : best_c,
            'best_voltage'    : best_v,
            'best_quality'    : best_q,
            'best_risk'       : best_risk,
            'improvement'     : round(best_q - quality, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/detect_defect', methods=['POST'])
def detect_defect():
    try:
        if not cnn_binary_loaded:
            return jsonify({'error': 'CNN Binary model not loaded'}), 500
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        img_file = request.files['image']
        img_bytes = img_file.read()
        import io
        label, confidence, is_defect = cnn_binary_predict(io.BytesIO(img_bytes))
        return jsonify({
            'label'      : label,
            'confidence' : confidence,
            'is_defect'  : is_defect,
            'message'    : '⚠️ Bad Weld Detected' if is_defect else '✅ Good Weld'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/classify_defect', methods=['POST'])
def classify_defect():
    try:
        if not cnn_multi_loaded:
            return jsonify({'error': 'CNN Multiclass model not loaded'}), 500
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        img_file  = request.files['image']
        img_bytes = img_file.read()
        import io
        label, confidence, is_defect = cnn_multi_predict(io.BytesIO(img_bytes))
        return jsonify({
            'label'      : label,
            'confidence' : confidence,
            'is_defect'  : is_defect,
            'message'    : f'⚠️ {label} Detected' if is_defect else '✅ Good Weld'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status')
def status():
    return jsonify({
        'svr_loaded'        : svr_loaded,
        'cnn_binary_loaded' : cnn_binary_loaded,
        'cnn_multi_loaded'  : cnn_multi_loaded
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)