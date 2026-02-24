import os
import sqlite3
import numpy as np
import tensorflow as tf
import gc
from flask import Flask, render_template, request, make_response
from tensorflow.keras.preprocessing import image
from io import BytesIO
from xhtml2pdf import pisa
from disease_info import disease_details 
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import tempfile

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global model - loaded once
MODEL_PATH = 'model_final.h5'
model = None

CLASS_NAMES = [
    "Bacterial Leaf Blight", 
    "Brown Spot", 
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", 
    "Corn_(maize)___Common_rust_", 
    "Corn_(maize)___Northern_Leaf_Blight", 
    "Corn_(maize)___healthy", 
    "Healthy Rice Leaf", 
    "Leaf Blast", 
    "Leaf scald", 
    "Pepper,_bell___Bacterial_spot", 
    "Pepper,_bell___healthy", 
    "Potato___Early_blight", 
    "Potato___Late_blight", 
    "Potato___healthy", 
    "Sheath Blight", 
    "Tomato___Bacterial_spot", 
    "Tomato___Early_blight", 
    "Tomato___Late_blight", 
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", 
    "Tomato___healthy" 
]

def init_db():
    conn = sqlite3.connect('history.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, image_path TEXT, 
                  label TEXT, confidence REAL, date DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

def load_model_safely():
    """Load model with proper configuration to prevent memory issues"""
    global model
    try:
        if model is None:
            config = tf.compat.v1.ConfigProto()
            config.gpu_options.allow_growth = True  # Don't allocate all GPU memory
            session = tf.compat.v1.Session(config=config)
            tf.compat.v1.keras.backend.set_session(session)
            model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        print(f"Model loading error: {e}")
        return None

init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400
    
    file = request.files['file']
    selected_crop = request.form.get('crop_type', 'all')
    
    if file.filename == '':
        return "No file selected", 400
    
    # Use temporary file - auto cleanup
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
        file.save(temp_file.name)
        filepath = temp_file.name
    
    model = load_model_safely()
    if model is None:
        try:
            os.unlink(filepath)
        except:
            pass
        return "Model loading failed", 500
    
    try:
        # Image preprocessing with proper memory handling
        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Predict on CPU to avoid GPU memory accumulation
        with tf.device('/CPU:0'):
            tf.keras.backend.set_learning_phase(0)  # Inference mode
            predictions_raw = model.predict(img_array, verbose=0)[0]
        
        # Filter logic
        if selected_crop != 'all':
            mask = np.array([1.0 if selected_crop.lower() in name.lower() else 0.0 for name in CLASS_NAMES])
            filtered_scores = predictions_raw * mask
            
            if np.max(filtered_scores) > 0:
                prediction_idx = np.argmax(filtered_scores)
            else:
                prediction_idx = np.argmax(predictions_raw)
        else:
            prediction_idx = np.argmax(predictions_raw)
        
        prediction = CLASS_NAMES[prediction_idx]
        confidence = round(float(predictions_raw[prediction_idx]) * 100, 2)
        
        # Database save
        info = disease_details.get(prediction, {"title": prediction})
        conn = sqlite3.connect('history.db')
        c = conn.cursor()
        c.execute("INSERT INTO predictions (image_path, label, confidence) VALUES (?, ?, ?)", 
                  (filepath, prediction, confidence))
        report_id = c.lastrowid
        conn.commit()
        conn.close()
        
        return render_template("result.html", 
                              prediction=prediction, 
                              confidence=confidence, 
                              image_path=filepath.replace('\\', '/'), 
                              info=info, 
                              report_id=report_id)
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return f"Prediction failed: {str(e)}", 500
    
    finally:
        # CRITICAL: Comprehensive cleanup
        cleanup_resources()
        # Remove temp file
        try:
            os.unlink(filepath)
        except:
            pass

def cleanup_resources():
    """Complete memory cleanup after each prediction"""
    # Clear all local variables that hold tensors
    try:
        # Clear Keras backend completely
        tf.keras.backend.clear_session()
        # Reset default graph
        tf.compat.v1.reset_default_graph()
        # Force garbage collection
        gc.collect()
        # Clear TF memory
        if tf.__version__.startswith('2'):
            tf.compat.v1.keras.backend.clear_session()
    except:
        pass

@app.route('/history')
def history():
    conn = sqlite3.connect('history.db')
    c = conn.cursor()
    c.execute("SELECT * FROM predictions ORDER BY date DESC LIMIT 50")  # Limit results
    data = c.fetchall()
    conn.close()
    return render_template('history.html', history=data)

@app.route('/download_report/<int:id>')
def download_report(id):
    conn = sqlite3.connect('history.db')
    c = conn.cursor()
    c.execute("SELECT * FROM predictions WHERE id=?", (id,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        return "Report Not Found", 404
    
    prediction = row[2]
    confidence = row[3]
    info = disease_details.get(prediction, {})
    
    html = f"""
    <html>
    <head><title>Plant Disease Report #{id}</title></head>
    <body>
        <h1>{prediction}</h1>
        <p><strong>Confidence:</strong> {confidence}%</p>
        <p><strong>Date:</strong> {row[4]}</p>
        {info.get('description', '')}
    </body>
    </html>
    """
    
    pdf_out = BytesIO()
    pisa.CreatePDF(BytesIO(html.encode("UTF-8")), dest=pdf_out)
    response = make_response(pdf_out.getvalue())
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'attachment; filename=report_{id}.pdf'
    return response

@app.route('/encyclopedia')
def encyclopedia():
    return render_template('encyclopedia.html', diseases=disease_details)

@app.route('/clear_cache', methods=['POST'])
def clear_cache():
    """Manual cache clearing endpoint for testing"""
    cleanup_resources()
    gc.collect()
    return "Cache cleared successfully"

if __name__ == '__main__':
    # Create uploads folder if needed
    os.makedirs('static/uploads', exist_ok=True)
    
    # Load model safely at startup
    print("Loading model...")
    load_model_safely()
    print("Model loaded successfully!")
    
    app.run(debug=False, threaded=True)  # debug=False prevents memory leaks
