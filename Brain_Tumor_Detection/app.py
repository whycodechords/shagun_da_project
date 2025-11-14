import os
import sys
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for web servers
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries
import io
import base64
from PIL import Image

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMAGE_SIZE = 128
CLASS_LABELS = ['pituitary', 'notumor', 'glioma', 'meningioma']

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB Max upload size

# Ensure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load model once at startup
model = load_model('model (1).h5')

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_path):
    img = load_img(img_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict(img_path):
    img_array = preprocess_image(img_path)
    preds = model.predict(img_array)[0]
    pred_class_idx = np.argmax(preds)
    pred_class_label = CLASS_LABELS[pred_class_idx]
    confidence = preds[pred_class_idx]
    return pred_class_label, confidence, preds

def generate_lime_explanation(img_path, pred_class_idx):
    # Load image as numpy array
    image = Image.open(img_path).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = np.array(image) / 255.0

    def predict_fn(images):
        images = np.array(images)
        return model.predict(images)

    explainer = lime_image.LimeImageExplainer()

    # Suppress LIME's progress/tqdm output
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, "w")
    try:
        explanation = explainer.explain_instance(
            img_array.astype('double'),
            predict_fn,
            top_labels=4,
            hide_color=None,
            num_samples=2000
        )
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout

    temp, mask = explanation.get_image_and_mask(
        label=pred_class_idx,
        positive_only=True,
        hide_rest=False,
        num_features=10,
        min_weight=0.05
    )

    # Overlay boundaries on original image (yellow)
    img_bound = mark_boundaries(img_array, mask, color=(1,1,0))

    # Convert matplotlib image to base64 for embedding
    fig, ax = plt.subplots(figsize=(6,6))
    ax.imshow(img_bound)
    ax.axis('off')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.getvalue()
    img_b64 = base64.b64encode(img_bytes).decode('utf-8')
    return img_b64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_and_predict():
    # Check if an image file was uploaded
    if 'image' not in request.files:
        return redirect(url_for('index'))

    file = request.files['image']

    if file.filename == '':
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)
        
        pred_label, confidence, all_preds = predict(save_path)

        return render_template('prediction.html',
                               filename=filename,
                               pred_label=pred_label.capitalize(),
                               confidence=round(confidence * 100, 2),
                               class_labels=CLASS_LABELS,
                               confidences=[round(p * 100, 2) for p in all_preds])
    else:
        return redirect(url_for('index'))

@app.route('/explanation/<filename>/<pred_label>')
def lime_explanation(filename, pred_label):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        return redirect(url_for('index'))

    if pred_label.lower() not in CLASS_LABELS:
        return redirect(url_for('index'))

    pred_class_idx = CLASS_LABELS.index(pred_label.lower())

    lime_img_b64 = generate_lime_explanation(filepath, pred_class_idx)

    return render_template('explanation.html',
                           lime_img_b64=lime_img_b64,
                           filename=filename)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=True,port=5002)