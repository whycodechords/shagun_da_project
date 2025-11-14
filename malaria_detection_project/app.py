import os
import uuid
import cv2
import numpy as np
import tensorflow as tf
import shap
import lime
from lime import lime_image
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
from flask import Flask, request, render_template, jsonify, url_for
from tensorflow.keras.models import load_model

# --- Configuration & Initialization ----------------------------------

# Set Matplotlib to use a non-interactive backend (crucial for web servers)
import matplotlib
matplotlib.use('Agg')

app = Flask(__name__)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'effnetb0_finetuned.h5')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
EXPLANATION_FOLDER = os.path.join(BASE_DIR, 'static', 'explanations')

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(EXPLANATION_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['EXPLANATION_FOLDER'] = EXPLANATION_FOLDER

# Load the trained model globally on startup
print("Loading TensorFlow model... This may take a moment.")
try:
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Please ensure 'effnetb0_finetuned.h5' is in the 'model/' directory.")
    model = None

IMG_SIZE = (224, 224)
CLASS_NAMES = ['Parasitized', 'Uninfected'] # Note: 0 = Parasitized, 1 = Uninfected (based on your code)


# --- Helper Functions ------------------------------------------------

def preprocess_image(img_path):
    """Loads and preprocesses an image for model prediction."""
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, IMG_SIZE)
    img_array = np.expand_dims(img_resized, axis=0)
    img_preprocessed = tf.keras.applications.efficientnet.preprocess_input(img_array)
    return img_resized, img_preprocessed

def generate_unique_filename(folder, extension='.png'):
    """Generates a unique filename to avoid caching issues."""
    filename = str(uuid.uuid4()) + extension
    return os.path.join(folder, filename), filename


# --- LIME Explanation Function ---------------------------------------

def get_lime_explanation(image_rgb, num_samples=1000):
    """
    Generates a LIME explanation for the model and saves it to a file.
    Returns the URL path to the saved image.
    """
    if model is None:
        return None

    print("⏳ LIME is running its perturbations...")
    
    def lime_predict_fn(images):
        """Wrapper for LIME's classifier function."""
        # LIME provides images in a batch, resize and preprocess them
        images_processed = np.array([cv2.resize(im, IMG_SIZE) for im in images]).astype(np.float32)
        images_processed = tf.keras.applications.efficientnet.preprocess_input(images_processed)
        
        # Predict
        probs = model.predict(images_processed, verbose=0)
        
        # LIME expects probabilities for *all* classes
        # Our model outputs 1 prob (Uninfected). We need [P(Parasitized), P(Uninfected)]
        return np.concatenate([1 - probs, probs], axis=1)

    explainer = lime_image.LimeImageExplainer()
    
    # Explain the instance
    explanation = explainer.explain_instance(
        image_rgb,
        classifier_fn=lime_predict_fn,
        top_labels=2,
        hide_color=0,
        num_samples=num_samples
    )

    # Get the explanation for the top class (the one predicted)
    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=10, # Show top 10 features
        hide_rest=False
    )
    
    img_boundry = mark_boundaries(temp / 255.0, mask)

    # Save the explanation image
    save_path, filename = generate_unique_filename(app.config['EXPLANATION_FOLDER'])
    plt.imsave(save_path, img_boundry)
    
    print(f"✅ LIME explanation saved to {filename}")
    return url_for('static', filename=f'explanations/{filename}')


# --- SHAP Explanation Function ---------------------------------------

def get_shap_explanation(image_rgb):
    """
    Generates a SHAP explanation for the model and saves it to a file.
    Returns the URL path to the saved image.
    """
    if model is None:
        return None

    print("⏳ SHAP is running its analysis...")

    # Preprocess the single image for SHAP
    img_preprocessed = tf.keras.applications.efficientnet.preprocess_input(np.expand_dims(image_rgb.copy(), axis=0))

    def silent_model_predict(images):
        """Model prediction wrapper for SHAP, suppressing verbose output."""
        return model.predict(images, verbose=0)

    # Create the masker and explainer
    # We blur the image for masking, 'blur(128,128)' is a good default
    masker = shap.maskers.Image("blur(128,128)", image_rgb.shape)
    explainer = shap.Explainer(silent_model_predict, masker)

    # Generate SHAP values
    shap_values = explainer(img_preprocessed)

    # Plot and save the SHAP explanation
    # Create a new figure
    plt.figure()
    # Plot SHAP values. We use -shap_img_preprocessed to see the original image.
    shap.plots.image(shap_values, -img_preprocessed, show=False)
    
    # Save the plot
    save_path, filename = generate_unique_filename(app.config['EXPLANATION_FOLDER'])
    plt.savefig(save_path, bbox_inches='tight')
    plt.close() # Close the figure to free up memory

    print(f"✅ SHAP explanation saved to {filename}")
    return url_for('static', filename=f'explanations/{filename}')


# --- Flask Routes ----------------------------------------------------

@app.route('/')
def index():
    """Renders the homepage."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image upload, prediction, and renders the result page."""
    if model is None:
        return "Model not loaded. Please check server logs.", 500

    if 'file' not in request.files:
        return "No file part", 400
    
    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400

    if file:
        # Save the uploaded file
        save_path, filename = generate_unique_filename(app.config['UPLOAD_FOLDER'])
        file.save(save_path)
        
        # Preprocess the image
        img_resized_224, img_preprocessed = preprocess_image(save_path)

        # Get prediction
        pred_prob = model.predict(img_preprocessed, verbose=0)[0][0] # Get the single prob output

        # Determine label and confidence
        if pred_prob >= 0.5:
            label = "Uninfected"
            confidence = pred_prob
        else:
            label = "Parasitized"
            confidence = 1 - pred_prob

        # Pass results to the template
        return render_template('result.html',
                               prediction=label,
                               confidence=f"{confidence*100:.2f}",
                               image_path=url_for('static', filename=f'uploads/{filename}'),
                               original_image_path=save_path # Pass the server path for XAI
                              )

@app.route('/explain', methods=['POST'])
def explain():
    """Handles AJAX requests for LIME/SHAP explanations."""
    data = request.get_json()
    if not data or 'type' not in data or 'image_path' not in data:
        return jsonify({'error': 'Invalid request'}), 400

    explanation_type = data['type']
    original_image_path = data['image_path'] # This is the server path, e.g., '.../static/uploads/...'

    try:
        # Load the original (non-preprocessed) 224x224 image
        img = cv2.imread(original_image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, IMG_SIZE)

        explanation_url = None
        if explanation_type == 'lime':
            explanation_url = get_lime_explanation(img_resized.copy())
        elif explanation_type == 'shap':
            explanation_url = get_shap_explanation(img_resized.copy())
        
        if explanation_url:
            return jsonify({'explanation_image_url': explanation_url})
        else:
            return jsonify({'error': 'Failed to generate explanation'}), 500

    except Exception as e:
        print(f"❌ Error during explanation: {e}")
        return jsonify({'error': str(e)}), 500


# --- Run the App -----------------------------------------------------

if __name__ == '__main__':
    app.run(debug=True,port=5001)