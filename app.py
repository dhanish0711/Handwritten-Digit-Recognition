import os
import io
import base64
import json
import numpy as np
import torch
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from model import MNISTCNN

app = Flask(__name__, static_folder="static")
CORS(app) # Enable Cross-Origin Resource Sharing

# Configuration
WEIGHTS_PATH = "mnist_cnn.pth"
HISTORY_PATH = "training_history.json"
SAMPLES_DIR = os.path.join("static", "samples")

# Global variables for model and device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None

def init_model():
    """Initializes and loads the trained PyTorch model."""
    global model
    if not os.path.exists(WEIGHTS_PATH):
        print(f"Warning: '{WEIGHTS_PATH}' not found. UI will load, but predictions will fail until model is trained.")
        return
        
    model = MNISTCNN().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()
    print("PyTorch model loaded and ready for inference!")

# Route to serve the main HTML page
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

# Route to serve other static files (CSS, JS, images)
@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(app.static_folder, path)

# API endpoint: Predict digit from base64 image
@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        # Try to load if not loaded yet
        init_model()
        if model is None:
            return jsonify({"error": "Model not trained yet. Please run train.py first."}), 500
            
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"error": "No image data provided"}), 400
            
        # Parse base64 image string
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1] # strip data:image/png;base64, header
            
        image_bytes = base64.b64decode(image_data)
        
        # Load image via PIL
        img = Image.open(io.BytesIO(image_bytes))
        
        # Ensure RGBA to handle transparency correctly
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
            
        # Create solid black background to composite overlay drawing
        # MNIST is white digit on black background
        bg = Image.new('RGBA', img.size, (0, 0, 0, 255))
        composite = Image.alpha_composite(bg, img).convert('L')
        
        # Check if user actually drew anything (check bounding box of non-zero pixels)
        bbox = composite.getbbox()
        if bbox is None:
            return jsonify({"prediction": None, "confidence": 0, "probabilities": [0]*10, "warning": "Canvas is blank. Draw something first!"})

        # Crop to the bounding box of the drawn digit
        cropped = composite.crop(bbox)
        
        # Scale the cropped image maintaining aspect ratio so its longest side is 20px
        w, h = cropped.size
        if w > h:
            new_w = 20
            new_h = int(round(h * 20.0 / w))
            new_h = max(1, new_h)
        else:
            new_h = 20
            new_w = int(round(w * 20.0 / h))
            new_w = max(1, new_w)
            
        resized_img = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Center the 20x20 resized digit inside a black 28x28 image
        final_img = Image.new('L', (28, 28), 0)
        x_offset = (28 - new_w) // 2
        y_offset = (28 - new_h) // 2
        final_img.paste(resized_img, (x_offset, y_offset))
        
        # Convert to numpy array & normalize contrast (stretch to full 0.0 - 1.0 range)
        img_array = np.array(final_img).astype(np.float32)
        max_val = np.max(img_array)
        if max_val > 0:
            img_array = img_array / max_val
            
        # Save preprocessed image for UI debugging
        processed_pil = Image.fromarray((img_array * 255.0).astype(np.uint8), mode='L')
        processed_pil.save(os.path.join(app.static_folder, "latest_preprocessed.png"))
        
        # Convert to torch tensor with shape [1, 1, 28, 28] (batch_size, channels, height, width)
        tensor_img = torch.tensor(img_array[np.newaxis, np.newaxis, :, :]).to(device)
        
        # Run model inference
        with torch.no_grad():
            outputs = model(tensor_img)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
        predicted_label = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_label])
        
        return jsonify({
            "prediction": predicted_label,
            "confidence": confidence,
            "probabilities": [float(p) for p in probabilities]
        })
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": str(e)}), 500

# API endpoint: Get training history metrics
@app.route('/metrics', methods=['GET'])
def get_metrics():
    if not os.path.exists(HISTORY_PATH):
        return jsonify({"error": "Training history not found. Train the model first."}), 404
        
    try:
        with open(HISTORY_PATH, 'r') as f:
            history = json.load(f)
        return jsonify(history)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# API endpoint: Get list of test samples
@app.route('/samples', methods=['GET'])
def get_samples():
    if not os.path.exists(SAMPLES_DIR):
        return jsonify([])
        
    try:
        files = [f for f in os.listdir(SAMPLES_DIR) if f.endswith(".png")]
        # Sort files to maintain clean order
        files.sort()
        return jsonify(files)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    init_model()
    print("Starting Flask server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)
