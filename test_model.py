import os
import random
import numpy as np
import torch
from PIL import Image

from dataset import load_data
from model import MNISTCNN

# Configuration
WEIGHTS_PATH = "mnist_cnn.pth"
SAMPLES_DIR = os.path.join("static", "samples")

def main():
    # 1. Load test dataset
    print("Loading test dataset...")
    _, _, x_test, y_test = load_data()
    
    # 2. Check if weights exist
    if not os.path.exists(WEIGHTS_PATH):
        print(f"Error: Model weights '{WEIGHTS_PATH}' not found. Please run train.py first.")
        return
        
    # 3. Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNISTCNN().to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()
    print("Model loaded successfully!")
    
    # 4. Create samples directory
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    
    # Clean up old samples
    for file in os.listdir(SAMPLES_DIR):
        if file.endswith(".png"):
            os.remove(os.path.join(SAMPLES_DIR, file))
            
    # 5. Select 10 random indices from test set
    random_indices = random.sample(range(len(x_test)), 10)
    print("\n--- Running Model Evaluation on 10 Random Samples ---")
    
    correct_count = 0
    
    for idx, sample_idx in enumerate(random_indices):
        img_array = x_test[sample_idx]
        actual_label = int(y_test[sample_idx])
        
        # Prepare tensor for prediction: shape [1, 1, 28, 28]
        img_tensor = torch.tensor(img_array[np.newaxis, np.newaxis, :, :]).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_label = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_label].item() * 100
            
        print(f"Sample {idx+1}: Actual Label: {actual_label} | Predicted: {predicted_label} ({confidence:.2f}% confidence)")
        if actual_label == predicted_label:
            correct_count += 1
            
        # Save sample image as PNG (scale back to 0-255 uint8)
        img_pil = Image.fromarray((img_array * 255.0).astype(np.uint8), mode='L')
        # Save with index and true label in name for frontend verification
        img_name = f"sample_{idx}_{actual_label}.png"
        img_pil.save(os.path.join(SAMPLES_DIR, img_name))
        
    print(f"\nAccuracy on these 10 random samples: {correct_count/10 * 100:.1f}%")
    print(f"Saved test samples to '{SAMPLES_DIR}/' for the web UI.")

if __name__ == "__main__":
    main()
