import os
import urllib.request
import numpy as np

DATASET_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
LOCAL_PATH = "mnist.npz"

def download_dataset():
    """Downloads the MNIST dataset from GCP storage mirror if not present locally."""
    if not os.path.exists(LOCAL_PATH):
        print(f"Downloading MNIST dataset from {DATASET_URL}...")
        try:
            urllib.request.urlretrieve(DATASET_URL, LOCAL_PATH)
            print("Download completed successfully!")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e

def load_data():
    """Loads, normalizes, and returns the MNIST dataset."""
    download_dataset()
    
    with np.load(LOCAL_PATH) as data:
        # Normalize pixel values from [0, 255] to [0.0, 1.0]
        x_train = data['x_train'].astype(np.float32) / 255.0
        y_train = data['y_train'].astype(np.int64)
        x_test = data['x_test'].astype(np.float32) / 255.0
        y_test = data['y_test'].astype(np.int64)
        
    return x_train, y_train, x_test, y_test

if __name__ == "__main__":
    # Test dataset download and loading
    x_train, y_train, x_test, y_test = load_data()
    print("Dataset loaded successfully!")
    print(f"Train shapes: {x_train.shape}, {y_train.shape}")
    print(f"Test shapes: {x_test.shape}, {y_test.shape}")
