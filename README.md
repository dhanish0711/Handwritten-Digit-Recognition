# 🧠 NeuroDigit AI: Interactive Handwritten Digit Recognition

[![Python Version](https://img.shields.io/badge/Python-3.13%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/HTML)
[![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css3&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/CSS)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES6%2B-F7DF1E?style=flat-square&logo=javascript&logoColor=black)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![ChartJS](https://img.shields.io/badge/Chart.js-4.0%2B-FF6384?style=flat-square&logo=chartdotjs&logoColor=white)](https://www.chartjs.org/)

An interactive web dashboard showcasing real-time handwritten digit recognition using a 2D Convolutional Neural Network (CNN) built in PyTorch. The model is trained on the classic MNIST dataset and served via a Flask web server featuring a glassmorphic dashboard.

---

## 📋 Table of Contents
1. [Key Features](#-key-features)
2. [Pipeline Architecture](#-pipeline-architecture)
3. [Deep Learning Model Architecture](#-deep-learning-model-architecture)
4. [Mathematical Preprocessing Pipeline](#-mathematical-preprocessing-pipeline)
5. [Project Directory Layout](#-project-directory-layout)
6. [Installation & Setup](#-installation--setup)
7. [Running the Application](#-running-the-application)
8. [Authors & Credits](#-authors--credits)

---

## 🌟 Key Features

* **Interactive Canvas**: Draw numbers (0-9) directly onto a dark-slate digital canvas with custom brush sizes (supports touch events for tablets/mobiles).
* **Live Probability Distribution**: Displays dynamic horizontal progress bars indicating the network's confidence across all 10 possible classes.
* **"Model's Perspective" Debug View**: Renders the exact 28x28 pixel grid fed to the neural network in real-time, helping users visualize cropping, centering, and scaling.
* **Training Metrics Charts**: Shows interactive line graphs representing training and validation accuracy across epochs using Chart.js.
* **MNIST Test Gallery**: Includes a scrollable grid of real images from the MNIST test set that load onto the canvas and classify instantly when clicked.

---

## ⚙️ Pipeline Architecture

The system coordinates interactions between the user's canvas and the PyTorch classifier backend using the following workflow:

```mermaid
flowchart TD
    subgraph Client [Frontend UI]
        A["🎨 User Draws on Canvas (280x280)"]
        B["📂 Select MNIST Test Sample"]
        C["📤 Send Base64 Image string"]
        D["📊 Update Predictions & Probability Chart"]
        E["🔍 Render Model's Perspective (28x28 image)"]
    end

    subgraph Server [Flask API Backend]
        F["📥 Parse base64 JSON payload"]
        G["👤 Composite drawing over black background"]
        H["✂️ Crop to digit bounding box"]
        I["📐 Proportional resize (Longest side = 20px)"]
        J["🎯 Center inside 28x28 canvas"]
        K["⚡ Contrast stretching (Scale intensity to 0-1)"]
        L["💾 Save latest_preprocessed.png for UI"]
        M["🧠 Convert to PyTorch Tensor [1, 1, 28, 28]"]
    end

    subgraph Inference [PyTorch Core]
        N["🚀 Load weights (mnist_cnn.pth)"]
        O["🔬 CNN Forward Pass"]
        P["📈 Compute Softmax Confidence"]
    end

    A --> C
    B --> A
    C --> F
    F --> G --> H --> I --> J --> K
    K --> L --> E
    K --> M --> N --> O --> P
    P -->|Response JSON| D

    style Client fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#f8fafc
    style Server fill:#1e1e30,stroke:#7952e5,stroke-width:2px,color:#f8fafc
    style Inference fill:#0f0f15,stroke:#00f2fe,stroke-width:2px,color:#f8fafc
```

---

## 🧠 Deep Learning Model Architecture

The PyTorch neural network class `MNISTCNN` is designed specifically for feature extraction and spatial representation of handwritten symbols:

```text
Input: [1 Channel Grayscale Image (1 x 28 x 28)]
  │
  ├─► Convolutional Layer 1: 16 Filters (3x3 kernel, Padding 1) ──► Output: [16 x 28 x 28]
  ├─► Activation: ReLU
  ├─► Max Pooling 1: (2x2 kernel, Stride 2) ──────────────────────────► Output: [16 x 14 x 14]
  │
  ├─► Convolutional Layer 2: 32 Filters (3x3 kernel, Padding 1) ──► Output: [32 x 14 x 14]
  ├─► Activation: ReLU
  ├─► Max Pooling 2: (2x2 kernel, Stride 2) ──────────────────────────► Output: [32 x 7 x 7]
  │
  ├─► Flattening Layer ──────────────────────────────────────────────► Output: [1568]
  ├─► Fully Connected (Dense) Layer 1: 128 Neurons
  ├─► Activation: ReLU + Dropout Regularization (Rate: 25%)
  │
  └─► Output (Fully Connected) Layer: 10 Neurons (Digits 0-9) ─────────► Output: [10 class logits]
```

### Model Metrics (MNIST test set)
* **Training Epochs**: 5
* **Epoch Training Time**: ~90s (on CPU)
* **Final Validation Loss**: `0.0356`
* **Final Validation Accuracy**: **`98.81%`**

---

## 📐 Mathematical Preprocessing Pipeline

To ensure custom mouse drawings match the statistical properties of the MNIST dataset, we apply the following mathematical transformations on the input canvas image:

1. **Bounding Box Isolation**:
   The canvas bounding box \(B\) of the drawing is isolated using non-zero pixel coordinates:
   \[
   B = (x_{min}, y_{min}, x_{max}, y_{max})
   \]

2. **Proportional Rescaling**:
   The cropped digit is scaled to fit within a \(20 \times 20\) bounding box. The scale factor \(s\) is determined as:
   \[
   s = \frac{20}{\max(w, h)} \quad \text{where} \quad w = x_{max} - x_{min}, \,\, h = y_{max} - y_{min}
   \]
   The new dimensions become:
   \[
   w_{new} = \text{round}(w \cdot s), \quad h_{new} = \text{round}(h \cdot s)
   \]

3. **Centering**:
   The rescaled digit is pasted into the center of a new black \(28 \times 28\) grid. The centering offset coordinates are calculated as:
   \[
   x_{offset} = \left\lfloor \frac{28 - w_{new}}{2} \right\rfloor, \quad y_{offset} = \left\lfloor \frac{28 - h_{new}}{2} \right\rfloor
   \]

4. **Contrast Normalization**:
   To ensure consistent drawing brightness, pixel intensity values \(I(i, j)\) are stretched to span the full \([0, 1.0]\) range:
   \[
   I_{norm}(i, j) = \frac{I(i, j) - \min(I)}{\max(I) - \min(I)}
   \]

---

## 📂 Project Directory Layout

```text
├── static/                      # Static assets served by Flask
│   ├── samples/                 # Exported real MNIST sample PNGs for testing
│   ├── index.html               # Dashboard HTML structure
│   ├── style.css                # Glassmorphic dark mode styling
│   ├── script.js                # Canvas logic, Chart.js graphs, fetch APIs
│   └── latest_preprocessed.png    # Preprocessed debug view image (AI Perspective)
├── .gitignore                   # Git exclusion rules
├── dataset.py                   # MNIST download and normalization routines
├── model.py                     # PyTorch MNISTCNN model class
├── train.py                     # PyTorch network training script
├── test_model.py                # Visual evaluations and PNG exporter
├── app.py                       # Flask server and inference routing
├── mnist.npz                    # Cached MNIST dataset file (compressed numpy)
├── mnist_cnn.pth                # Pre-trained CNN weights
├── training_history.json        # Training log statistics
└── README.md                    # Detailed documentation
```

---

## 🛠️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/dhanish0711/handwritten-digit-recognition.git
   cd handwritten-digit-recognition
   ```

2. **Install Dependencies**:
   Ensure Python 3.10+ is installed, then run:
   ```bash
   pip install torch numpy pillow flask flask-cors matplotlib
   ```

---

## 🚀 Running the Application

1. **(Optional) Train the Neural Network**:
   If you want to train the model from scratch, execute:
   ```bash
   python train.py
   ```
   *This saves the weights to `mnist_cnn.pth` and writes logs to `training_history.json`.*

2. **Generate Gallery Samples**:
   Run the evaluation script to populate the frontend sample gallery:
   ```bash
   python test_model.py
   ```

3. **Start the Flask Web App**:
   Run the server:
   ```bash
   python app.py
   ```
   The application will boot up at **[http://127.0.0.1:5000](http://127.0.0.1:5000)**.

---

## 👨‍💻 Authors & Credits

Made with ❤️ by [Dhanish Ladwani](https://github.com/dhanish0711/)
