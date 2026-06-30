import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt

from dataset import load_data
from model import MNISTCNN

# Configuration
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_PATH = "mnist_cnn.pth"
HISTORY_PATH = "training_history.json"

def main():
    print(f"Using device: {DEVICE}")
    
    # 1. Load MNIST dataset
    print("Loading dataset...")
    x_train, y_train, x_test, y_test = load_data()
    
    # Reshape images to [N, C, H, W] for PyTorch Conv2D
    x_train = x_train[:, np.newaxis, :, :]
    x_test = x_test[:, np.newaxis, :, :]
    
    # Convert numpy arrays to PyTorch Tensors
    x_train_tensor = torch.tensor(x_train)
    y_train_tensor = torch.tensor(y_train)
    x_test_tensor = torch.tensor(x_test)
    y_test_tensor = torch.tensor(y_test)
    
    # Create DataLoaders
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(x_test_tensor, y_test_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 2. Instantiate model, loss, optimizer
    model = MNISTCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Track statistics
    history = {
        "epochs": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "training_time_seconds": 0.0
    }
    
    print("Starting training...")
    start_time = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        # Training Phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()
            
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100
        
        # Validation/Testing Phase
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                running_val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total_val += targets.size(0)
                correct_val += predicted.eq(targets).sum().item()
                
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = (correct_val / total_val) * 100
        
        # Log epoch info
        print(f"Epoch {epoch}/{EPOCHS} - "
              f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.2f}%")
        
        history["epochs"].append(epoch)
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
    total_time = time.time() - start_time
    history["training_time_seconds"] = round(total_time, 2)
    print(f"Training completed in {total_time:.2f} seconds.")
    
    # 3. Save weights and history
    torch.save(model.state_dict(), WEIGHTS_PATH)
    print(f"Model weights saved to {WEIGHTS_PATH}")
    
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"Training history saved to {HISTORY_PATH}")
    
    # 4. Generate & save simple plots
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(history["epochs"], history["train_loss"], label="Train Loss", marker='o')
    plt.plot(history["epochs"], history["val_loss"], label="Val Loss", marker='s')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.grid(True)
    plt.legend()
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history["epochs"], history["train_acc"], label="Train Acc", marker='o')
    plt.plot(history["epochs"], history["val_acc"], label="Val Acc", marker='s')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Curves")
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("metrics_plot.png")
    print("Saved training progress plot to metrics_plot.png")

if __name__ == "__main__":
    main()
