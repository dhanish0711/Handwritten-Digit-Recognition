import torch
import torch.nn as nn
import torch.nn.functional as F

class MNISTCNN(nn.Module):
    """
    A simple yet powerful Convolutional Neural Network (CNN) for MNIST classification.
    Achieves >98% accuracy on CPU/GPU in a few epochs.
    """
    def __init__(self):
        super(MNISTCNN, self).__init__()
        # Conv block 1: Input (1, 28, 28) -> Output (16, 28, 28)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        # Conv block 2: Input (16, 14, 14) -> Output (32, 14, 14)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        
        # Max pooling reduces spatial size by half (2x2 kernel, stride 2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers
        # After two poolings, 28x28 becomes 14x14 then 7x7. Channels = 32
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10) # 10 digit classes (0-9)
        
        # Dropout to prevent overfitting
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        # Forward pass through conv1 + relu + pool -> output size (16, 14, 14)
        x = self.pool(F.relu(self.conv1(x)))
        # Forward pass through conv2 + relu + pool -> output size (32, 7, 7)
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten the feature maps into a 1D vector
        x = x.view(-1, 32 * 7 * 7)
        
        # Fully connected layer + ReLU + Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        # Output logits
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    # Test network dimensions with dummy input
    model = MNISTCNN()
    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)
    print("CNN Architecture initialized successfully!")
    print("Output tensor shape:", output.shape)
