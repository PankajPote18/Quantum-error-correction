import torch
import torch.nn as nn
import torch.nn.functional as F

class SyndromeDecoderCNN(nn.Module):
    def __init__(self, syndrome_length, n_qubits, num_classes=4):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * syndrome_length, 256)
        self.fc2 = nn.Linear(256, n_qubits * num_classes)
        self.n_qubits = n_qubits
        self.num_classes = num_classes

    def forward(self, x):
        # x shape: [batch_size, syndrome_length]
        x = x.unsqueeze(1)  # add channel dimension: [batch_size, 1, syndrome_length]
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)  # flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        # reshape output to [batch_size, n_qubits, num_classes]
        x = x.view(-1, self.n_qubits, self.num_classes)
        return x
