import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix

from data_generator import generate_dataset
from model import SyndromeDecoderCNN
print("Starting program...")
def train(model, criterion, optimizer, train_loader, device):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs = inputs.to(device).float()
        labels = labels.to(device).long()
        optimizer.zero_grad()
        outputs = model(inputs)
        # outputs shape: [batch, n_qubits, num_classes]
        loss = 0
        for q in range(outputs.size(1)):
            loss += criterion(outputs[:,q,:], labels[:,q])
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(train_loader)

def evaluate(model, criterion, val_loader, device):
    model.eval()
    val_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device).float()
            labels = labels.to(device).long()
            outputs = model(inputs)
            loss = 0
            for q in range(outputs.size(1)):
                loss += criterion(outputs[:,q,:], labels[:,q])
            val_loss += loss.item()
            preds = torch.argmax(outputs, dim=2).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())
    avg_loss = val_loss / len(val_loader)
    preds_arr = np.vstack(all_preds)
    labels_arr = np.vstack(all_labels)
    accuracy_per_qubit = np.mean(preds_arr == labels_arr, axis=0)
    exact_match_acc = np.mean(np.all(preds_arr == labels_arr, axis=1))
    return avg_loss, accuracy_per_qubit, exact_match_acc, preds_arr, labels_arr

def print_confusion(preds, labels):
    n_qubits = preds.shape[1]
    for q in range(n_qubits):
        cm = confusion_matrix(labels[:,q], preds[:,q])
        print(f"Confusion matrix for qubit {q+1}:\n{cm}")

if __name__ == '__main__':
    # Hyperparameters
    n_qubits = 10
    n_samples = 100000
    p_x = 0.05
    p_z = 0.03
    batch_size = 512
    epochs = 30
    learning_rate = 1e-3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Generating dataset...")
    X, Y, stabilizers = generate_dataset(n_samples, n_qubits, p_x, p_z)

    # Shuffle and split
    perm = np.random.permutation(n_samples)
    X, Y = X[perm], Y[perm]
    split_train = int(0.8 * n_samples)
    split_val = int(0.9 * n_samples)

    X_train, Y_train = X[:split_train], Y[:split_train]
    X_val, Y_val = X[split_train:split_val], Y[split_train:split_val]
    X_test, Y_test = X[split_val:], Y[split_val:]

    # Convert to torch tensors and dataloaders
    from torch.utils.data import TensorDataset, DataLoader
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(Y_train)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(Y_val)), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test), torch.tensor(Y_test)), batch_size=batch_size, shuffle=False)

    print("Initializing model...")
    model = SyndromeDecoderCNN(syndrome_length=X.shape[1], n_qubits=n_qubits).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("Training...")
    for epoch in range(1, epochs+1):
        train_loss = train(model, criterion, optimizer, train_loader, device)
        val_loss, val_acc_qubits, val_exact_acc, _, _ = evaluate(model, criterion, val_loader, device)
        print(f"Epoch {epoch}/{epochs}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val Per-Qubit Accuracy={val_acc_qubits}, Val Exact Match={val_exact_acc:.4f}")

    print("Evaluating on test set...")
    test_loss, test_acc_qubits, test_exact_acc, test_preds, test_labels = evaluate(model, criterion, test_loader, device)
    print(f"Test loss={test_loss:.4f}, Test Per-Qubit Accuracy={test_acc_qubits}, Test Exact Match={test_exact_acc:.4f}")

    print_confusion(test_preds, test_labels)

    # Save the trained model
    torch.save(model.state_dict(), "syndrome_decoder_cnn.pt")
    print("Model saved as syndrome_decoder_cnn.pt")
