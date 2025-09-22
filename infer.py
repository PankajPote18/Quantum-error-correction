import torch
import numpy as np
from model import SyndromeDecoderCNN
from data_generator import generate_1d_stabilizers, PAULIS

def load_model(path, syndrome_length, n_qubits, device):
    model = SyndromeDecoderCNN(syndrome_length, n_qubits)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_errors(model, syndromes, device):
    with torch.no_grad():
        inputs = torch.tensor(syndromes).float().to(device)
        outputs = model(inputs)
        preds = torch.argmax(outputs, dim=2).cpu().numpy()
    return preds

def notify_errors(preds):
    for sample_idx, pred in enumerate(preds):
        print(f"Sample {sample_idx + 1} error corrections:")
        for qubit_idx, err_code in enumerate(pred):
            print(f"  Qubit {qubit_idx + 1}: {PAULIS[err_code]}")
        print()

if __name__ == "__main__":
    n_qubits = 10
    n_samples = 5  # number of syndrome samples to test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate dummy syndromes (or load real ones)
    p_x, p_z = 0.05, 0.03
    _, _, stabilizers = generate_1d_stabilizers(n_qubits), None, None
    # For simplicity, generate dataset to get test syndromes for demo
    from data_generator import generate_dataset
    X, Y, _ = generate_dataset(n_samples, n_qubits, p_x, p_z)
    
    model = load_model("syndrome_decoder_cnn.pt", syndrome_length=X.shape[1], n_qubits=n_qubits, device=device)
    
    preds = predict_errors(model, X, device=device)
    
    notify_errors(preds)
