import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
import numpy as np
from src.utils.logger import get_logger
from .vqc import VariationalQuantumCircuit

logger = get_logger(__name__)

class HybridQuantumModel(nn.Module):
    """
    The complete Hybrid Quantum-Classical Neural Network.
    
    Architecture Flow:
    1. Classical Input Layer: Compresses/Expands high-dimensional climate features to match the number of qubits.
    2. Quantum Layer: The Variational Quantum Circuit (VQC) that processes the features in Hilbert space.
    3. Classical Output Layer: Maps the quantum expectation values to the final disaster probability.
    """
    def __init__(self, input_dim: int, num_qubits: int, num_layers: int, num_classes: int = 1, entanglement: str = 'basic'):
        super(HybridQuantumModel, self).__init__()
        
        self.num_qubits = num_qubits
        
        # 1. Classical Input Layer
        self.cl_in = nn.Linear(input_dim, num_qubits)
        # We use a Sigmoid scaled by pi to ensure values fall strictly into [0, pi]
        # This is a critical requirement for PennyLane's AngleEmbedding.
        self.bound = nn.Sigmoid() 
        
        # 2. Quantum Layer
        self.vqc = VariationalQuantumCircuit(num_qubits, num_layers, entanglement)
        circuit = self.vqc.build_circuit()
        weight_shape = self.vqc.get_weight_shape()
        
        # TorchLayer wraps the PennyLane QNode so PyTorch treats it just like any other nn.Module
        weight_shapes = {"weights": weight_shape}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
        
        # 3. Classical Output Layer
        self.cl_out = nn.Linear(num_qubits, num_classes)
        
        # Sigmoid for binary classification (Flood vs No Flood)
        # Softmax for multi-class classification
        self.activation = nn.Sigmoid() if num_classes == 1 else nn.Softmax(dim=1)
        
        logger.info(f"Initialized HybridQuantumModel (Input: {input_dim}, Qubits: {num_qubits}, Classes: {num_classes})")

    def forward(self, x):
        # Classical compression
        x = self.cl_in(x)
        # Scale to [0, pi] for angle embedding
        x = self.bound(x) * np.pi 
        
        # Quantum processing (returns expected values from -1 to 1)
        x = self.qlayer(x)
        
        # Classical classification
        x = self.cl_out(x)
        return self.activation(x)

class HybridTrainer:
    """Handles the PyTorch training and evaluation loop for the Hybrid Model."""
    def __init__(self, model: nn.Module, learning_rate: float = 0.01):
        self.model = model
        # Binary Cross Entropy for Flood vs No Flood
        self.criterion = nn.BCELoss() if model.cl_out.out_features == 1 else nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
    def train(self, X_train: torch.Tensor, y_train: torch.Tensor, epochs: int = 20, batch_size: int = 32):
        self.model.train()
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        logger.info(f"Starting hybrid training for {epochs} epochs...")
        for epoch in range(epochs):
            running_loss = 0.0
            for batch_X, batch_y in loader:
                self.optimizer.zero_grad()
                
                # Forward pass through Classical -> Quantum -> Classical
                outputs = self.model(batch_X)
                if self.model.cl_out.out_features == 1:
                    outputs = outputs.squeeze()
                    batch_y = batch_y.float()
                
                # Loss and backpropagation (PyTorch automatically differentiates through PennyLane!)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item() * batch_X.size(0)
                
            epoch_loss = running_loss / len(loader.dataset)
            logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")
            
    def predict(self, X_test: torch.Tensor) -> np.ndarray:
        """Returns binary or class predictions."""
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_test)
            if self.model.cl_out.out_features == 1:
                preds = (outputs.squeeze() > 0.5).int()
            else:
                preds = torch.argmax(outputs, dim=1)
        return preds.numpy()
        
    def predict_proba(self, X_test: torch.Tensor) -> np.ndarray:
        """Returns the probability of the disaster occurring."""
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(X_test)
        return outputs.numpy()
