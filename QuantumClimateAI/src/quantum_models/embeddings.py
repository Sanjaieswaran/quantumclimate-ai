import pennylane as qml
import numpy as np
from src.utils.logger import get_logger

logger = get_logger(__name__)

class QuantumEmbeddings:
    """
    Provides standard Quantum Feature Maps (Embeddings) using PennyLane.
    These embeddings are responsible for the critical task of mapping 
    classical climate features into quantum states within a Hilbert space.
    """
    
    @staticmethod
    def angle_embedding(features: np.ndarray, rotation: str = 'Y'):
        """
        Encodes N classical features into the rotation angles of N qubits.
        Features must be scaled between 0 and pi (handled by our Quantum DataPreprocessor).
        
        Mathematical concept: |psi> = R_y(x_1)|0> (x) R_y(x_2)|0> ... (x) R_y(x_n)|0>
        
        Args:
            features: 1D array of size N (number of features).
            rotation: The rotation axis ('X', 'Y', or 'Z').
        """
        wires = range(features.shape[-1])
        if rotation == 'X':
            qml.AngleEmbedding(features=features, wires=wires, rotation='X')
        elif rotation == 'Y':
            qml.AngleEmbedding(features=features, wires=wires, rotation='Y')
        elif rotation == 'Z':
            qml.AngleEmbedding(features=features, wires=wires, rotation='Z')
        else:
            raise ValueError("Rotation must be 'X', 'Y', or 'Z'")

    @staticmethod
    def amplitude_embedding(features: np.ndarray, num_qubits: int, normalize: bool = True):
        """
        Encodes up to 2^N features into the amplitudes of N qubits.
        This provides an exponential advantage in feature representation space.
        
        Mathematical concept: |psi> = sum(x_i |i>) where ||x||^2 = 1.
        
        Args:
            features: 1D array of size up to 2^num_qubits.
            num_qubits: The number of qubits in the circuit.
            normalize: Whether to automatically normalize the feature vector (L2 norm = 1).
        """
        target_len = 2 ** num_qubits
        if len(features) > target_len:
            raise ValueError(f"Feature vector length ({len(features)}) exceeds available amplitudes ({target_len}).")
            
        # Pad with zeros if features length is less than 2^N
        padded_features = np.pad(features, (0, target_len - len(features)), 'constant')
        qml.AmplitudeEmbedding(features=padded_features, wires=range(num_qubits), normalize=normalize)

    @staticmethod
    def basis_embedding(features: np.ndarray):
        """
        Encodes binary features (0 or 1) into the computational basis states.
        Useful for categorical/one-hot encoded climate variables.
        
        Mathematical concept: |x> = |x_1, x_2, ..., x_n> where x_i is in {0, 1}
        
        Args:
            features: 1D array of binary integers.
        """
        # Ensure features are strictly binary
        if not np.all(np.isin(features, [0, 1])):
             raise ValueError("Basis embedding requires strictly binary features (0 or 1).")
             
        int_features = features.astype(int)
        qml.BasisEmbedding(features=int_features, wires=range(len(features)))
