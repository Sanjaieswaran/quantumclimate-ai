import pennylane as qml
import numpy as np
from src.utils.logger import get_logger
from .embeddings import QuantumEmbeddings

logger = get_logger(__name__)

class VariationalQuantumCircuit:
    """
    Constructs the Variational Quantum Circuit (VQC), which acts as the 
    trainable 'hidden layers' of our Quantum Neural Network.
    
    The VQC consists of parameterized rotation gates and CNOT entangling gates.
    The parameters of these gates will be optimized during training to minimize prediction error.
    """
    
    def __init__(self, num_qubits: int, num_layers: int, entanglement: str = 'basic'):
        """
        Args:
            num_qubits: Number of qubits in the circuit.
            num_layers: Number of repeated parameterized blocks (depth).
            entanglement: Strategy for entangling qubits ('basic' or 'strong').
        """
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.entanglement = entanglement
        
        # 'default.qubit' is PennyLane's standard state-vector simulator.
        # This allows us to run on classical hardware without needing a physical QPU.
        self.dev = qml.device('default.qubit', wires=self.num_qubits)
        logger.info(f"Initialized VQC with {num_qubits} qubits, {num_layers} layers, {entanglement} entanglement.")
        
    def get_weight_shape(self) -> tuple:
        """
        Returns the expected shape of the weight tensor for the VQC.
        PyTorch needs this shape to initialize the trainable parameters.
        """
        if self.entanglement == 'basic':
            # Basic requires 1 parameter per qubit per layer (Rotation)
            return (self.num_layers, self.num_qubits)
        elif self.entanglement == 'strong':
            # Strong requires 3 parameters per qubit per layer (Rotations X, Y, Z)
            return (self.num_layers, self.num_qubits, 3)
        else:
            raise ValueError("Unsupported entanglement type. Choose 'basic' or 'strong'.")

    def build_circuit(self):
        """
        Returns a PennyLane QNode representing the full quantum execution pipeline:
        Data Embedding -> Variational Processing -> Measurement.
        
        The interface='torch' argument enables seamless backpropagation through the quantum simulator!
        """
        @qml.qnode(self.dev, interface='torch')
        def circuit(inputs, weights):
            # 1. Quantum Feature Map (Data Encoding)
            # We default to Angle Embedding mapping our normalized climate data to R_y rotations.
            QuantumEmbeddings.angle_embedding(inputs, rotation='Y')
            
            # 2. Variational Processing (Trainable Hidden Layers)
            if self.entanglement == 'basic':
                qml.BasicEntanglerLayers(weights, wires=range(self.num_qubits))
            elif self.entanglement == 'strong':
                qml.StronglyEntanglingLayers(weights, wires=range(self.num_qubits))
                
            # 3. Measurement
            # We measure the Expectation Value of the Pauli-Z observable for each qubit.
            # This collapses the quantum state back into classical floating-point numbers [-1, 1].
            return [qml.expval(qml.PauliZ(i)) for i in range(self.num_qubits)]
            
        return circuit
        
    def visualize_circuit(self, inputs: np.ndarray, weights: np.ndarray) -> str:
        """
        Generates an ASCII representation of the quantum circuit.
        Excellent for the interactive dashboard to explain what is happening under the hood.
        """
        circuit = self.build_circuit()
        circuit_drawing = qml.draw(circuit)(inputs, weights)
        logger.info("Quantum Circuit Visualized.")
        return circuit_drawing
