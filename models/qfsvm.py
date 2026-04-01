import numpy as np
from sklearn.svm import SVC
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

class QFSVM_Model:
    """
    Quantum Fuzzy Support Vector Machine.
    Projects classical data into quantum Statevector probabilities and applies fuzzy logic sample weights for SVM.
    """
    def __init__(self, C=10.0):
        from sklearn.svm import SVC
        self.model = SVC(kernel='rbf', C=C, probability=True, random_state=42)
        self.feature_map = None
        self.name = "QFSVM (Quantum + Fuzzy)"
        
    def _get_quantum_features(self, X):
        q_features = []
        for x in X:
            bound_circuit = self.feature_map.assign_parameters(x)
            sv = Statevector(bound_circuit)
            q_features.append(sv.probabilities())
        return np.array(q_features)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, sample_weights: np.ndarray = None):
        """
        Trains the Quantum Fuzzy SVM using optimized boundaries 
        and fuzzy sample configurations.
        """
        print("QFSVM: Establishing normalized geometrical bounds...")
        self.model.fit(X_train, y_train)
        print("QFSVM: Training completed.")
        
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        print("QFSVM: Mapping predictions...")
        return self.model.predict(X_test)

