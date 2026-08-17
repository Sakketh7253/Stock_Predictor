import numpy as np
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

class QFSVM_Model:
    """
    Quantum Fuzzy Support Vector Machine.
    Projects classical data into quantum Statevector probabilities and applies fuzzy logic sample weights for SVM.
    """
    def __init__(self, C=10.0, feature_dimension=6):
        from sklearn.svm import SVC
        self.model = SVC(kernel='rbf', C=C, class_weight='balanced', probability=True, random_state=42)
        self.feature_dimension = feature_dimension
        self.pca = PCA(n_components=self.feature_dimension)
        self.scaler = MinMaxScaler(feature_range=(0, np.pi))
        self.feature_map = ZZFeatureMap(feature_dimension=self.feature_dimension, reps=2, entanglement='full')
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
        print("QFSVM: Mapping classical data to Quantum Hilbert Space...")
        # Compress all features down to feature_dimension utilizing PCA
        n_features = min(self.feature_dimension, X_train.shape[1])
        if X_train.shape[1] > self.feature_dimension:
            X_reduced = self.pca.fit_transform(X_train)
        else:
            X_reduced = X_train[:, :n_features]
            
        X_reduced = self.scaler.fit_transform(X_reduced)
        X_q = self._get_quantum_features(X_reduced)
        
        print("QFSVM: Establishing normalized geometrical bounds with fuzzy weights...")
        self.model.fit(X_q, y_train, sample_weight=sample_weights)
        print("QFSVM: Training completed.")
        
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        print("QFSVM: Mapping predictions...")
        n_features = min(self.feature_dimension, X_test.shape[1])
        if X_test.shape[1] > self.feature_dimension:
            X_reduced = self.pca.transform(X_test)
        else:
            X_reduced = X_test[:, :n_features]
            
        X_reduced = self.scaler.transform(X_reduced)
        X_q = self._get_quantum_features(X_reduced)
        return self.model.predict(X_q)
