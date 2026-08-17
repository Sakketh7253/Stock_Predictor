import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC

class QSVM_Model:
    """Quantum Support Vector Machine using Qiskit's QSVC"""
    
    def __init__(self, kernel='rbf', C=1.0, feature_dimension=6, reps=2, entanglement='full'):
        self.feature_dimension = feature_dimension
        self.reps = reps
        self.entanglement = entanglement
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=self.feature_dimension)
        self.q_scaler = MinMaxScaler(feature_range=(0, np.pi))
        self.C = C
        self.kernel = kernel
        self.feature_map = ZZFeatureMap(feature_dimension=self.feature_dimension, reps=self.reps, entanglement=self.entanglement)
        self.model = None
        self.name = "Quantum SVM (Projection)"
        
    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        n_features = min(self.feature_dimension, X_scaled.shape[1])
        if X_scaled.shape[1] > self.feature_dimension:
            X_reduced = self.pca.fit_transform(X_scaled)
        else:
            X_reduced = X_scaled[:, :n_features]
            
        X_reduced = self.q_scaler.fit_transform(X_reduced)
        
        X_q = self._get_quantum_features(X_reduced)
        self.model = SVC(kernel=self.kernel, C=self.C, probability=True, random_state=42)
        self.model.fit(X_q, y)
        
    def _get_quantum_features(self, X):
        q_features = []
        for x in X:
            bound_circuit = self.feature_map.assign_parameters(x)
            sv = Statevector(bound_circuit)
            q_features.append(sv.probabilities())
        return np.array(q_features)
        
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model must be fitted before prediction.")
        
        X_scaled = self.scaler.transform(X)
        n_features = min(self.feature_dimension, X_scaled.shape[1])
        if X_scaled.shape[1] > self.feature_dimension:
            X_reduced = self.pca.transform(X_scaled)
        else:
            X_reduced = X_scaled[:, :n_features]
            
        X_reduced = self.q_scaler.transform(X_reduced)
        X_q = self._get_quantum_features(X_reduced)
        return self.model.predict(X_q)
