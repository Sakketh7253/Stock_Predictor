import numpy as np
from sklearn.preprocessing import StandardScaler
from qiskit.circuit.library import ZZFeatureMap
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms.state_fidelities import ComputeUncompute
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms.classifiers import QSVC

class QSVM_Model:
    """Quantum Support Vector Machine using Qiskit's QSVC"""
    
    def __init__(self, kernel='rbf', C=1.0, feature_dimension=4, reps=2, entanglement='full'):
        self.feature_dimension = feature_dimension
        self.reps = reps
        self.entanglement = entanglement
        self.scaler = StandardScaler()
        self.model = None
        self.name = "Quantum SVM (QSVC)"
        
    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        n_features = min(self.feature_dimension, X_scaled.shape[1])
        X_reduced = X_scaled[:, :n_features]
        
        feature_map = ZZFeatureMap(
            feature_dimension=n_features,
            reps=self.reps,
            entanglement=self.entanglement
        )
        
        sampler = StatevectorSampler()
        fidelity = ComputeUncompute(sampler=sampler)
        quantum_kernel = FidelityQuantumKernel(
            feature_map=feature_map,
            fidelity=fidelity
        )
        
        self.model = QSVC(quantum_kernel=quantum_kernel)
        self.model.fit(X_reduced, y)
        
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model must be fitted before prediction.")
        
        X_scaled = self.scaler.transform(X)
        n_features = min(self.feature_dimension, X_scaled.shape[1])
        X_reduced = X_scaled[:, :n_features]
        return self.model.predict(X_reduced)
