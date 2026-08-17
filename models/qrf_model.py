import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

class QuantumRandomForest:
    """Quantum Random Forest: RF on Quantum-transformed features"""
    
    def __init__(self, feature_dimension=6, n_estimators=100, random_state=42):
        self.feature_dimension = feature_dimension
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=self.feature_dimension)
        self.q_scaler = MinMaxScaler(feature_range=(0, np.pi))
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, 
            random_state=random_state,
            class_weight='balanced_subsample'
        )
        self.name = "Quantum Random Forest"
        self.feature_map = ZZFeatureMap(feature_dimension=self.feature_dimension, reps=2, entanglement='full')
        
    def _get_quantum_features(self, X):
        """Map classical features to quantum statevector probabilities/amplitudes."""
        q_features = []
        for x in X:
            bound_circuit = self.feature_map.assign_parameters(x)
            sv = Statevector(bound_circuit)
            q_features.append(sv.probabilities())
        return np.array(q_features)

    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        n_features = min(self.feature_dimension, X_scaled.shape[1])
        if X_scaled.shape[1] > self.feature_dimension:
            X_reduced = self.pca.fit_transform(X_scaled)
        else:
            X_reduced = X_scaled[:, :n_features]
            
        X_reduced = self.q_scaler.fit_transform(X_reduced)
        
        X_quantum = self._get_quantum_features(X_reduced)
        self.model.fit(X_quantum, y)
        
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        n_features = min(self.feature_dimension, X_scaled.shape[1])
        if X_scaled.shape[1] > self.feature_dimension:
            X_reduced = self.pca.transform(X_scaled)
        else:
            X_reduced = X_scaled[:, :n_features]
            
        X_reduced = self.q_scaler.transform(X_reduced)
        
        X_quantum = self._get_quantum_features(X_reduced)
        return self.model.predict(X_quantum)
