import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

class BaselineSVM:
    """Classical Support Vector Machine"""
    
    def __init__(self, kernel='rbf', C=1.0):
        self.scaler = StandardScaler()
        self.model = SVC(kernel=kernel, C=C, class_weight='balanced', random_state=42, cache_size=2000, max_iter=15000)
        self.name = "Classical SVM"
        
    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model must be fitted before prediction.")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)