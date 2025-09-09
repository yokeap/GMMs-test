import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from typing import Dict, Tuple, List, Any
import warnings
from dataclasses import dataclass
import joblib

warnings.filterwarnings('ignore')

@dataclass
class ModelMetrics:
    """Enhanced ModelMetrics to include GMM-specific metrics"""
    accuracy: float
    precision: Dict[str, float]
    recall: Dict[str, float]
    f1_score: Dict[str, float]
    log_likelihood: float
    bic_score: float
    aic_score: float
    cluster_stability: float
    regime_accuracy: Dict[int, float]

class GMMTradingModel:
    """
    GMM-based trading model that replaces RandomForest with probabilistic clustering
    and regime-aware predictions
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.n_components_list = [2, 3, 4, 5]  # Different GMM complexities to try
        self.best_gmm = None
        self.best_n_components = 3
        self.scaler = RobustScaler()
        self.feature_selector = None
        self.meta_classifier = None
        self.regime_classifiers = {}
        self.feature_names = []
        self.is_fitted = False
        
        # GMM parameters
        self.covariance_types = ['full', 'tied', 'diag', 'spherical']
        self.best_covariance_type = 'full'
        
    def select_features(self, X: pd.DataFrame, y: np.ndarray) -> List[str]:
        """
        Enhanced feature selection considering GMM cluster separability
        """
        # Remove features with too many NaN or constant values
        valid_features = []
        for col in X.columns:
            if X[col].notna().sum() > len(X) * 0.8:  # At least 80% non-NaN
                if X[col].std() > 1e-6:  # Not constant
                    valid_features.append(col)
        
        X_clean = X[valid_features].fillna(method='ffill').fillna(method='bfill')
        
        # Calculate feature importance based on cluster separability
        feature_scores = {}
        
        # Fit a simple GMM for feature scoring
        temp_scaler = StandardScaler()
        X_scaled = temp_scaler.fit_transform(X_clean)
        
        gmm_temp = GaussianMixture(n_components=3, random_state=42)
        cluster_labels = gmm_temp.fit_predict(X_scaled)
        
        for i, feature in enumerate(valid_features):
            # Calculate how well this feature separates clusters
            feature_values = X_scaled[:, i]
            cluster_separation = 0
            
            for cluster in np.unique(cluster_labels):
                cluster_mask = cluster_labels == cluster
                if np.sum(cluster_mask) > 1:
                    cluster_mean = np.mean(feature_values[cluster_mask])
                    other_mean = np.mean(feature_values[~cluster_mask])
                    cluster_std = np.std(feature_values[cluster_mask])
                    
                    # Cohen's d as separation measure
                    if cluster_std > 0:
                        separation = abs(cluster_mean - other_mean) / cluster_std
                        cluster_separation = max(cluster_separation, separation)
            
            feature_scores[feature] = cluster_separation
        
        # Select top features
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        n_features = min(30, len(sorted_features))  # Select top 30 features
        selected_features = [f[0] for f in sorted_features[:n_features]]
        
        # Add GMM-based features if they exist
        gmm_features = [col for col in X.columns if col.startswith('gmm_')]
        selected_features.extend([f for f in gmm_features if f not in selected_features])
        
        return selected_features
    
    def find_optimal_gmm_components(self, X: np.ndarray) -> Tuple[int, str]:
        """
        Find optimal number of components and covariance type using BIC/AIC
        """
        best_bic = float('inf')
        best_n_components = 3
        best_covariance_type = 'full'
        
        for n_components in self.n_components_list:
            for covariance_type in self.covariance_types:
                try:
                    gmm = GaussianMixture(
                        n_components=n_components,
                        covariance_type=covariance_type,
                        random_state=42,
                        max_iter=200,
                        tol=1e-3
                    )
                    gmm.fit(X)
                    
                    bic = gmm.bic(X)
                    if bic < best_bic:
                        best_bic = bic
                        best_n_components = n_components
                        best_covariance_type = covariance_type
                        
                except Exception as e:
                    continue
        
        return best_n_components, best_covariance_type
    
    def train_regime_classifiers(self, X: pd.DataFrame, y: np.ndarray, 
                               cluster_labels: np.ndarray) -> None:
        """
        Train separate classifiers for each market regime (cluster)
        """
        self.regime_classifiers = {}
        
        for cluster in np.unique(cluster_labels):
            if np.isnan(cluster):
                continue
                
            cluster_mask = cluster_labels == cluster
            X_cluster = X[cluster_mask]
            y_cluster = y[cluster_mask]
            
            if len(np.unique(y_cluster)) < 2 or len(X_cluster) < 10:
                continue
            
            # Use a simple but effective classifier for each regime
            if len(X_cluster) > 100:
                # For larger datasets, use SVM
                classifier = SVC(
                    kernel='rbf', 
                    probability=True, 
                    class_weight='balanced',
                    random_state=42
                )
            else:
                # For smaller datasets, use logistic regression
                classifier = LogisticRegression(
                    class_weight='balanced',
                    random_state=42,
                    max_iter=1000
                )
            
            try:
                classifier.fit(X_cluster, y_cluster)
                self.regime_classifiers[cluster] = classifier
            except Exception as e:
                print(f"Failed to train classifier for cluster {cluster}: {e}")
                continue
    
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'GMMTradingModel':
        """
        Fit the GMM-based trading model
        """
        print("Training GMM Trading Model...")
        
        # Feature selection
        self.feature_names = self.select_features(X, y)
        X_selected = X[self.feature_names].copy()
        
        # Handle missing values
        X_selected = X_selected.fillna(method='ffill').fillna(method='bfill')
        X_selected = X_selected.fillna(0)  # Final fallback
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_selected)
        
        # Find optimal GMM parameters
        self.best_n_components, self.best_covariance_type = self.find_optimal_gmm_components(X_scaled)
        
        # Fit the best GMM
        self.best_gmm = GaussianMixture(
            n_components=self.best_n_components,
            covariance_type=self.best_covariance_type,
            random_state=42,
            max_iter=300,
            tol=1e-4
        )
        
        # Fit GMM and get cluster assignments
        cluster_labels = self.best_gmm.fit_predict(X_scaled)
        cluster_probs = self.best_gmm.predict_proba(X_scaled)
        
        # Train regime-specific classifiers
        self.train_regime_classifiers(X_selected, y, cluster_labels)
        
        # Train meta-classifier that uses GMM probabilities as features
        meta_features = np.column_stack([
            cluster_probs,
            X_scaled[:, :min(10, X_scaled.shape[1])]  # Top 10 original features
        ])
        
        self.meta_classifier = LogisticRegression(
            class_weight='balanced',
            random_state=42,
            max_iter=1000
        )
        self.meta_classifier.fit(meta_features, y)
        
        self.is_fitted = True
        print(f"✓ GMM model trained with {self.best_n_components} components, {self.best_covariance_type} covariance")
        print(f"✓ {len(self.regime_classifiers)} regime-specific classifiers trained")
        
        return self
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities using ensemble of GMM regimes
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_selected = X[self.feature_names].copy()
        X_selected = X_selected.fillna(method='ffill').fillna(method='bfill')
        X_selected = X_selected.fillna(0)
        
        X_scaled = self.scaler.transform(X_selected)
        
        # Get GMM cluster probabilities
        cluster_probs = self.best_gmm.predict_proba(X_scaled)
        cluster_labels = self.best_gmm.predict(X_scaled)
        
        # Initialize prediction probabilities
        n_samples = len(X_selected)
        n_classes = len(np.unique(list(self.meta_classifier.classes_)))
        ensemble_probs = np.zeros((n_samples, n_classes))
        
        # Get predictions from each regime
        for i in range(n_samples):
            sample_probs = np.zeros(n_classes)
            total_weight = 0
            
            # Weighted ensemble based on cluster probabilities
            for cluster, classifier in self.regime_classifiers.items():
                if cluster < len(cluster_probs[i]):
                    weight = cluster_probs[i, int(cluster)]
                    if weight > 0.01:  # Only use if significant probability
                        try:
                            regime_probs = classifier.predict_proba(X_selected.iloc[i:i+1])
                            sample_probs += weight * regime_probs[0]
                            total_weight += weight
                        except:
                            continue
            
            # Normalize probabilities
            if total_weight > 0:
                ensemble_probs[i] = sample_probs / total_weight
        
        # Combine with meta-classifier predictions
        meta_features = np.column_stack([
            cluster_probs,
            X_scaled[:, :min(10, X_scaled.shape[1])]
        ])
        meta_probs = self.meta_classifier.predict_proba(meta_features)
        
        # Weighted combination (70% regime ensemble, 30% meta-classifier)
        final_probs = 0.7 * ensemble_probs + 0.3 * meta_probs
        
        return final_probs
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the fitted model
        """
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
    
    def predict_with_confidence(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with confidence scores based on GMM uncertainty
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_selected = X[self.feature_names].copy()
        X_selected = X_selected.fillna(method='ffill').fillna(method='bfill')
        X_selected = X_selected.fillna(0)
        
        X_scaled = self.scaler.transform(X_selected)
        
        # Get cluster probabilities and predictions
        cluster_probs = self.best_gmm.predict_proba(X_scaled)
        predictions = self.predict(X)
        prediction_probs = self.predict_proba(X)
        
        # Calculate confidence based on:
        # 1. Max prediction probability
        # 2. GMM cluster certainty (inverse of entropy)
        # 3. Agreement between regime classifiers
        
        confidences = []
        for i in range(len(X)):
            # Max prediction probability
            max_pred_prob = np.max(prediction_probs[i])
            
            # GMM cluster certainty (inverse normalized entropy)
            cluster_entropy = -np.sum(cluster_probs[i] * np.log(cluster_probs[i] + 1e-10))
            max_entropy = np.log(len(cluster_probs[i]))
            cluster_certainty = 1 - (cluster_entropy / max_entropy)
            
            # Regime classifier agreement
            regime_predictions = []
            for cluster, classifier in self.regime_classifiers.items():
                try:
                    pred = classifier.predict(X_selected.iloc[i:i+1])[0]
                    regime_predictions.append(pred)
                except:
                    continue
            
            if regime_predictions:
                agreement = np.mean([p == predictions[i] for p in regime_predictions])
            else:
                agreement = 0.5
            
            # Combined confidence score
            confidence = 0.4 * max_pred_prob + 0.3 * cluster_certainty + 0.3 * agreement
            confidences.append(confidence)
        
        return predictions, np.array(confidences)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Calculate feature importance based on GMM component separability
        """
        if not self.is_fitted:
            return {}
        
        importance_scores = {}
        
        # Get feature importance from meta-classifier
        if hasattr(self.meta_classifier, 'coef_'):
            meta_importance = np.abs(self.meta_classifier.coef_).mean(axis=0)
            
            # Map back to original features (excluding GMM prob features)
            n_gmm_features = self.best_n_components
            original_feature_importance = meta_importance[n_gmm_features:]
            
            for i, feature in enumerate(self.feature_names[:len(original_feature_importance)]):
                importance_scores[feature] = original_feature_importance[i]
        
        # Add regime-specific importance
        for cluster, classifier in self.regime_classifiers.items():
            if hasattr(classifier, 'coef_'):
                regime_importance = np.abs(classifier.coef_).mean(axis=0)
                for i, feature in enumerate(self.feature_names):
                    if i < len(regime_importance):
                        key = f"{feature}_regime_{cluster}"
                        importance_scores[key] = regime_importance[i]
        
        return importance_scores
    
    def evaluate_model(self, X: pd.DataFrame, y: np.ndarray) -> ModelMetrics:
        """
        Comprehensive model evaluation with GMM-specific metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        predictions, confidences = self.predict_with_confidence(X)
        prediction_probs = self.predict_proba(X)
        
        # Standard classification metrics
        accuracy = accuracy_score(y, predictions)
        report = classification_report(y, predictions, output_dict=True, zero_division=0)
        
        precision = {str(k): v['precision'] for k, v in report.items() if k.isdigit() or k == 'macro avg'}
        recall = {str(k): v['recall'] for k, v in report.items() if k.isdigit() or k == 'macro avg'}
        f1_score = {str(k): v['f1-score'] for k, v in report.items() if k.isdigit() or k == 'macro avg'}
        
        # GMM-specific metrics
        X_selected = X[self.feature_names].fillna(method='ffill').fillna(method='bfill').fillna(0)
        X_scaled = self.scaler.transform(X_selected)
        
        log_likelihood = self.best_gmm.score(X_scaled) * len(X_scaled)
        bic_score = self.best_gmm.bic(X_scaled)
        aic_score = self.best_gmm.aic(X_scaled)
        
        # Cluster stability (silhouette-like measure)
        cluster_labels = self.best_gmm.predict(X_scaled)
        cluster_stability = self._calculate_cluster_stability(X_scaled, cluster_labels)
        
        # Regime-specific accuracy
        regime_accuracy = {}
        for cluster in np.unique(cluster_labels):
            if not np.isnan(cluster):
                cluster_mask = cluster_labels == cluster
                if np.sum(cluster_mask) > 0:
                    cluster_acc = accuracy_score(y[cluster_mask], predictions[cluster_mask])
                    regime_accuracy[int(cluster)] = cluster_acc
        
        return ModelMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            log_likelihood=log_likelihood,
            bic_score=bic_score,
            aic_score=aic_score,
            cluster_stability=cluster_stability,
            regime_accuracy=regime_accuracy
        )
    
    def _calculate_cluster_stability(self, X: np.ndarray, cluster_labels: np.ndarray) -> float:
        """
        Calculate cluster stability measure
        """
        if len(np.unique(cluster_labels)) < 2:
            return 0.0
        
        stabilities = []
        for cluster in np.unique(cluster_labels):
            if np.isnan(cluster):
                continue
                
            cluster_mask = cluster_labels == cluster
            cluster_data = X[cluster_mask]
            
            if len(cluster_data) > 1:
                # Calculate intra-cluster distances
                intra_distances = []
                for i in range(len(cluster_data)):
                    for j in range(i+1, len(cluster_data)):
                        dist = np.linalg.norm(cluster_data[i] - cluster_data[j])
                        intra_distances.append(dist)
                
                # Calculate inter-cluster distances
                other_data = X[~cluster_mask]
                if len(other_data) > 0:
                    inter_distances = []
                    for point in cluster_data:
                        min_dist = min([np.linalg.norm(point - other_point) 
                                      for other_point in other_data])
                        inter_distances.append(min_dist)
                    
                    if intra_distances and inter_distances:
                        stability = np.mean(inter_distances) / (np.mean(intra_distances) + 1e-10)
                        stabilities.append(stability)
        
        return np.mean(stabilities) if stabilities else 0.0
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'best_gmm': self.best_gmm,
            'best_n_components': self.best_n_components,
            'best_covariance_type': self.best_covariance_type,
            'scaler': self.scaler,
            'meta_classifier': self.meta_classifier,
            'regime_classifiers': self.regime_classifiers,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted,
            'config': self.config
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'GMMTradingModel':
        """
        Load a trained model
        """
        model_data = joblib.load(filepath)
        
        model = cls(model_data['config'])
        model.best_gmm = model_data['best_gmm']
        model.best_n_components = model_data['best_n_components']
        model.best_covariance_type = model_data['best_covariance_type']
        model.scaler = model_data['scaler']
        model.meta_classifier = model_data['meta_classifier']
        model.regime_classifiers = model_data['regime_classifiers']
        model.feature_names = model_data['feature_names']
        model.is_fitted = model_data['is_fitted']
        
        print(f"Model loaded from {filepath}")
        return model
    
    def get_regime_info(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Get detailed information about market regimes for given data
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting regime info")
        
        X_selected = X[self.feature_names].fillna(method='ffill').fillna(method='bfill').fillna(0)
        X_scaled = self.scaler.transform(X_selected)
        
        cluster_labels = self.best_gmm.predict(X_scaled)
        cluster_probs = self.best_gmm.predict_proba(X_scaled)
        
        regime_info = pd.DataFrame({
            'dominant_regime': cluster_labels,
            'regime_confidence': np.max(cluster_probs, axis=1),
            'regime_uncertainty': -np.sum(cluster_probs * np.log(cluster_probs + 1e-10), axis=1)
        })
        
        # Add individual regime probabilities
        for i in range(self.best_n_components):
            regime_info[f'regime_{i}_prob'] = cluster_probs[:, i]
        
        return regime_info


class GMMEnsemble:
    """
    Ensemble of GMM models with different configurations for robust predictions
    """
    
    def __init__(self, config: Dict[str, Any], n_models: int = 5):
        self.config = config
        self.n_models = n_models
        self.models = []
        self.model_weights = []
        self.is_fitted = False
    
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> 'GMMEnsemble':
        """
        Train ensemble of GMM models with different random seeds and parameters
        """
        print(f"Training GMM ensemble with {self.n_models} models...")
        
        self.models = []
        validation_scores = []
        
        # Time series split for validation
        tscv = TimeSeriesSplit(n_splits=3)
        
        for i in range(self.n_models):
            print(f"Training model {i+1}/{self.n_models}")
            
            # Create model with different random seed
            model_config = self.config.copy()
            model = GMMTradingModel(model_config)
            
            # Modify some parameters for diversity
            if i > 0:
                model.n_components_list = [2, 3, 4][:(i % 3) + 1]
                if i % 2 == 0:
                    model.scaler = StandardScaler()
            
            # Train model
            model.fit(X, y)
            
            # Validate model
            scores = []
            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                temp_model = GMMTradingModel(model_config)
                temp_model.fit(X_train, y_train)
                val_score = temp_model.evaluate_model(X_val, y_val).accuracy
                scores.append(val_score)
            
            avg_score = np.mean(scores)
            validation_scores.append(avg_score)
            self.models.append(model)
            
            print(f"  Model {i+1} validation accuracy: {avg_score:.4f}")
        
        # Calculate model weights based on validation performance
        validation_scores = np.array(validation_scores)
        self.model_weights = validation_scores / np.sum(validation_scores)
        
        self.is_fitted = True
        print("✓ GMM ensemble training completed")
        return self
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Ensemble prediction using weighted average
        """
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        ensemble_probs = None
        
        for model, weight in zip(self.models, self.model_weights):
            model_probs = model.predict_proba(X)
            
            if ensemble_probs is None:
                ensemble_probs = weight * model_probs
            else:
                ensemble_probs += weight * model_probs
        
        return ensemble_probs
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Ensemble prediction
        """
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
    
    def predict_with_confidence(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with ensemble-based confidence
        """
        individual_preds = []
        individual_confs = []
        
        for model in self.models:
            preds, confs = model.predict_with_confidence(X)
            individual_preds.append(preds)
            individual_confs.append(confs)
        
        individual_preds = np.array(individual_preds)
        individual_confs = np.array(individual_confs)
        
        # Final prediction is weighted majority vote
        final_probs = self.predict_proba(X)
        final_preds = np.argmax(final_probs, axis=1)
        
        # Confidence is based on agreement and individual confidences
        ensemble_confidence = []
        for i in range(len(X)):
            # Agreement score
            agreement = np.mean(individual_preds[:, i] == final_preds[i])
            
            # Weighted average of individual confidences
            avg_confidence = np.average(individual_confs[:, i], weights=self.model_weights)
            
            # Final confidence combines both
            final_conf = 0.6 * agreement + 0.4 * avg_confidence
            ensemble_confidence.append(final_conf)
        
        return final_preds, np.array(ensemble_confidence)