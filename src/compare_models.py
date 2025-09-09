#!/usr/bin/env python3
"""
Enhanced Model Comparison with GMM Integration
Replaces the original compare_models.py to include GMM-based models alongside traditional ML models
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, List, Tuple, Any
import warnings
from dataclasses import dataclass
import time
import matplotlib.pyplot as plt
import seaborn as sns

# Import our custom GMM model
from gmm_trading_model import GMMTradingModel, GMMEnsemble, ModelMetrics

warnings.filterwarnings('ignore')

@dataclass
class ModelComparisonResult:
    """Results from model comparison"""
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    training_time: float
    prediction_time: float
    cv_scores: List[float]
    cv_mean: float
    cv_std: float
    feature_importance: Dict[str, float] = None
    additional_metrics: Dict[str, float] = None

class EnhancedModelComparison:
    """
    Enhanced model comparison including GMM-based models alongside traditional ML models
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.results = {}
        self.trained_models = {}
        self.feature_names = []
        
    def prepare_data(self, df: pd.DataFrame, target_column: str = None) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Prepare data for model training and comparison
        """
        # If target column is not provided, assume it's the last column or named 'target'
        if target_column is None:
            if 'target' in df.columns:
                target_column = 'target'
            else:
                target_column = df.columns[-1]
        
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column].values
        
        # Handle missing values
        X = X.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Encode target if necessary
        if y.dtype == 'object' or np.min(y) < 0:
            le = LabelEncoder()
            y = le.fit_transform(y)
        
        self.feature_names = list(X.columns)
        
        print(f"Data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Target distribution: {np.bincount(y.astype(int))}")
        
        return X, y
    
    def get_traditional_models(self) -> Dict[str, Any]:
        """
        Get traditional ML models for comparison
        """
        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            ),
            
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss',
                use_label_encoder=False
            ),
            
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
                class_weight='balanced'
            ),
            
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            )
        }
        
        return models
    
    def get_gmm_models(self) -> Dict[str, Any]:
        """
        Get GMM-based models
        """
        models = {
            'GMM_Single': GMMTradingModel(self.config),
            'GMM_Ensemble': GMMEnsemble(self.config, n_models=3)
        }
        
        return models
    
    def evaluate_model(self, model, model_name: str, X: pd.DataFrame, y: np.ndarray) -> ModelComparisonResult:
        """
        Evaluate a single model with comprehensive metrics
        """
        print(f"Evaluating {model_name}...")
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=3)
        
        # Training time
        start_time = time.time()
        
        # Fit model on full dataset for final evaluation
        if hasattr(model, 'fit'):
            if 'GMM' in model_name:
                model.fit(X, y)
            else:
                # For traditional models, convert to numpy if needed
                X_array = X.values if isinstance(X, pd.DataFrame) else X
                model.fit(X_array, y)
        
        training_time = time.time() - start_time
        
        # Prediction time
        start_time = time.time()
        if 'GMM' in model_name:
            predictions = model.predict(X)
        else:
            X_array = X.values if isinstance(X, pd.DataFrame) else X
            predictions = model.predict(X_array)
        prediction_time = time.time() - start_time
        
        # Cross-validation scores
        cv_scores = []
        try:
            if 'GMM' in model_name:
                # Manual CV for GMM models
                for train_idx, val_idx in tscv.split(X):
                    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]
                    
                    if 'Ensemble' in model_name:
                        temp_model = GMMEnsemble(self.config, n_models=2)  # Smaller for CV
                    else:
                        temp_model = GMMTradingModel(self.config)
                    
                    temp_model.fit(X_train, y_train)
                    val_predictions = temp_model.predict(X_val)
                    cv_scores.append(accuracy_score(y_val, val_predictions))
            else:
                # Standard CV for traditional models
                X_array = X.values if isinstance(X, pd.DataFrame) else X
                cv_scores = cross_val_score(model, X_array, y, cv=tscv, scoring='accuracy')
                
        except Exception as e:
            print(f"CV failed for {model_name}: {e}")
            cv_scores = [0.0, 0.0, 0.0]
        
        # Calculate metrics
        accuracy = accuracy_score(y, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(y, predictions, average='weighted', zero_division=0)
        
        # Feature importance (if available)
        feature_importance = {}
        try:
            if hasattr(model, 'feature_importances_'):
                importance_values = model.feature_importances_
                feature_importance = dict(zip(self.feature_names, importance_values))
            elif hasattr(model, 'get_feature_importance'):
                feature_importance = model.get_feature_importance()
        except:
            pass
        
        # Additional metrics for GMM models
        additional_metrics = {}
        if 'GMM' in model_name and hasattr(model, 'evaluate_model'):
            try:
                gmm_metrics = model.evaluate_model(X, y)
                additional_metrics = {
                    'log_likelihood': gmm_metrics.log_likelihood,
                    'bic_score': gmm_metrics.bic_score,
                    'aic_score': gmm_metrics.aic_score,
                    'cluster_stability': gmm_metrics.cluster_stability
                }
            except:
                pass
        
        return ModelComparisonResult(
            model_name=model_name,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            training_time=training_time,
            prediction_time=prediction_time,
            cv_scores=cv_scores,
            cv_mean=np.mean(cv_scores),
            cv_std=np.std(cv_scores),
            feature_importance=feature_importance,
            additional_metrics=additional_metrics
        )
    
    def compare_models(self, df: pd.DataFrame, target_column: str = None, 
                      include_traditional: bool = True, include_gmm: bool = True) -> Dict[str, ModelComparisonResult]:
        """
        Compare all models and return results
        """
        print("="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        # Prepare data
        X, y = self.prepare_data(df, target_column)
        
        # Get models
        models = {}
        if include_traditional:
            models.update(self.get_traditional_models())
        if include_gmm:
            models.update(self.get_gmm_models())
        
        # Evaluate each model
        results = {}
        for model_name, model in models.items():
            try:
                result = self.evaluate_model(model, model_name, X, y)
                results[model_name] = result
                self.trained_models[model_name] = model
                
                print(f"✓ {model_name}: Accuracy={result.accuracy:.4f}, "
                      f"F1={result.f1_score:.4f}, CV={result.cv_mean:.4f}±{result.cv_std:.4f}")
                
            except Exception as e:
                print(f"✗ {model_name} failed: {e}")
                continue
        
        self.results = results
        return results
    
    def print_detailed_results(self) -> None:
        """
        Print detailed comparison results
        """
        if not self.results:
            print("No results available. Run compare_models first.")
            return
        
        print("\n" + "="*80)
        print("DETAILED MODEL COMPARISON RESULTS")
        print("="*80)
        
        # Sort by accuracy
        sorted_results = sorted(self.results.items(), key=lambda x: x[1].accuracy, reverse=True)
        
        print(f"{'Model':<15} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'CV Score':<15} {'Train Time':<12}")
        print("-" * 80)
        
        for model_name, result in sorted_results:
            print(f"{model_name:<15} {result.accuracy:<10.4f} {result.precision:<10.4f} "
                  f"{result.recall:<10.4f} {result.f1_score:<10.4f} {result.cv_mean:<7.4f}±{result.cv_std:<6.4f} "
                  f"{result.training_time:<12.2f}")
        
        # Best model
        best_model = sorted_results[0]
        print(f"\n🏆 Best Model: {best_model[0]} (Accuracy: {best_model[1].accuracy:.4f})")
        
        # GMM-specific results
        gmm_models = [(name, result) for name, result in sorted_results if 'GMM' in name]
        if gmm_models:
            print("\n" + "="*50)
            print("GMM MODEL SPECIFIC METRICS")
            print("="*50)
            
            for model_name, result in gmm_models:
                if result.additional_metrics:
                    print(f"\n{model_name}:")
                    for metric, value in result.additional_metrics.items():
                        print(f"  {metric}: {value:.4f}")
    
    def plot_comparison(self, save_path: str = None) -> None:
        """
        Plot model comparison results
        """
        if not self.results:
            print("No results available. Run compare_models first.")
            return
        
        # Prepare data for plotting
        models = list(self.results.keys())
        accuracies = [self.results[m].accuracy for m in models]
        f1_scores = [self.results[m].f1_score for m in models]
        cv_means = [self.results[m].cv_mean for m in models]
        cv_stds = [self.results[m].cv_std for m in models]
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Comparison Results', fontsize=16)
        
        # Plot 1: Accuracy Comparison
        bars1 = axes[0, 0].bar(models, accuracies, color='skyblue', alpha=0.7)
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, accuracies):
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{acc:.3f}', ha='center', va='bottom')
        
        # Plot 2: F1 Score Comparison
        bars2 = axes[0, 1].bar(models, f1_scores, color='lightgreen', alpha=0.7)
        axes[0, 1].set_title('F1 Score Comparison')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        for bar, f1 in zip(bars2, f1_scores):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{f1:.3f}', ha='center', va='bottom')
        
        # Plot 3: Cross-Validation Scores with Error Bars
        axes[1, 0].bar(models, cv_means, yerr=cv_stds, capsize=5, 
                       color='orange', alpha=0.7, error_kw={'linewidth': 2})
        axes[1, 0].set_title('Cross-Validation Scores')
        axes[1, 0].set_ylabel('CV Accuracy')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 4: Training Time Comparison
        training_times = [self.results[m].training_time for m in models]
        bars4 = axes[1, 1].bar(models, training_times, color='salmon', alpha=0.7)
        axes[1, 1].set_title('Training Time Comparison')
        axes[1, 1].set_ylabel('Training Time (seconds)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].set_yscale('log')  # Log scale for training time
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, model_names: List[str] = None, top_n: int = 15) -> None:
        """
        Plot feature importance comparison for specified models
        """
        if not self.results:
            print("No results available.")
            return
        
        if model_names is None:
            # Use models that have feature importance
            model_names = [name for name, result in self.results.items() 
                          if result.feature_importance and len(result.feature_importance) > 0]
        
        if not model_names:
            print("No models with feature importance available.")
            return
        
        fig, axes = plt.subplots(len(model_names), 1, figsize=(12, 6 * len(model_names)))
        if len(model_names) == 1:
            axes = [axes]
        
        for i, model_name in enumerate(model_names):
            importance = self.results[model_name].feature_importance
            if not importance:
                axes[i].text(0.5, 0.5, f'No feature importance for {model_name}', 
                           ha='center', va='center', transform=axes[i].transAxes)
                continue
            
            # Sort by importance and take top N
            sorted_features = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
            
            features = [item[0] for item in sorted_features]
            importances = [item[1] for item in sorted_features]
            
            # Create horizontal bar plot
            y_pos = range(len(features))
            bars = axes[i].barh(y_pos, importances, alpha=0.7)
            
            # Color bars based on importance sign
            for bar, imp in zip(bars, importances):
                if imp >= 0:
                    bar.set_color('green')
                else:
                    bar.set_color('red')
            
            axes[i].set_yticks(y_pos)
            axes[i].set_yticklabels(features)
            axes[i].set_xlabel('Feature Importance')
            axes[i].set_title(f'Top {len(features)} Features - {model_name}')
            axes[i].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_best_model(self, metric: str = 'accuracy') -> Tuple[str, Any]:
        """
        Get the best model based on specified metric
        """
        if not self.results:
            raise ValueError("No results available. Run compare_models first.")
        
        valid_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'cv_mean']
        if metric not in valid_metrics:
            raise ValueError(f"Metric must be one of {valid_metrics}")
        
        best_model_name = max(self.results.keys(), 
                             key=lambda x: getattr(self.results[x], metric))
        best_model = self.trained_models[best_model_name]
        
        return best_model_name, best_model
    
    def export_results(self, filepath: str) -> None:
        """
        Export results to CSV file
        """
        if not self.results:
            print("No results available.")
            return
        
        # Convert results to DataFrame
        data = []
        for model_name, result in self.results.items():
            row = {
                'Model': model_name,
                'Accuracy': result.accuracy,
                'Precision': result.precision,
                'Recall': result.recall,
                'F1_Score': result.f1_score,
                'CV_Mean': result.cv_mean,
                'CV_Std': result.cv_std,
                'Training_Time': result.training_time,
                'Prediction_Time': result.prediction_time
            }
            
            # Add additional metrics if available
            if result.additional_metrics:
                row.update(result.additional_metrics)
            
            data.append(row)
        
        df_results = pd.DataFrame(data)
        df_results.to_csv(filepath, index=False)
        print(f"Results exported to {filepath}")


# Convenience function for quick comparison
def compare_models_quick(df: pd.DataFrame, target_column: str = None, 
                        config: Dict[str, Any] = None) -> Dict[str, ModelComparisonResult]:
    """
    Quick model comparison function
    """
    if config is None:
        config = {
            'confidence': 0.7,
            'target_candle': 7,
            'profit_perc': 1.0,
            'stop_loss_perc': 0.5
        }
    
    comparison = EnhancedModelComparison(config)
    results = comparison.compare_models(df, target_column)
    comparison.print_detailed_results()
    
    return results


# Example usage
if __name__ == "__main__":
    # Example with synthetic data
    np.random.seed(42)
    
    # Create synthetic features similar to trading data
    n_samples = 1000
    features = pd.DataFrame({
        'returns': np.random.normal(0, 0.02, n_samples),
        'rsi_14': np.random.uniform(20, 80, n_samples),
        'macd': np.random.normal(0, 0.5, n_samples),
        'bb_position': np.random.uniform(0, 1, n_samples),
        'volume_ratio': np.random.lognormal(0, 0.3, n_samples),
        'atr_ratio': np.random.uniform(0.01, 0.05, n_samples)
    })
    
    # Create synthetic target (buy=2, hold=1, sell=0)
    target = np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3])
    
    # Combine into single DataFrame
    data = features.copy()
    data['target'] = target
    
    print("Running model comparison on synthetic data...")
    results = compare_models_quick(data, 'target')