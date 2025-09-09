#!/usr/bin/env python3
"""
Enhanced Gold Prediction System with GMM-based Models
Replaces RandomForest with Gaussian Mixture Models for regime-aware trading
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
from typing import Dict, Any, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# Import our custom modules
from src.feature_engineering import EnhancedFeatureEngineering, define_target_labels
from src.ModelMetrics import GMMTradingModel, GMMEnsemble, ModelMetrics

warnings.filterwarnings('ignore')

class GMMTradingSystem:
    """
    Complete GMM-based trading system for gold price prediction
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.feature_engineer = EnhancedFeatureEngineering(config)
        self.model = None
        self.data = None
        self.features = None
        self.targets = None
        self.is_trained = False
        
    def fetch_data(self, symbol: str, period: str = "2y", interval: str = "1h") -> pd.DataFrame:
        """
        Fetch historical data for the given symbol
        """
        print(f"Fetching data for {symbol}...")
        
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period, interval=interval)
            
            if data.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            # Ensure we have the required columns
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                print(f"Warning: Missing columns: {missing_columns}")
            
            print(f"✓ Fetched {len(data)} data points from {data.index[0]} to {data.index[-1]}")
            return data
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            raise
    
    def prepare_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Prepare features and targets for training
        """
        print("Preparing data...")
        
        # Engineer features
        features_df = self.feature_engineer.engineer_features(data)
        
        # Define target labels
        targets = define_target_labels(
            features_df, 
            target_candle=self.config.get('target_candle', 7),
            profit_threshold=self.config.get('profit_perc', 1.0) / 100,
            loss_threshold=self.config.get('stop_loss_perc', 0.5) / 100
        )
        
        # Remove rows where target is not available
        valid_indices = ~np.isnan(targets)
        features_df = features_df[valid_indices]
        targets = targets[valid_indices]
        
        # Convert targets to class labels (0, 1, 2 instead of -1, 0, 1)
        targets = targets + 1  # Now: 0=sell, 1=hold, 2=buy
        
        print(f"✓ Prepared {len(features_df)} samples with {features_df.shape[1]} features")
        print(f"Target distribution: {np.bincount(targets.astype(int))}")
        
        return features_df, targets
    
    def train_model(self, use_ensemble: bool = True) -> None:
        """
        Train the GMM-based model
        """
        if self.data is None:
            raise ValueError("No data loaded. Call fetch_data first.")
        
        # Prepare data
        self.features, self.targets = self.prepare_data(self.data)
        
        # Split data chronologically (80% train, 20% test)
        split_idx = int(len(self.features) * 0.8)
        
        X_train = self.features.iloc[:split_idx]
        y_train = self.targets[:split_idx]
        X_test = self.features.iloc[split_idx:]
        y_test = self.targets[split_idx:]
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Train model
        if use_ensemble:
            print("Training GMM Ensemble...")
            self.model = GMMEnsemble(self.config, n_models=3)
        else:
            print("Training single GMM model...")
            self.model = GMMTradingModel(self.config)
        
        self.model.fit(X_train, y_train)
        
        # Evaluate on test set
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Test set evaluation
        test_predictions, test_confidences = self.model.predict_with_confidence(X_test)
        
        print("\nTest Set Results:")
        print(f"Accuracy: {np.mean(test_predictions == y_test):.4f}")
        print("\nClassification Report:")
        target_names = ['Sell', 'Hold', 'Buy']
        print(classification_report(y_test, test_predictions, target_names=target_names))
        
        # High-confidence predictions analysis
        high_conf_mask = test_confidences > self.config.get('confidence', 0.7)
        if np.sum(high_conf_mask) > 0:
            high_conf_acc = np.mean(test_predictions[high_conf_mask] == y_test[high_conf_mask])
            print(f"\nHigh-confidence predictions ({np.sum(high_conf_mask)} samples):")
            print(f"Accuracy: {high_conf_acc:.4f}")
            print(f"Percentage of total: {np.sum(high_conf_mask) / len(test_predictions) * 100:.1f}%")
        
        self.is_trained = True
        print("✓ Model training completed")
    
    def backtest_strategy(self, lookback_days: int = 30) -> Dict[str, Any]:
        """
        Comprehensive backtesting with GMM-based predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before backtesting")
        
        print("\n" + "="*50)
        print("BACKTESTING STRATEGY")
        print("="*50)
        
        # Use the last portion of data for backtesting
        backtest_data = self.data.iloc[-lookback_days*24:].copy()  # Assuming hourly data
        
        if len(backtest_data) < 50:
            print("Warning: Insufficient data for backtesting")
            return {}
        
        # Prepare features for backtesting
        backtest_features = self.feature_engineer.engineer_features(backtest_data)
        
        # Get predictions and confidence
        predictions, confidences = self.model.predict_with_confidence(backtest_features)
        
        # Simulate trading
        portfolio_value = 10000  # Starting portfolio
        position = 0  # 0=no position, 1=long, -1=short
        trades = []
        portfolio_history = [portfolio_value]
        
        confidence_threshold = self.config.get('confidence', 0.7)
        profit_pct = self.config.get('profit_perc', 1.0) / 100
        stop_loss_pct = self.config.get('stop_loss_perc', 0.5) / 100
        
        for i in range(1, len(backtest_features)):
            current_price = backtest_data.iloc[i]['Close']
            pred = predictions[i] - 1  # Convert back to -1, 0, 1
            conf = confidences[i]
            
            # Entry signals (high confidence only)
            if position == 0 and conf > confidence_threshold:
                if pred == 1:  # Buy signal
                    position = 1
                    entry_price = current_price
                    shares = portfolio_value / current_price
                    trades.append({
                        'type': 'BUY',
                        'price': current_price,
                        'time': backtest_data.index[i],
                        'confidence': conf,
                        'shares': shares
                    })
                elif pred == -1:  # Sell signal
                    position = -1
                    entry_price = current_price
                    shares = portfolio_value / current_price
                    trades.append({
                        'type': 'SELL',
                        'price': current_price,
                        'time': backtest_data.index[i],
                        'confidence': conf,
                        'shares': shares
                    })
            
            # Exit signals
            elif position != 0:
                exit_trade = False
                exit_reason = ""
                
                if position == 1:  # Long position
                    profit_target = entry_price * (1 + profit_pct)
                    stop_loss = entry_price * (1 - stop_loss_pct)
                    
                    if current_price >= profit_target:
                        exit_trade = True
                        exit_reason = "PROFIT_TARGET"
                    elif current_price <= stop_loss:
                        exit_trade = True
                        exit_reason = "STOP_LOSS"
                    elif pred == -1 and conf > confidence_threshold:
                        exit_trade = True
                        exit_reason = "SIGNAL_CHANGE"
                
                elif position == -1:  # Short position
                    profit_target = entry_price * (1 - profit_pct)
                    stop_loss = entry_price * (1 + stop_loss_pct)
                    
                    if current_price <= profit_target:
                        exit_trade = True
                        exit_reason = "PROFIT_TARGET"
                    elif current_price >= stop_loss:
                        exit_trade = True
                        exit_reason = "STOP_LOSS"
                    elif pred == 1 and conf > confidence_threshold:
                        exit_trade = True
                        exit_reason = "SIGNAL_CHANGE"
                
                if exit_trade:
                    if position == 1:  # Close long
                        portfolio_value = shares * current_price
                        pnl = (current_price - entry_price) / entry_price * 100
                    else:  # Close short
                        portfolio_value = portfolio_value + shares * (entry_price - current_price)
                        pnl = (entry_price - current_price) / entry_price * 100
                    
                    trades.append({
                        'type': 'CLOSE',
                        'price': current_price,
                        'time': backtest_data.index[i],
                        'reason': exit_reason,
                        'pnl_pct': pnl
                    })
                    
                    position = 0
            
            # Update portfolio history
            if position == 1:
                current_portfolio_value = shares * current_price
            elif position == -1:
                current_portfolio_value = portfolio_value + shares * (entry_price - current_price)
            else:
                current_portfolio_value = portfolio_value
            
            portfolio_history.append(current_portfolio_value)
        
        # Calculate performance metrics
        total_return = (portfolio_value - 10000) / 10000 * 100
        buy_hold_return = ((backtest_data.iloc[-1]['Close'] - backtest_data.iloc[0]['Close']) / 
                          backtest_data.iloc[0]['Close'] * 100)
        
        winning_trades = [t for t in trades if t.get('pnl_pct', 0) > 0]
        losing_trades = [t for t in trades if t.get('pnl_pct', 0) < 0]
        
        trade_pairs = len([t for t in trades if t['type'] == 'CLOSE'])
        win_rate = len(winning_trades) / trade_pairs * 100 if trade_pairs > 0 else 0
        
        avg_win = np.mean([t['pnl_pct'] for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t['pnl_pct'] for t in losing_trades]) if losing_trades else 0
        
        results = {
            'total_return_pct': total_return,
            'buy_hold_return_pct': buy_hold_return,
            'excess_return_pct': total_return - buy_hold_return,
            'total_trades': trade_pairs,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate_pct': win_rate,
            'avg_win_pct': avg_win,
            'avg_loss_pct': avg_loss,
            'profit_factor': abs(avg_win / avg_loss) if avg_loss != 0 else float('inf'),
            'final_portfolio_value': portfolio_value,
            'trades': trades,
            'portfolio_history': portfolio_history
        }
        
        # Display results
        print(f"Backtest Period: {backtest_data.index[0]} to {backtest_data.index[-1]}")
        print(f"Total Return: {total_return:.2f}%")
        print(f"Buy & Hold Return: {buy_hold_return:.2f}%")
        print(f"Excess Return: {total_return - buy_hold_return:.2f}%")
        print(f"Total Trades: {trade_pairs}")
        print(f"Win Rate: {win_rate:.1f}%")
        print(f"Average Win: {avg_win:.2f}%")
        print(f"Average Loss: {avg_loss:.2f}%")
        print(f"Profit Factor: {results['profit_factor']:.2f}")
        print(f"Final Portfolio Value: ${portfolio_value:.2f}")
        
        return results
    
    def plot_results(self, backtest_results: Dict[str, Any] = None) -> None:
        """
        Plot comprehensive analysis results
        """
        if not self.is_trained:
            print("Model not trained yet")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('GMM Trading System Analysis', fontsize=16)
        
        # Plot 1: Feature Importance
        if hasattr(self.model, 'get_feature_importance'):
            importance = self.model.get_feature_importance()
            if importance:
                top_features = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15])
                
                axes[0, 0].barh(list(top_features.keys()), list(top_features.values()))
                axes[0, 0].set_title('Top 15 Feature Importance')
                axes[0, 0].set_xlabel('Importance Score')
        
        # Plot 2: Regime Analysis
        if hasattr(self.model, 'get_regime_info'):
            try:
                regime_info = self.model.get_regime_info(self.features.tail(100))
                regime_counts = regime_info['dominant_regime'].value_counts()
                
                axes[0, 1].pie(regime_counts.values, labels=[f'Regime {i}' for i in regime_counts.index], 
                              autopct='%1.1f%%')
                axes[0, 1].set_title('Market Regime Distribution (Last 100 samples)')
            except:
                axes[0, 1].text(0.5, 0.5, 'Regime info not available', 
                               ha='center', va='center', transform=axes[0, 1].transAxes)
        
        # Plot 3: Portfolio Performance
        if backtest_results and 'portfolio_history' in backtest_results:
            portfolio_history = backtest_results['portfolio_history']
            axes[1, 0].plot(portfolio_history, label='GMM Strategy', linewidth=2)
            
            # Add buy & hold comparison
            initial_value = 10000
            price_data = self.data.iloc[-len(portfolio_history):]['Close']
            buy_hold = initial_value * (price_data / price_data.iloc[0])
            axes[1, 0].plot(buy_hold.values, label='Buy & Hold', alpha=0.7)
            
            axes[1, 0].set_title('Portfolio Performance Comparison')
            axes[1, 0].set_xlabel('Time Steps')
            axes[1, 0].set_ylabel('Portfolio Value ($)')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Prediction Confidence Distribution
        if hasattr(self.model, 'predict_with_confidence'):
            try:
                _, confidences = self.model.predict_with_confidence(self.features.tail(200))
                axes[1, 1].hist(confidences, bins=20, alpha=0.7, edgecolor='black')
                axes[1, 1].axvline(self.config.get('confidence', 0.7), color='red', 
                                  linestyle='--', label='Confidence Threshold')
                axes[1, 1].set_title('Prediction Confidence Distribution')
                axes[1, 1].set_xlabel('Confidence Score')
                axes[1, 1].set_ylabel('Frequency')
                axes[1, 1].legend()
            except:
                axes[1, 1].text(0.5, 0.5, 'Confidence data not available', 
                               ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath: str = None) -> None:
        """
        Save the trained model and system state
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"gmm_trading_model_{timestamp}.pkl"
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        system_data = {
            'model': self.model,
            'config': self.config,
            'feature_engineer': self.feature_engineer,
            'is_trained': self.is_trained
        }
        
        joblib.dump(system_data, filepath)
        print(f"✓ Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'GMMTradingSystem':
        """
        Load a trained model and system state
        """
        system_data = joblib.load(filepath)
        
        system = cls(system_data['config'])
        system.model = system_data['model']
        system.feature_engineer = system_data['feature_engineer']
        system.is_trained = system_data['is_trained']
        
        print(f"✓ Model loaded from {filepath}")
        return system
    
    def predict_next(self, current_data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Make prediction for the next time period
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if current_data is None:
            # Use the most recent data
            current_data = self.data.tail(50)  # Use last 50 periods for context
        
        # Engineer features
        features_df = self.feature_engineer.engineer_features(current_data)
        
        # Get the most recent feature vector
        latest_features = features_df.tail(1)
        
        # Make prediction
        prediction, confidence = self.model.predict_with_confidence(latest_features)
        prediction_proba = self.model.predict_proba(latest_features)
        
        # Convert prediction back to trading signal
        signal_map = {0: 'SELL', 1: 'HOLD', 2: 'BUY'}
        signal = signal_map[prediction[0]]
        
        # Get regime information if available
        regime_info = {}
        if hasattr(self.model, 'get_regime_info'):
            try:
                regime_data = self.model.get_regime_info(latest_features)
                regime_info = {
                    'dominant_regime': int(regime_data.iloc[0]['dominant_regime']),
                    'regime_confidence': float(regime_data.iloc[0]['regime_confidence']),
                    'regime_uncertainty': float(regime_data.iloc[0]['regime_uncertainty'])
                }
            except:
                pass
        
        result = {
            'signal': signal,
            'confidence': float(confidence[0]),
            'probabilities': {
                'sell_prob': float(prediction_proba[0][0]),
                'hold_prob': float(prediction_proba[0][1]),
                'buy_prob': float(prediction_proba[0][2])
            },
            'regime_info': regime_info,
            'timestamp': current_data.index[-1],
            'current_price': float(current_data.iloc[-1]['Close'])
        }
        
        return result


def main():
    """
    Main execution function
    """
    # Configuration
    config = {
        'symbol': 'GC=F',  # Gold futures
        'interval': '15m',
        'confidence': 0.7,
        'target_candle': 7,
        'profit_perc': 1.0,
        'stop_loss_perc': 0.5,
        'period': '60d'
    }
    
    print("="*60)
    print("GMM-BASED GOLD TRADING SYSTEM")
    print("="*60)
    
    # Initialize system
    trading_system = GMMTradingSystem(config)
    
    try:
        # Fetch data
        data = trading_system.fetch_data(
            symbol=config['symbol'],
            period=config['period'],
            interval=config['interval']
        )
        trading_system.data = data
        
        # Train model
        trading_system.train_model(use_ensemble=True)
        
        # Run backtest
        backtest_results = trading_system.backtest_strategy(lookback_days=30)
        
        # Plot results
        trading_system.plot_results(backtest_results)
        
        # Save model
        trading_system.save_model()
        
        # Make current prediction
        print("\n" + "="*50)
        print("CURRENT PREDICTION")
        print("="*50)
        
        current_prediction = trading_system.predict_next()
        print(f"Signal: {current_prediction['signal']}")
        print(f"Confidence: {current_prediction['confidence']:.3f}")
        print(f"Current Price: ${current_prediction['current_price']:.2f}")
        print(f"Timestamp: {current_prediction['timestamp']}")
        
        if current_prediction['regime_info']:
            print(f"Market Regime: {current_prediction['regime_info']['dominant_regime']}")
            print(f"Regime Confidence: {current_prediction['regime_info']['regime_confidence']:.3f}")
        
        print("\nProbabilities:")
        for action, prob in current_prediction['probabilities'].items():
            print(f"  {action}: {prob:.3f}")
        
    except Exception as e:
        print(f"Error in main execution: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()