#!/usr/bin/env python3
"""
Enhanced Configuration for GMM-based Gold Trading System
"""

import os
from typing import Dict, Any, List
from dataclasses import dataclass

@dataclass
class TradingConfig:
    """Configuration class for the GMM trading system"""
    
    # Data Configuration
    symbol: str = 'GC=F'  # Gold futures symbol
    interval: str = '1h'  # Time interval ('1m', '5m', '15m', '30m', '1h', '1d')
    period: str = '2y'    # Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', 'max')
    
    # Model Configuration
    confidence: float = 0.7           # Minimum confidence threshold for trades
    target_candle: int = 7            # Number of periods to predict ahead
    profit_perc: float = 1.0          # Take profit percentage
    stop_loss_perc: float = 0.5       # Stop loss percentage
    
    # GMM Model Parameters
    gmm_components_range: List[int] = None  # Range of GMM components to try
    gmm_covariance_types: List[str] = None  # Covariance types to test
    use_ensemble: bool = True               # Whether to use ensemble of models
    n_ensemble_models: int = 3              # Number of models in ensemble
    
    # Feature Engineering Parameters
    technical_indicators: Dict[str, bool] = None
    volatility_windows: List[int] = None
    momentum_periods: List[int] = None
    bollinger_stds: List[float] = None
    rsi_periods: List[int] = None
    
    # Training Parameters
    train_test_split: float = 0.8     # Proportion for training
    validation_splits: int = 3        # Number of time series cross-validation splits
    feature_selection_top_n: int = 30 # Top N features to select
    
    # Backtesting Parameters
    backtest_lookback_days: int = 30  # Days to use for backtesting
    initial_capital: float = 10000.0  # Starting portfolio value
    transaction_cost: float = 0.001   # Transaction cost as percentage
    
    # Risk Management
    max_position_size: float = 1.0    # Maximum position size (1.0 = 100% of capital)
    risk_free_rate: float = 0.02      # Risk-free rate for Sharpe ratio calculation
    max_drawdown_threshold: float = 0.15  # Maximum allowed drawdown
    
    # Output Configuration
    save_model: bool = True           # Whether to save trained models
    model_save_path: str = "./models/"  # Path to save models
    plot_results: bool = True         # Whether to plot results
    verbose: bool = True              # Verbose output
    
    def __post_init__(self):
        """Initialize default values for complex parameters"""
        if self.gmm_components_range is None:
            self.gmm_components_range = [2, 3, 4, 5]
        
        if self.gmm_covariance_types is None:
            self.gmm_covariance_types = ['full', 'tied', 'diag', 'spherical']
        
        if self.technical_indicators is None:
            self.technical_indicators = {
                'sma': True,
                'ema': True,
                'rsi': True,
                'macd': True,
                'bollinger_bands': True,
                'stochastic': True,
                'williams_r': True,
                'cci': True,
                'atr': True,
                'obv': True,
                'mfi': True,
                'fractal_features': True,
                'volatility_regimes': True
            }
        
        if self.volatility_windows is None:
            self.volatility_windows = [5, 10, 20, 30]
        
        if self.momentum_periods is None:
            self.momentum_periods = [5, 10, 15, 20]
        
        if self.bollinger_stds is None:
            self.bollinger_stds = [1.5, 2.0, 2.5]
        
        if self.rsi_periods is None:
            self.rsi_periods = [14, 21, 28]
        
        # Ensure model save directory exists
        os.makedirs(self.model_save_path, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            'symbol': self.symbol,
            'interval': self.interval,
            'period': self.period,
            'confidence': self.confidence,
            'target_candle': self.target_candle,
            'profit_perc': self.profit_perc,
            'stop_loss_perc': self.stop_loss_perc,
            'gmm_components_range': self.gmm_components_range,
            'gmm_covariance_types': self.gmm_covariance_types,
            'use_ensemble': self.use_ensemble,
            'n_ensemble_models': self.n_ensemble_models,
            'technical_indicators': self.technical_indicators,
            'volatility_windows': self.volatility_windows,
            'momentum_periods': self.momentum_periods,
            'bollinger_stds': self.bollinger_stds,
            'rsi_periods': self.rsi_periods,
            'train_test_split': self.train_test_split,
            'validation_splits': self.validation_splits,
            'feature_selection_top_n': self.feature_selection_top_n,
            'backtest_lookback_days': self.backtest_lookback_days,
            'initial_capital': self.initial_capital,
            'transaction_cost': self.transaction_cost,
            'max_position_size': self.max_position_size,
            'risk_free_rate': self.risk_free_rate,
            'max_drawdown_threshold': self.max_drawdown_threshold,
            'save_model': self.save_model,
            'model_save_path': self.model_save_path,
            'plot_results': self.plot_results,
            'verbose': self.verbose
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TradingConfig':
        """Create configuration from dictionary"""
        return cls(**config_dict)


# Default configuration instances for different trading styles

# Conservative trading configuration
CONSERVATIVE_CONFIG = TradingConfig(
    confidence=0.8,
    profit_perc=0.5,
    stop_loss_perc=0.25,
    target_candle=5,
    max_position_size=0.5,
    use_ensemble=True,
    n_ensemble_models=5
)

# Aggressive trading configuration
AGGRESSIVE_CONFIG = TradingConfig(
    confidence=0.6,
    profit_perc=2.0,
    stop_loss_perc=1.0,
    target_candle=10,
    max_position_size=1.0,
    use_ensemble=True,
    n_ensemble_models=3
)

# Scalping configuration (shorter timeframes)
SCALPING_CONFIG = TradingConfig(
    interval='15m',
    confidence=0.75,
    profit_perc=0.3,
    stop_loss_perc=0.15,
    target_candle=3,
    backtest_lookback_days=7,
    use_ensemble=False  # Single model for speed
)

# Swing trading configuration (longer timeframes)
SWING_CONFIG = TradingConfig(
    interval='4h',
    period='5y',
    confidence=0.7,
    profit_perc=3.0,
    stop_loss_perc=1.5,
    target_candle=12,
    backtest_lookback_days=90
)

# Research configuration (comprehensive analysis)
RESEARCH_CONFIG = TradingConfig(
    period='5y',
    confidence=0.65,
    use_ensemble=True,
    n_ensemble_models=7,
    validation_splits=5,
    feature_selection_top_n=50,
    backtest_lookback_days=180,
    verbose=True
)


def get_config(config_name: str = 'default') -> TradingConfig:
    """
    Get a predefined configuration
    
    Args:
        config_name: Name of configuration ('default', 'conservative', 'aggressive', 
                    'scalping', 'swing', 'research')
    
    Returns:
        TradingConfig instance
    """
    configs = {
        'default': TradingConfig(),
        'conservative': CONSERVATIVE_CONFIG,
        'aggressive': AGGRESSIVE_CONFIG,
        'scalping': SCALPING_CONFIG,
        'swing': SWING_CONFIG,
        'research': RESEARCH_CONFIG
    }
    
    if config_name not in configs:
        print(f"Warning: Unknown config '{config_name}', using default")
        config_name = 'default'
    
    return configs[config_name]


# Environment-specific overrides
def apply_environment_overrides(config: TradingConfig) -> TradingConfig:
    """
    Apply environment-specific configuration overrides
    """
    # Override with environment variables if they exist
    if os.getenv('TRADING_SYMBOL'):
        config.symbol = os.getenv('TRADING_SYMBOL')
    
    if os.getenv('TRADING_INTERVAL'):
        config.interval = os.getenv('TRADING_INTERVAL')
    
    if os.getenv('TRADING_CONFIDENCE'):
        config.confidence = float(os.getenv('TRADING_CONFIDENCE'))
    
    if os.getenv('TRADING_PROFIT_PCT'):
        config.profit_perc = float(os.getenv('TRADING_PROFIT_PCT'))
    
    if os.getenv('TRADING_STOP_LOSS_PCT'):
        config.stop_loss_perc = float(os.getenv('TRADING_STOP_LOSS_PCT'))
    
    if os.getenv('MODEL_SAVE_PATH'):
        config.model_save_path = os.getenv('MODEL_SAVE_PATH')
    
    return config


# Validation functions
def validate_config(config: TradingConfig) -> List[str]:
    """
    Validate configuration parameters
    
    Returns:
        List of validation errors (empty if valid)
    """
    errors = []
    
    # Basic validations
    if config.confidence < 0 or config.confidence > 1:
        errors.append("confidence must be between 0 and 1")
    
    if config.profit_perc <= 0:
        errors.append("profit_perc must be positive")
    
    if config.stop_loss_perc <= 0:
        errors.append("stop_loss_perc must be positive")
    
    if config.target_candle <= 0:
        errors.append("target_candle must be positive")
    
    if config.train_test_split <= 0 or config.train_test_split >= 1:
        errors.append("train_test_split must be between 0 and 1")
    
    if config.initial_capital <= 0:
        errors.append("initial_capital must be positive")
    
    if config.max_position_size <= 0 or config.max_position_size > 1:
        errors.append("max_position_size must be between 0 and 1")
    
    # Logical validations
    if config.stop_loss_perc >= config.profit_perc:
        errors.append("stop_loss_perc should be less than profit_perc for better risk/reward")
    
    return errors


# Example usage and testing
if __name__ == "__main__":
    # Test configuration creation and validation
    config = get_config('default')
    
    print("Default Configuration:")
    print(f"Symbol: {config.symbol}")
    print(f"Interval: {config.interval}")
    print(f"Confidence: {config.confidence}")
    print(f"Profit %: {config.profit_perc}")
    print(f"Stop Loss %: {config.stop_loss_perc}")
    
    # Validate configuration
    errors = validate_config(config)
    if errors:
        print("Configuration errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("✓ Configuration is valid")
    
    # Test different configurations
    print("\nAvailable configurations:")
    for name in ['conservative', 'aggressive', 'scalping', 'swing', 'research']:
        test_config = get_config(name)
        print(f"  {name}: confidence={test_config.confidence}, "
              f"profit={test_config.profit_perc}%, "
              f"stop_loss={test_config.stop_loss_perc}%")