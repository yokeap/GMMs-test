import pandas as pd
import numpy as np
import talib
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy import stats
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class EnhancedFeatureEngineering:
    """
    Enhanced feature engineering class that integrates GMM-based features
    and advanced technical indicators for gold price prediction
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.scaler = RobustScaler()  # More robust to outliers than StandardScaler
        self.pca = PCA(n_components=0.95)  # Keep 95% of variance
        self.gmm_models = {}
        
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add comprehensive technical indicators including volatility regime features
        """
        df = df.copy()
        
        # Price-based features
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Enhanced moving averages with different periods
        for period in [5, 10, 20, 50, 100]:
            df[f'sma_{period}'] = talib.SMA(df['Close'], timeperiod=period)
            df[f'ema_{period}'] = talib.EMA(df['Close'], timeperiod=period)
            df[f'price_sma_ratio_{period}'] = df['Close'] / df[f'sma_{period}']
            
        # Bollinger Bands with multiple standard deviations
        for std in [1.5, 2.0, 2.5]:
            upper, middle, lower = talib.BBANDS(df['Close'], timeperiod=20, nbdevup=std, nbdevdn=std)
            df[f'bb_upper_{std}'] = upper
            df[f'bb_lower_{std}'] = lower
            df[f'bb_width_{std}'] = (upper - lower) / middle
            df[f'bb_position_{std}'] = (df['Close'] - lower) / (upper - lower)
            
        # RSI with multiple periods
        for period in [14, 21, 28]:
            df[f'rsi_{period}'] = talib.RSI(df['Close'], timeperiod=period)
            
        # MACD variations
        macd, macd_signal, macd_hist = talib.MACD(df['Close'])
        df['macd'] = macd
        df['macd_signal'] = macd_signal
        df['macd_histogram'] = macd_hist
        df['macd_slope'] = df['macd'].diff()
        
        # Stochastic oscillators
        slowk, slowd = talib.STOCH(df['High'], df['Low'], df['Close'])
        df['stoch_k'] = slowk
        df['stoch_d'] = slowd
        df['stoch_diff'] = slowk - slowd
        
        # Williams %R
        df['williams_r'] = talib.WILLR(df['High'], df['Low'], df['Close'])
        
        # Average True Range and volatility measures
        df['atr'] = talib.ATR(df['High'], df['Low'], df['Close'], timeperiod=14)
        df['atr_ratio'] = df['atr'] / df['Close']
        
        # Garman-Klass volatility (if volume available)
        if 'Volume' in df.columns:
            df['gk_volatility'] = np.log(df['High'] / df['Low']) ** 2
            df['volume_sma'] = talib.SMA(df['Volume'], timeperiod=20)
            df['volume_ratio'] = df['Volume'] / df['volume_sma']
            
        # Price momentum indicators
        for period in [5, 10, 15, 20]:
            df[f'momentum_{period}'] = df['Close'] / df['Close'].shift(period) - 1
            df[f'roc_{period}'] = talib.ROC(df['Close'], timeperiod=period)
            
        # Commodity Channel Index
        df['cci'] = talib.CCI(df['High'], df['Low'], df['Close'], timeperiod=14)
        
        # Money Flow Index (if volume available)
        if 'Volume' in df.columns:
            df['mfi'] = talib.MFI(df['High'], df['Low'], df['Close'], df['Volume'], timeperiod=14)
            
        # On Balance Volume (if volume available)
        if 'Volume' in df.columns:
            df['obv'] = talib.OBV(df['Close'], df['Volume'])
            df['obv_sma'] = talib.SMA(df['obv'], timeperiod=10)
            
        return df
    
    def add_volatility_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add volatility regime identification features using rolling statistics
        """
        df = df.copy()
        
        # Rolling volatility with different windows
        for window in [5, 10, 20, 30]:
            df[f'rolling_vol_{window}'] = df['returns'].rolling(window).std() * np.sqrt(252)
            df[f'rolling_skew_{window}'] = df['returns'].rolling(window).skew()
            df[f'rolling_kurt_{window}'] = df['returns'].rolling(window).kurt()
            
        # Volatility of volatility
        df['vol_of_vol'] = df['rolling_vol_20'].rolling(20).std()
        
        # Regime change indicators
        df['vol_regime_change'] = (df['rolling_vol_20'] > df['rolling_vol_20'].rolling(60).quantile(0.8)).astype(int)
        
        # High-low volatility
        df['hl_volatility'] = (df['High'] - df['Low']) / df['Close']
        df['hl_volatility_ma'] = df['hl_volatility'].rolling(20).mean()
        
        # Intraday return
        df['intraday_return'] = (df['Close'] - df['Open']) / df['Open']
        
        return df
    
    def add_fractal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add fractal and pattern-based features
        """
        df = df.copy()
        
        # Support and resistance levels using fractals
        def find_fractals(high, low, n=5):
            fractal_high = []
            fractal_low = []
            
            for i in range(n, len(high) - n):
                # Fractal high
                if all(high[i] > high[i-j] for j in range(1, n+1)) and \
                   all(high[i] > high[i+j] for j in range(1, n+1)):
                    fractal_high.append(high[i])
                else:
                    fractal_high.append(np.nan)
                    
                # Fractal low
                if all(low[i] < low[i-j] for j in range(1, n+1)) and \
                   all(low[i] < low[i+j] for j in range(1, n+1)):
                    fractal_low.append(low[i])
                else:
                    fractal_low.append(np.nan)
            
            # Pad with NaN
            fractal_high = [np.nan] * n + fractal_high + [np.nan] * n
            fractal_low = [np.nan] * n + fractal_low + [np.nan] * n
            
            return fractal_high, fractal_low
        
        fractal_highs, fractal_lows = find_fractals(df['High'].values, df['Low'].values)
        df['fractal_high'] = fractal_highs
        df['fractal_low'] = fractal_lows
        
        # Distance to nearest support/resistance
        df['resistance_distance'] = df['fractal_high'].fillna(method='ffill') - df['Close']
        df['support_distance'] = df['Close'] - df['fractal_low'].fillna(method='ffill')
        
        return df
    
    def add_gmm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add GMM-based features for regime identification and clustering
        """
        df = df.copy()
        
        # Prepare features for GMM clustering
        gmm_features = [
            'returns', 'rolling_vol_20', 'rsi_14', 'macd', 'atr_ratio',
            'bb_position_2.0', 'stoch_k', 'williams_r'
        ]
        
        # Create feature matrix (remove NaN values for GMM)
        feature_matrix = df[gmm_features].dropna()
        
        if len(feature_matrix) > 100:  # Ensure sufficient data for GMM
            # Normalize features
            normalized_features = self.scaler.fit_transform(feature_matrix)
            
            # Fit multiple GMMs with different components
            for n_components in [2, 3, 4, 5]:
                gmm = GaussianMixture(
                    n_components=n_components,
                    covariance_type='full',
                    random_state=42,
                    max_iter=200
                )
                
                # Fit GMM and get cluster assignments
                cluster_labels = gmm.fit_predict(normalized_features)
                probabilities = gmm.predict_proba(normalized_features)
                
                # Store GMM model for future predictions
                self.gmm_models[f'gmm_{n_components}'] = {
                    'model': gmm,
                    'scaler': self.scaler,
                    'features': gmm_features
                }
                
                # Add cluster features to dataframe
                cluster_col = f'gmm_cluster_{n_components}'
                df.loc[feature_matrix.index, cluster_col] = cluster_labels
                
                # Add probability features (max probability and entropy)
                max_prob = np.max(probabilities, axis=1)
                entropy = -np.sum(probabilities * np.log(probabilities + 1e-10), axis=1)
                
                df.loc[feature_matrix.index, f'gmm_max_prob_{n_components}'] = max_prob
                df.loc[feature_matrix.index, f'gmm_entropy_{n_components}'] = entropy
                
                # Add component-specific probabilities
                for i in range(n_components):
                    df.loc[feature_matrix.index, f'gmm_prob_{n_components}_comp_{i}'] = probabilities[:, i]
        
        # Add regime-specific features based on clusters
        if 'gmm_cluster_3' in df.columns:
            for cluster in range(3):
                cluster_mask = df['gmm_cluster_3'] == cluster
                df[f'in_regime_{cluster}'] = cluster_mask.astype(int)
                
                # Rolling regime persistence
                df[f'regime_{cluster}_persistence'] = df[f'in_regime_{cluster}'].rolling(10).sum()
        
        return df
    
    def add_lagged_features(self, df: pd.DataFrame, lags: list = [1, 2, 3, 5, 7, 10]) -> pd.DataFrame:
        """
        Add lagged features for time series modeling
        """
        df = df.copy()
        
        # Key features to lag
        lag_features = [
            'Close', 'returns', 'rolling_vol_20', 'rsi_14', 'macd',
            'bb_position_2.0', 'atr_ratio'
        ]
        
        for feature in lag_features:
            if feature in df.columns:
                for lag in lags:
                    df[f'{feature}_lag_{lag}'] = df[feature].shift(lag)
                    
        # Add rolling statistics of key features
        for feature in ['returns', 'rolling_vol_20']:
            if feature in df.columns:
                for window in [5, 10, 20]:
                    df[f'{feature}_ma_{window}'] = df[feature].rolling(window).mean()
                    df[f'{feature}_std_{window}'] = df[feature].rolling(window).std()
        
        return df
    
    def add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add interaction features between different indicators
        """
        df = df.copy()
        
        # RSI-Volume interaction (if volume available)
        if 'Volume' in df.columns and 'rsi_14' in df.columns:
            df['rsi_volume_interaction'] = df['rsi_14'] * df['volume_ratio']
        
        # MACD-Volatility interaction
        if 'macd' in df.columns and 'rolling_vol_20' in df.columns:
            df['macd_vol_interaction'] = df['macd'] * df['rolling_vol_20']
        
        # Bollinger Band position and RSI interaction
        if 'bb_position_2.0' in df.columns and 'rsi_14' in df.columns:
            df['bb_rsi_interaction'] = df['bb_position_2.0'] * df['rsi_14']
        
        # Momentum-Volatility regimes
        if 'momentum_10' in df.columns and 'rolling_vol_20' in df.columns:
            df['momentum_vol_regime'] = np.where(
                (df['momentum_10'] > 0) & (df['rolling_vol_20'] > df['rolling_vol_20'].rolling(50).median()),
                1,  # High momentum, high volatility
                np.where(
                    (df['momentum_10'] < 0) & (df['rolling_vol_20'] > df['rolling_vol_20'].rolling(50).median()),
                    -1,  # Negative momentum, high volatility
                    0  # Low volatility regime
                )
            )
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main feature engineering pipeline
        """
        print("Starting feature engineering...")
        
        # Apply all feature engineering steps
        df = self.add_technical_indicators(df)
        print("✓ Technical indicators added")
        
        df = self.add_volatility_regime_features(df)
        print("✓ Volatility regime features added")
        
        df = self.add_fractal_features(df)
        print("✓ Fractal features added")
        
        df = self.add_gmm_features(df)
        print("✓ GMM-based features added")
        
        df = self.add_lagged_features(df)
        print("✓ Lagged features added")
        
        df = self.add_interaction_features(df)
        print("✓ Interaction features added")
        
        # Remove rows with too many NaN values
        nan_threshold = 0.5  # Remove rows with >50% NaN values
        df = df.dropna(thresh=int(len(df.columns) * nan_threshold))
        
        print(f"Feature engineering completed. Shape: {df.shape}")
        return df
    
    def get_feature_importance_by_gmm(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate feature importance based on GMM cluster separation
        """
        if 'gmm_cluster_3' not in df.columns:
            return {}
            
        feature_importance = {}
        numeric_features = df.select_dtypes(include=[np.number]).columns
        
        for feature in numeric_features:
            if feature.startswith('gmm_'):
                continue
                
            # Calculate separation between clusters for this feature
            cluster_means = []
            for cluster in range(3):
                cluster_data = df[df['gmm_cluster_3'] == cluster][feature].dropna()
                if len(cluster_data) > 0:
                    cluster_means.append(cluster_data.mean())
            
            if len(cluster_means) > 1:
                # Use coefficient of variation of cluster means as importance measure
                importance = np.std(cluster_means) / (np.mean(cluster_means) + 1e-10)
                feature_importance[feature] = abs(importance)
        
        return feature_importance

def define_target_labels(df: pd.DataFrame, target_candle: int = 7, 
                        profit_threshold: float = 0.01, loss_threshold: float = 0.005) -> np.ndarray:
    """
    Enhanced target label definition using forward-looking returns and risk-adjusted thresholds
    
    Returns:
    -1: Strong sell signal (high confidence short)
     0: Neutral/hold (uncertain direction)
     1: Strong buy signal (high confidence long)
    """
    df = df.copy()
    
    # Calculate forward returns
    future_returns = df['Close'].pct_change(target_candle).shift(-target_candle)
    
    # Calculate rolling volatility for adaptive thresholds
    rolling_vol = df['returns'].rolling(20).std()
    
    # Adaptive thresholds based on volatility
    adaptive_profit_threshold = profit_threshold * (1 + rolling_vol)
    adaptive_loss_threshold = -loss_threshold * (1 + rolling_vol)
    
    # Initialize labels
    labels = np.zeros(len(df))
    
    # Strong buy signals
    strong_buy_mask = (
        (future_returns > adaptive_profit_threshold) &
        (df.get('gmm_max_prob_3', 0.5) > 0.7) &  # High GMM confidence
        (df.get('rsi_14', 50) < 70) &  # Not overbought
        (df.get('bb_position_2.0', 0.5) < 0.8)  # Not at top of Bollinger Band
    )
    
    # Strong sell signals
    strong_sell_mask = (
        (future_returns < adaptive_loss_threshold) &
        (df.get('gmm_max_prob_3', 0.5) > 0.7) &  # High GMM confidence
        (df.get('rsi_14', 50) > 30) &  # Not oversold
        (df.get('bb_position_2.0', 0.5) > 0.2)  # Not at bottom of Bollinger Band
    )
    
    labels[strong_buy_mask] = 1
    labels[strong_sell_mask] = -1
    
    return labels