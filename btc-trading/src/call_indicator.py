# ok 

"""
Technical Indicators Module
===========================

A comprehensive module for calculating technical indicators for financial data.
Compatible with OHLCV data format.

Usage:
    import technical_indicators as indicator
    df_ready = indicator.prepare_lstm_data(df)

Author: Technical Analysis Team
Version: 1.0
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def calculate_comprehensive_indicators(df):
    """
    Calculate comprehensive technical indicators based on the provided list
    Input: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
    Output: DataFrame with additional indicator columns
    """
    
    # I. Các Chỉ Báo/Đặc Trưng liên quan đến Giá & Lợi suất (Price Action & Returns)
    
    # Basic price features
    df['price_returns_pct'] = df['close'].pct_change() * 100
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    # ROC (Rate of Change)
    df['price_roc_3'] = ((df['close'] - df['close'].shift(3)) / df['close'].shift(3)) * 100
    df['price_roc_6'] = ((df['close'] - df['close'].shift(6)) / df['close'].shift(6)) * 100
    df['price_roc_12'] = ((df['close'] - df['close'].shift(12)) / df['close'].shift(12)) * 100
    df['roc_12'] = df['price_roc_12']
    df['roc_24'] = ((df['close'] - df['close'].shift(24)) / df['close'].shift(24)) * 100
    
    # High-Low spread ratio
    df['high_low_spread_ratio'] = (df['high'] - df['low']) / df['close']
    
    # Close vs Open ratio
    df['close_vs_open_ratio'] = df['close'] / df['open']
    
    # Price position in range
    df['price_position_in_range'] = (df['close'] - df['low']) / (df['high'] - df['low'])
    
    # Range expansion/contraction
    df['range_expansion'] = (df['high'] - df['low']) / (df['high'] - df['low']).rolling(14).mean()
    
    # II. Các Chỉ Báo Xu hướng (Trend Indicators)
    
    # EMA indicators
    df['ema_9'] = df['close'].ewm(span=9).mean()
    df['ema_21'] = df['close'].ewm(span=21).mean()
    df['ema_50'] = df['close'].ewm(span=50).mean()
    df['ema_100'] = df['close'].ewm(span=100).mean()
    df['ema_200'] = df['close'].ewm(span=200).mean()
    
    # EMA distances
    df['ema_distance_9'] = (df['close'] - df['ema_9']) / df['ema_9'] * 100
    df['ema_distance_21'] = (df['close'] - df['ema_21']) / df['ema_21'] * 100
    df['ema_distance_50'] = (df['close'] - df['ema_50']) / df['ema_50'] * 100
    
    # EMA system (12, 26, 50)
    df['ema_12'] = df['close'].ewm(span=12).mean()
    df['ema_26'] = df['close'].ewm(span=26).mean()
    
    # EMA cross signals
    df['ema_cross_12_26'] = np.where(df['ema_12'] > df['ema_26'], 1, -1)
    df['ema_cross_9_21'] = np.where(df['ema_9'] > df['ema_21'], 1, -1)
    
    # Multi-timeframe trend alignment
    df['trend_alignment'] = np.where(
        (df['ema_9'] > df['ema_21']) & (df['ema_21'] > df['ema_50']), 1,
        np.where((df['ema_9'] < df['ema_21']) & (df['ema_21'] < df['ema_50']), -1, 0)
    )
    
    # MACD
    df['macd_line'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd_line'].ewm(span=9).mean()
    df['macd_histogram'] = df['macd_line'] - df['macd_signal']
    
    # MACD fast settings (8,17,9)
    ema_8 = df['close'].ewm(span=8).mean()
    ema_17 = df['close'].ewm(span=17).mean()
    df['macd_fast'] = ema_8 - ema_17
    df['macd_fast_signal'] = df['macd_fast'].ewm(span=9).mean()
    
    # ADX (Average Directional Index)
    df['adx_14'] = calculate_adx(df, 14)
    
    # Parabolic SAR
    df['parabolic_sar'] = calculate_parabolic_sar(df)
    
    # Aroon Oscillator
    df['aroon_up'], df['aroon_down'] = calculate_aroon(df, 14)
    df['aroon_oscillator'] = df['aroon_up'] - df['aroon_down']
    
    # TRIX
    df['trix'] = calculate_trix(df, 14)
    
    # III. Các Chỉ Báo Dao động (Oscillators)
    
    # RSI
    df['rsi_14'] = calculate_rsi(df['close'], 14)
    df['rsi_21'] = calculate_rsi(df['close'], 21)
    df['rsi_9'] = calculate_rsi(df['close'], 9)
    
    # Stochastic RSI
    df['stoch_rsi'] = calculate_stochastic_rsi(df['close'], 14)
    
    # Stochastic K%D
    df['stoch_k'], df['stoch_d'] = calculate_stochastic(df, 14, 3, 3)
    df['stoch_k_fast'], df['stoch_d_fast'] = calculate_stochastic(df, 5, 3, 3)
    
    # Williams %R
    df['williams_r'] = calculate_williams_r(df, 14)
    
    # CCI (Commodity Channel Index)
    df['cci_14'] = calculate_cci(df, 14)
    df['cci_20'] = calculate_cci(df, 20)
    
    # Coppock Curve
    df['coppock_curve'] = calculate_coppock_curve(df)
    
    # Ultimate Oscillator
    df['ultimate_oscillator'] = calculate_ultimate_oscillator(df)
    
    # CMO (Chande Momentum Oscillator)
    df['cmo'] = calculate_cmo(df['close'], 14)
    
    # Momentum indicators
    df['momentum_10'] = df['close'] / df['close'].shift(10) - 1
    df['momentum_14'] = df['close'] / df['close'].shift(14) - 1
    
    # Price velocity and acceleration
    df['price_velocity'] = df['close'].diff()
    df['price_acceleration'] = df['price_velocity'].diff()
    
    # Tick direction momentum
    df['tick_direction'] = np.where(df['close'] > df['close'].shift(1), 1, -1)
    df['tick_momentum_5'] = df['tick_direction'].rolling(5).sum()
    
    # Consecutive direction counts
    df['consecutive_up'] = calculate_consecutive_direction(df['close'], direction='up')
    df['consecutive_down'] = calculate_consecutive_direction(df['close'], direction='down')
    
    # IV. Các Chỉ Báo Khối lượng (Volume Indicators)
    
    # Volume indicators
    df['volume_sma_20'] = df['volume'].rolling(20).mean()
    df['volume_sma_14'] = df['volume'].rolling(14).mean()
    df['volume_delta_20'] = (df['volume'] - df['volume_sma_20']) / df['volume_sma_20']
    df['volume_delta_14'] = (df['volume'] - df['volume_sma_14']) / df['volume_sma_14']
    
    # OBV (On Balance Volume)
    df['obv'] = calculate_obv(df)
    df['obv_roc'] = df['obv'].pct_change()
    
    # VWAP
    df['vwap'] = calculate_vwap(df)
    df['vwap_deviation'] = (df['close'] - df['vwap']) / df['vwap'] * 100
    
    # Volume spikes
    df['volume_spike_14'] = df['volume'] / df['volume_sma_14']
    df['volume_spike_28'] = df['volume'] / df['volume'].rolling(28).mean()
    
    # Volume-price correlation
    df['volume_price_corr'] = df['volume'].rolling(20).corr(df['close'])
    
    # Chaikin Money Flow
    df['cmf'] = calculate_chaikin_money_flow(df, 20)
    
    # Price Volume Trend
    df['pvt'] = calculate_price_volume_trend(df)
    
    # V. Các Chỉ Báo Biến động (Volatility Indicators)
    
    # Bollinger Bands
    df['bb_upper'], df['bb_middle'], df['bb_lower'] = calculate_bollinger_bands(df, 20, 2)
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
    df['bb_squeeze'] = df['bb_width'] < df['bb_width'].rolling(20).quantile(0.1)
    
    # ATR (Average True Range)
    df['atr_14'] = calculate_atr(df, 14)
    df['atr_normalized'] = df['atr_14'] / df['close']
    
    # True Range
    df['true_range'] = calculate_true_range(df)
    df['true_range_normalized'] = df['true_range'] / df['close']
    
    # Keltner Channels
    df['kc_upper'], df['kc_middle'], df['kc_lower'] = calculate_keltner_channels(df, 20, 2)
    
    # Volatility percentile ranking
    df['volatility_percentile'] = df['atr_14'].rolling(252).rank(pct=True) * 100
    
    # VI. Các Chỉ Báo Cấu trúc Thị trường & Mô hình (Market Structure & Pattern Indicators)
    
    # Fibonacci levels (simplified)
    df['fib_retracement'] = calculate_fibonacci_retracement(df)
    
    # Price patterns
    df['engulfing_bullish'] = detect_engulfing_pattern(df, bullish=True)
    df['engulfing_bearish'] = detect_engulfing_pattern(df, bullish=False)
    df['hammer'] = detect_hammer_pattern(df)
    df['shooting_star'] = detect_shooting_star_pattern(df)
    df['doji'] = detect_doji_pattern(df)
    
    # Distance to key levels
    df['distance_to_high_20'] = (df['close'] - df['high'].rolling(20).max()) / df['close'] * 100
    df['distance_to_low_20'] = (df['close'] - df['low'].rolling(20).min()) / df['close'] * 100
    
    # Breakout signals
    df['breakout_up'] = df['close'] > df['high'].rolling(20).max().shift(1)
    df['breakout_down'] = df['close'] < df['low'].rolling(20).min().shift(1)
    
    # VII. Các Chỉ Báo Thống kê & Chuỗi thời gian (Statistical & Time Series Indicators)
    
    # Rolling statistics
    df['rolling_mean_14'] = df['close'].rolling(14).mean()
    df['rolling_std_14'] = df['close'].rolling(14).std()
    df['rolling_skew_14'] = df['close'].rolling(14).skew()
    df['rolling_kurtosis_14'] = df['close'].rolling(14).apply(lambda x: x.kurtosis() if hasattr(x, 'kurtosis') else 0)
    
    df['rolling_mean_28'] = df['close'].rolling(28).mean()
    df['rolling_std_28'] = df['close'].rolling(28).std()
    df['rolling_skew_28'] = df['close'].rolling(28).skew()
    df['rolling_kurtosis_28'] = df['close'].rolling(28).apply(lambda x: x.kurtosis() if hasattr(x, 'kurtosis') else 0)
    
    # Lagged correlations (autocorrelation)
    df['autocorr_1'] = df['close'].rolling(20).apply(lambda x: x.autocorr(lag=1) if len(x) > 1 else np.nan)
    df['autocorr_5'] = df['close'].rolling(20).apply(lambda x: x.autocorr(lag=5) if len(x) > 5 else np.nan)
    
    # Mass Index
    df['mass_index'] = calculate_mass_index(df, 9, 25)
    
    # VIII. Các Chỉ Báo liên quan đến Thời gian/Phiên giao dịch (Time/Session-based Indicators)
    
    # Time-based features (assuming datetime index)
    try:
        if 'time' in df.columns:
            time_col = pd.to_datetime(df['time'])
        elif isinstance(df.index, pd.DatetimeIndex):
            time_col = df.index
        else:
            time_col = None
            
        if time_col is not None:
            df['hour_of_day'] = time_col.hour
            df['day_of_week'] = time_col.dayofweek
            df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    except:
        # If time parsing fails, create dummy time features
        df['hour_of_day'] = 0
        df['day_of_week'] = 0
        df['hour_sin'] = 0
        df['hour_cos'] = 1
        df['dow_sin'] = 0
        df['dow_cos'] = 1
    
    # IX. Các Chỉ Báo liên quan đến Thanh khoản (Liquidity Indicators)
    
    # Bid-ask spread proxy
    df['bid_ask_spread_proxy'] = (df['high'] - df['low']) / df['close']
    
    # Amihud illiquidity ratio
    df['amihud_illiquidity'] = np.abs(df['price_returns_pct']) / (df['volume'] + 1e-10)
    
    return df


# Helper functions for complex indicators

def calculate_adx(df, period=14):
    """Calculate Average Directional Index"""
    try:
        high_diff = df['high'].diff()
        low_diff = df['low'].diff()
        
        plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
        minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)
        
        tr = calculate_true_range(df)
        
        plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(span=period).mean() / tr.ewm(span=period).mean())
        minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(span=period).mean() / tr.ewm(span=period).mean())
        
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.ewm(span=period).mean()
        
        return adx.fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_parabolic_sar(df, af=0.02, max_af=0.2):
    """Calculate Parabolic SAR"""
    try:
        high = df['high'].values
        low = df['low'].values
        
        psar = np.zeros(len(df))
        psar[0] = low[0]
        bull = True
        af_val = af
        ep = low[0]
        hp = high[0]
        lp = low[0]
        
        for i in range(1, len(df)):
            if bull:
                psar[i] = psar[i-1] + af_val * (hp - psar[i-1])
            else:
                psar[i] = psar[i-1] + af_val * (lp - psar[i-1])
            
            reverse = False
            
            if bull:
                if low[i] <= psar[i]:
                    bull = False
                    reverse = True
                    psar[i] = hp
                    lp = low[i]
                    af_val = af
            else:
                if high[i] >= psar[i]:
                    bull = True
                    reverse = True
                    psar[i] = lp
                    hp = high[i]
                    af_val = af
            
            if not reverse:
                if bull:
                    if high[i] > hp:
                        hp = high[i]
                        af_val = min(af_val + af, max_af)
                    if i > 1:
                        psar[i] = min(psar[i], min(low[i-1], low[max(0, i-2)]))
                else:
                    if low[i] < lp:
                        lp = low[i]
                        af_val = min(af_val + af, max_af)
                    if i > 1:
                        psar[i] = max(psar[i], max(high[i-1], high[max(0, i-2)]))
        
        return pd.Series(psar, index=df.index)
    except:
        return pd.Series(df['close'], index=df.index)

def calculate_aroon(df, period=14):
    """Calculate Aroon Up and Aroon Down"""
    try:
        aroon_up = []
        aroon_down = []
        
        for i in range(len(df)):
            if i < period:
                aroon_up.append(np.nan)
                aroon_down.append(np.nan)
            else:
                high_slice = df['high'].iloc[max(0, i-period+1):i+1]
                low_slice = df['low'].iloc[max(0, i-period+1):i+1]
                
                periods_since_high = len(high_slice) - 1 - high_slice.argmax()
                periods_since_low = len(low_slice) - 1 - low_slice.argmin()
                
                aroon_up.append(((period - periods_since_high) / period) * 100)
                aroon_down.append(((period - periods_since_low) / period) * 100)
        
        return pd.Series(aroon_up, index=df.index), pd.Series(aroon_down, index=df.index)
    except:
        return pd.Series(50, index=df.index), pd.Series(50, index=df.index)

def calculate_trix(df, period=14):
    """Calculate TRIX momentum oscillator"""
    try:
        ema1 = df['close'].ewm(span=period).mean()
        ema2 = ema1.ewm(span=period).mean()
        ema3 = ema2.ewm(span=period).mean()
        trix = ema3.pct_change() * 10000
        return trix.fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_rsi(series, period=14):
    """Calculate Relative Strength Index"""
    try:
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)
    except:
        return pd.Series(50, index=series.index)

def calculate_stochastic_rsi(series, period=14):
    """Calculate Stochastic RSI"""
    try:
        rsi = calculate_rsi(series, period)
        stoch_rsi = (rsi - rsi.rolling(period, min_periods=1).min()) / (rsi.rolling(period, min_periods=1).max() - rsi.rolling(period, min_periods=1).min() + 1e-10) * 100
        return stoch_rsi.fillna(50)
    except:
        return pd.Series(50, index=series.index)

def calculate_stochastic(df, k_period=14, d_period=3, smooth_k=3):
    """Calculate Stochastic K% and D%"""
    try:
        lowest_low = df['low'].rolling(window=k_period, min_periods=1).min()
        highest_high = df['high'].rolling(window=k_period, min_periods=1).max()
        
        k_percent = ((df['close'] - lowest_low) / (highest_high - lowest_low + 1e-10)) * 100
        k_percent_smooth = k_percent.rolling(window=smooth_k, min_periods=1).mean()
        d_percent = k_percent_smooth.rolling(window=d_period, min_periods=1).mean()
        
        return k_percent_smooth.fillna(50), d_percent.fillna(50)
    except:
        return pd.Series(50, index=df.index), pd.Series(50, index=df.index)

def calculate_williams_r(df, period=14):
    """Calculate Williams %R"""
    try:
        highest_high = df['high'].rolling(window=period, min_periods=1).max()
        lowest_low = df['low'].rolling(window=period, min_periods=1).min()
        wr = ((highest_high - df['close']) / (highest_high - lowest_low + 1e-10)) * -100
        return wr.fillna(-50)
    except:
        return pd.Series(-50, index=df.index)

def calculate_cci(df, period=14):
    """Calculate Commodity Channel Index"""
    try:
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        sma = typical_price.rolling(window=period, min_periods=1).mean()
        mad = typical_price.rolling(window=period, min_periods=1).apply(lambda x: np.mean(np.abs(x - x.mean())) if len(x) > 0 else 0)
        cci = (typical_price - sma) / (0.015 * mad + 1e-10)
        return cci.fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_coppock_curve(df):
    """Calculate Coppock Curve"""
    try:
        roc_14 = df['close'].pct_change(14) * 100
        roc_11 = df['close'].pct_change(11) * 100
        coppock = (roc_14 + roc_11).rolling(10, min_periods=1).mean()
        return coppock.fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_ultimate_oscillator(df, period1=7, period2=14, period3=28):
    """Calculate Ultimate Oscillator"""
    try:
        tr = calculate_true_range(df)
        close_prev = df['close'].shift(1)
        low_min_close_prev = np.minimum(df['low'], close_prev)
        buying_pressure = df['close'] - low_min_close_prev
        
        avg1 = buying_pressure.rolling(period1, min_periods=1).sum() / (tr.rolling(period1, min_periods=1).sum() + 1e-10)
        avg2 = buying_pressure.rolling(period2, min_periods=1).sum() / (tr.rolling(period2, min_periods=1).sum() + 1e-10)
        avg3 = buying_pressure.rolling(period3, min_periods=1).sum() / (tr.rolling(period3, min_periods=1).sum() + 1e-10)
        
        uo = 100 * ((4 * avg1) + (2 * avg2) + avg3) / 7
        return uo.fillna(50)
    except:
        return pd.Series(50, index=df.index)

def calculate_cmo(series, period=14):
    """Calculate Chande Momentum Oscillator"""
    try:
        delta = series.diff()
        gain = delta.where(delta > 0, 0).rolling(period, min_periods=1).sum()
        loss = -delta.where(delta < 0, 0).rolling(period, min_periods=1).sum()
        cmo = 100 * (gain - loss) / (gain + loss + 1e-10)
        return cmo.fillna(0)
    except:
        return pd.Series(0, index=series.index)

def calculate_consecutive_direction(series, direction='up'):
    """Calculate consecutive up/down movements"""
    try:
        if direction == 'up':
            condition = series > series.shift(1)
        else:
            condition = series < series.shift(1)
        
        consecutive = condition.astype(int)
        groups = (condition != condition.shift()).cumsum()
        consecutive = consecutive.groupby(groups).cumsum()
        consecutive[~condition] = 0
        
        return consecutive.fillna(0)
    except:
        return pd.Series(0, index=series.index)

def calculate_obv(df):
    """Calculate On Balance Volume"""
    try:
        obv = (df['volume'] * np.sign(df['close'].diff())).fillna(0).cumsum()
        return obv
    except:
        return pd.Series(0, index=df.index)

def calculate_vwap(df):
    """Calculate Volume Weighted Average Price"""
    try:
        vwap = (df['close'] * df['volume']).cumsum() / (df['volume'].cumsum() + 1e-10)
        return vwap.fillna(df['close'])
    except:
        return df['close']

def calculate_chaikin_money_flow(df, period=20):
    """Calculate Chaikin Money Flow"""
    try:
        mf_multiplier = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low'] + 1e-10)
        mf_volume = mf_multiplier * df['volume']
        cmf = mf_volume.rolling(period, min_periods=1).sum() / (df['volume'].rolling(period, min_periods=1).sum() + 1e-10)
        return cmf.fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_price_volume_trend(df):
    """Calculate Price Volume Trend"""
    try:
        pvt = (df['volume'] * df['close'].pct_change()).fillna(0).cumsum()
        return pvt
    except:
        return pd.Series(0, index=df.index)

def calculate_bollinger_bands(df, period=20, std_dev=2):
    """Calculate Bollinger Bands"""
    try:
        sma = df['close'].rolling(window=period, min_periods=1).mean()
        std = df['close'].rolling(window=period, min_periods=1).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return upper_band.fillna(df['close']), sma.fillna(df['close']), lower_band.fillna(df['close'])
    except:
        return df['close'], df['close'], df['close']

def calculate_atr(df, period=14):
    """Calculate Average True Range"""
    try:
        tr = calculate_true_range(df)
        atr = tr.rolling(window=period, min_periods=1).mean()
        return atr.fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_true_range(df):
    """Calculate True Range"""
    try:
        high_low = df['high'] - df['low']
        high_close_prev = np.abs(df['high'] - df['close'].shift(1))
        low_close_prev = np.abs(df['low'] - df['close'].shift(1))
        tr = np.maximum(high_low, np.maximum(high_close_prev, low_close_prev))
        return pd.Series(tr, index=df.index).fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_keltner_channels(df, period=20, multiplier=2):
    """Calculate Keltner Channels"""
    try:
        ema = df['close'].ewm(span=period).mean()
        atr = calculate_atr(df, period)
        upper = ema + (multiplier * atr)
        lower = ema - (multiplier * atr)
        return upper.fillna(df['close']), ema.fillna(df['close']), lower.fillna(df['close'])
    except:
        return df['close'], df['close'], df['close']

def calculate_fibonacci_retracement(df, period=50):
    """Calculate Fibonacci retracement levels (simplified)"""
    try:
        high = df['high'].rolling(period, min_periods=1).max()
        low = df['low'].rolling(period, min_periods=1).min()
        fib_level = (df['close'] - low) / (high - low + 1e-10)
        return fib_level.fillna(0.5)
    except:
        return pd.Series(0.5, index=df.index)

def detect_engulfing_pattern(df, bullish=True):
    """Detect Engulfing candlestick pattern"""
    try:
        if bullish:
            condition = ((df['close'].shift(1) < df['open'].shift(1)) &  # Previous red candle
                        (df['close'] > df['open']) &  # Current green candle
                        (df['open'] < df['close'].shift(1)) &  # Current open below previous close
                        (df['close'] > df['open'].shift(1)))  # Current close above previous open
        else:
            condition = ((df['close'].shift(1) > df['open'].shift(1)) &  # Previous green candle
                        (df['close'] < df['open']) &  # Current red candle
                        (df['open'] > df['close'].shift(1)) &  # Current open above previous close
                        (df['close'] < df['open'].shift(1)))  # Current close below previous open
        return condition.astype(int).fillna(0)
    except:
        return pd.Series(0, index=df.index)

def detect_hammer_pattern(df):
    """Detect Hammer candlestick pattern"""
    try:
        body_size = np.abs(df['close'] - df['open'])
        lower_shadow = np.minimum(df['open'], df['close']) - df['low']
        upper_shadow = df['high'] - np.maximum(df['open'], df['close'])
        
        condition = ((lower_shadow > 2 * body_size) &  # Long lower shadow
                    (upper_shadow < body_size) &  # Short upper shadow
                    (body_size > 0))  # Has a body
        return condition.astype(int).fillna(0)
    except:
        return pd.Series(0, index=df.index)

def detect_shooting_star_pattern(df):
    """Detect Shooting Star candlestick pattern"""
    try:
        body_size = np.abs(df['close'] - df['open'])
        lower_shadow = np.minimum(df['open'], df['close']) - df['low']
        upper_shadow = df['high'] - np.maximum(df['open'], df['close'])
        
        condition = ((upper_shadow > 2 * body_size) &  # Long upper shadow
                    (lower_shadow < body_size) &  # Short lower shadow
                    (body_size > 0))  # Has a body
        return condition.astype(int).fillna(0)
    except:
        return pd.Series(0, index=df.index)

def detect_doji_pattern(df):
    """Detect Doji candlestick pattern"""
    try:
        body_size = np.abs(df['close'] - df['open'])
        total_range = df['high'] - df['low']
        
        condition = body_size < (total_range * 0.1)  # Body is less than 10% of total range
        return condition.astype(int).fillna(0)
    except:
        return pd.Series(0, index=df.index)

def calculate_mass_index(df, ema_period=9, mi_period=25):
    """Calculate Mass Index"""
    try:
        high_low_ratio = (df['high'] - df['low']) / (df['close'] + 1e-10)
        ema1 = high_low_ratio.ewm(span=ema_period).mean()
        ema2 = ema1.ewm(span=ema_period).mean()
        mass_index = (ema1 / (ema2 + 1e-10)).rolling(mi_period, min_periods=1).sum()
        return mass_index.fillna(25)
    except:
        return pd.Series(25, index=df.index)


def prepare_lstm_data(df):
    """
    Main function: Calculate all technical indicators and return processed DataFrame
    
    Args:
        df (pd.DataFrame): Raw OHLCV data with time column
    
    Returns:
        pd.DataFrame: Processed DataFrame with time column first and all indicators
    """
    
    # Calculate comprehensive technical indicators
    df_processed = calculate_comprehensive_indicators(df.copy())
    
    # Get time column name (assume it's the first column or contains 'time')
    time_col = None
    for col in df.columns:
        if 'time' in col.lower() or 'date' in col.lower() or df[col].dtype == 'datetime64[ns]':
            time_col = col
            break
    
    if time_col is None:
        # If no time column found, assume first column is time
        time_col = df.columns[0]
    
    # Get all columns except the time column
    feature_cols = [col for col in df_processed.columns if col != time_col]
    
    # Reorder: time column first, then all features
    final_columns = [time_col] + feature_cols
    
    print(f"✅ Technical indicators calculated successfully!")
    print(f"📊 DataFrame shape: {df_processed.shape}")
    print(f"🔢 Total indicators: {len(feature_cols)}")
    print(f"⏰ Time column: {time_col}")
    
    return df_processed[final_columns]


# Module info
__version__ = "1.0.0"
__author__ = "Technical Analysis Team"

if __name__ == "__main__":
    print(f"Technical Indicators Module v{__version__}")
    print("Usage: import technical_indicators as indicator")
    print("       df_ready = indicator.prepare_lstm_data(your_dataframe)")

def get_indicator_legend():
    """
    Returns a comprehensive legend/dictionary of all technical indicators
    
    Returns:
        pd.DataFrame: Legend table with columns ['Column_Name', 'Full_Name', 'Description', 'Category']
    """
    
    legend_data = [
        # Basic OHLCV
        ('open', 'Open Price', 'Opening price of the period', 'Basic OHLCV'),
        ('high', 'High Price', 'Highest price of the period', 'Basic OHLCV'),
        ('low', 'Low Price', 'Lowest price of the period', 'Basic OHLCV'),
        ('close', 'Close Price', 'Closing price of the period', 'Basic OHLCV'),
        ('volume', 'Volume', 'Trading volume for the period', 'Basic OHLCV'),
        
        # I. Price Action & Returns
        ('price_returns_pct', 'Price Returns %', 'Percentage change in closing price', 'Price Action & Returns'),
        ('log_returns', 'Log Returns', 'Logarithmic returns of closing price', 'Price Action & Returns'),
        ('price_roc_3', 'Price ROC 3', 'Rate of change over 3 periods', 'Price Action & Returns'),
        ('price_roc_6', 'Price ROC 6', 'Rate of change over 6 periods', 'Price Action & Returns'),
        ('price_roc_12', 'Price ROC 12', 'Rate of change over 12 periods', 'Price Action & Returns'),
        ('roc_12', 'ROC 12', 'Rate of change over 12 periods (duplicate)', 'Price Action & Returns'),
        ('roc_24', 'ROC 24', 'Rate of change over 24 periods', 'Price Action & Returns'),
        ('high_low_spread_ratio', 'High-Low Spread Ratio', 'Range relative to closing price', 'Price Action & Returns'),
        ('close_vs_open_ratio', 'Close vs Open Ratio', 'Ratio of close to open price', 'Price Action & Returns'),
        ('price_position_in_range', 'Price Position in Range', 'Position within high-low range (0-1)', 'Price Action & Returns'),
        ('range_expansion', 'Range Expansion', 'Current range vs 14-period average range', 'Price Action & Returns'),
        
        # II. Trend Indicators
        ('ema_9', 'EMA 9', 'Exponential Moving Average (9 periods)', 'Trend Indicators'),
        ('ema_12', 'EMA 12', 'Exponential Moving Average (12 periods)', 'Trend Indicators'),
        ('ema_21', 'EMA 21', 'Exponential Moving Average (21 periods)', 'Trend Indicators'),
        ('ema_26', 'EMA 26', 'Exponential Moving Average (26 periods)', 'Trend Indicators'),
        ('ema_50', 'EMA 50', 'Exponential Moving Average (50 periods)', 'Trend Indicators'),
        ('ema_100', 'EMA 100', 'Exponential Moving Average (100 periods)', 'Trend Indicators'),
        ('ema_200', 'EMA 200', 'Exponential Moving Average (200 periods)', 'Trend Indicators'),
        ('ema_distance_9', 'EMA Distance 9', 'Distance from price to EMA 9 (%)', 'Trend Indicators'),
        ('ema_distance_21', 'EMA Distance 21', 'Distance from price to EMA 21 (%)', 'Trend Indicators'),
        ('ema_distance_50', 'EMA Distance 50', 'Distance from price to EMA 50 (%)', 'Trend Indicators'),
        ('ema_cross_12_26', 'EMA Cross 12/26', 'EMA 12 vs EMA 26 signal (1/-1)', 'Trend Indicators'),
        ('ema_cross_9_21', 'EMA Cross 9/21', 'EMA 9 vs EMA 21 signal (1/-1)', 'Trend Indicators'),
        ('trend_alignment', 'Trend Alignment', 'Multi-timeframe trend alignment (-1/0/1)', 'Trend Indicators'),
        ('macd_line', 'MACD Line', 'MACD main line (12-26 EMA)', 'Trend Indicators'),
        ('macd_signal', 'MACD Signal', 'MACD signal line (9 EMA of MACD)', 'Trend Indicators'),
        ('macd_histogram', 'MACD Histogram', 'MACD line minus signal line', 'Trend Indicators'),
        ('macd_fast', 'MACD Fast', 'Fast MACD (8-17 EMA)', 'Trend Indicators'),
        ('macd_fast_signal', 'MACD Fast Signal', 'Fast MACD signal line', 'Trend Indicators'),
        ('adx_14', 'ADX 14', 'Average Directional Index (14 periods)', 'Trend Indicators'),
        ('parabolic_sar', 'Parabolic SAR', 'Parabolic Stop and Reverse', 'Trend Indicators'),
        ('aroon_up', 'Aroon Up', 'Aroon Up indicator', 'Trend Indicators'),
        ('aroon_down', 'Aroon Down', 'Aroon Down indicator', 'Trend Indicators'),
        ('aroon_oscillator', 'Aroon Oscillator', 'Aroon Up minus Aroon Down', 'Trend Indicators'),
        ('trix', 'TRIX', 'Triple Exponential Average momentum oscillator', 'Trend Indicators'),
        
        # III. Oscillators
        ('rsi_9', 'RSI 9', 'Relative Strength Index (9 periods)', 'Oscillators'),
        ('rsi_14', 'RSI 14', 'Relative Strength Index (14 periods)', 'Oscillators'),
        ('rsi_21', 'RSI 21', 'Relative Strength Index (21 periods)', 'Oscillators'),
        ('stoch_rsi', 'Stochastic RSI', 'Stochastic of RSI', 'Oscillators'),
        ('stoch_k', 'Stochastic %K', 'Stochastic %K indicator', 'Oscillators'),
        ('stoch_d', 'Stochastic %D', 'Stochastic %D indicator', 'Oscillators'),
        ('stoch_k_fast', 'Stochastic %K Fast', 'Fast Stochastic %K (5 periods)', 'Oscillators'),
        ('stoch_d_fast', 'Stochastic %D Fast', 'Fast Stochastic %D (5 periods)', 'Oscillators'),
        ('williams_r', 'Williams %R', 'Williams Percent Range', 'Oscillators'),
        ('cci_14', 'CCI 14', 'Commodity Channel Index (14 periods)', 'Oscillators'),
        ('cci_20', 'CCI 20', 'Commodity Channel Index (20 periods)', 'Oscillators'),
        ('coppock_curve', 'Coppock Curve', 'Coppock Curve momentum indicator', 'Oscillators'),
        ('ultimate_oscillator', 'Ultimate Oscillator', 'Ultimate Oscillator', 'Oscillators'),
        ('cmo', 'CMO', 'Chande Momentum Oscillator', 'Oscillators'),
        ('momentum_10', 'Momentum 10', 'Price momentum over 10 periods', 'Oscillators'),
        ('momentum_14', 'Momentum 14', 'Price momentum over 14 periods', 'Oscillators'),
        ('price_velocity', 'Price Velocity', 'First derivative of price', 'Oscillators'),
        ('price_acceleration', 'Price Acceleration', 'Second derivative of price', 'Oscillators'),
        ('tick_direction', 'Tick Direction', 'Direction of price movement (1/-1)', 'Oscillators'),
        ('tick_momentum_5', 'Tick Momentum 5', '5-period sum of tick directions', 'Oscillators'),
        ('consecutive_up', 'Consecutive Up', 'Consecutive upward movements', 'Oscillators'),
        ('consecutive_down', 'Consecutive Down', 'Consecutive downward movements', 'Oscillators'),
        
        # IV. Volume Indicators
        ('volume_sma_14', 'Volume SMA 14', 'Simple moving average of volume (14)', 'Volume Indicators'),
        ('volume_sma_20', 'Volume SMA 20', 'Simple moving average of volume (20)', 'Volume Indicators'),
        ('volume_delta_14', 'Volume Delta 14', 'Volume deviation from 14-period average', 'Volume Indicators'),
        ('volume_delta_20', 'Volume Delta 20', 'Volume deviation from 20-period average', 'Volume Indicators'),
        ('obv', 'OBV', 'On Balance Volume', 'Volume Indicators'),
        ('obv_roc', 'OBV ROC', 'Rate of change of OBV', 'Volume Indicators'),
        ('vwap', 'VWAP', 'Volume Weighted Average Price', 'Volume Indicators'),
        ('vwap_deviation', 'VWAP Deviation', 'Price deviation from VWAP (%)', 'Volume Indicators'),
        ('volume_spike_14', 'Volume Spike 14', 'Volume relative to 14-period average', 'Volume Indicators'),
        ('volume_spike_28', 'Volume Spike 28', 'Volume relative to 28-period average', 'Volume Indicators'),
        ('volume_price_corr', 'Volume-Price Correlation', '20-period volume-price correlation', 'Volume Indicators'),
        ('cmf', 'CMF', 'Chaikin Money Flow', 'Volume Indicators'),
        ('pvt', 'PVT', 'Price Volume Trend', 'Volume Indicators'),
        
        # V. Volatility Indicators
        ('bb_upper', 'Bollinger Upper', 'Bollinger Bands upper band', 'Volatility Indicators'),
        ('bb_middle', 'Bollinger Middle', 'Bollinger Bands middle line (SMA)', 'Volatility Indicators'),
        ('bb_lower', 'Bollinger Lower', 'Bollinger Bands lower band', 'Volatility Indicators'),
        ('bb_width', 'Bollinger Width', 'Bollinger Bands width ratio', 'Volatility Indicators'),
        ('bb_position', 'Bollinger Position', 'Position within Bollinger Bands (0-1)', 'Volatility Indicators'),
        ('bb_squeeze', 'Bollinger Squeeze', 'Bollinger Bands squeeze signal (True/False)', 'Volatility Indicators'),
        ('atr_14', 'ATR 14', 'Average True Range (14 periods)', 'Volatility Indicators'),
        ('atr_normalized', 'ATR Normalized', 'ATR normalized by closing price', 'Volatility Indicators'),
        ('true_range', 'True Range', 'True Range for current period', 'Volatility Indicators'),
        ('true_range_normalized', 'True Range Normalized', 'True Range normalized by closing price', 'Volatility Indicators'),
        ('kc_upper', 'Keltner Upper', 'Keltner Channels upper band', 'Volatility Indicators'),
        ('kc_middle', 'Keltner Middle', 'Keltner Channels middle line (EMA)', 'Volatility Indicators'),
        ('kc_lower', 'Keltner Lower', 'Keltner Channels lower band', 'Volatility Indicators'),
        ('volatility_percentile', 'Volatility Percentile', 'ATR percentile rank over 252 periods', 'Volatility Indicators'),
        
        # VI. Market Structure & Pattern Indicators
        ('fib_retracement', 'Fibonacci Retracement', 'Fibonacci retracement level (0-1)', 'Market Structure & Patterns'),
        ('engulfing_bullish', 'Bullish Engulfing', 'Bullish engulfing pattern (1/0)', 'Market Structure & Patterns'),
        ('engulfing_bearish', 'Bearish Engulfing', 'Bearish engulfing pattern (1/0)', 'Market Structure & Patterns'),
        ('hammer', 'Hammer', 'Hammer candlestick pattern (1/0)', 'Market Structure & Patterns'),
        ('shooting_star', 'Shooting Star', 'Shooting star candlestick pattern (1/0)', 'Market Structure & Patterns'),
        ('doji', 'Doji', 'Doji candlestick pattern (1/0)', 'Market Structure & Patterns'),
        ('distance_to_high_20', 'Distance to High 20', 'Distance to 20-period high (%)', 'Market Structure & Patterns'),
        ('distance_to_low_20', 'Distance to Low 20', 'Distance to 20-period low (%)', 'Market Structure & Patterns'),
        ('breakout_up', 'Breakout Up', 'Upward breakout signal (True/False)', 'Market Structure & Patterns'),
        ('breakout_down', 'Breakout Down', 'Downward breakout signal (True/False)', 'Market Structure & Patterns'),
        
        # VII. Statistical & Time Series Indicators
        ('rolling_mean_14', 'Rolling Mean 14', 'Rolling mean over 14 periods', 'Statistical & Time Series'),
        ('rolling_std_14', 'Rolling Std 14', 'Rolling standard deviation over 14 periods', 'Statistical & Time Series'),
        ('rolling_skew_14', 'Rolling Skew 14', 'Rolling skewness over 14 periods', 'Statistical & Time Series'),
        ('rolling_kurtosis_14', 'Rolling Kurtosis 14', 'Rolling kurtosis over 14 periods', 'Statistical & Time Series'),
        ('rolling_mean_28', 'Rolling Mean 28', 'Rolling mean over 28 periods', 'Statistical & Time Series'),
        ('rolling_std_28', 'Rolling Std 28', 'Rolling standard deviation over 28 periods', 'Statistical & Time Series'),
        ('rolling_skew_28', 'Rolling Skew 28', 'Rolling skewness over 28 periods', 'Statistical & Time Series'),
        ('rolling_kurtosis_28', 'Rolling Kurtosis 28', 'Rolling kurtosis over 28 periods', 'Statistical & Time Series'),
        ('autocorr_1', 'Autocorrelation 1', 'Autocorrelation with lag 1', 'Statistical & Time Series'),
        ('autocorr_5', 'Autocorrelation 5', 'Autocorrelation with lag 5', 'Statistical & Time Series'),
        ('mass_index', 'Mass Index', 'Mass Index volatility indicator', 'Statistical & Time Series'),
        
        # VIII. Time/Session-based Indicators
        ('hour_of_day', 'Hour of Day', 'Hour component of timestamp (0-23)', 'Time/Session-based'),
        ('day_of_week', 'Day of Week', 'Day of week component (0-6)', 'Time/Session-based'),
        ('hour_sin', 'Hour Sin', 'Sine transformation of hour', 'Time/Session-based'),
        ('hour_cos', 'Hour Cos', 'Cosine transformation of hour', 'Time/Session-based'),
        ('dow_sin', 'Day of Week Sin', 'Sine transformation of day of week', 'Time/Session-based'),
        ('dow_cos', 'Day of Week Cos', 'Cosine transformation of day of week', 'Time/Session-based'),
        
        # IX. Liquidity Indicators
        ('bid_ask_spread_proxy', 'Bid-Ask Spread Proxy', 'High-low range as spread proxy', 'Liquidity Indicators'),
        ('amihud_illiquidity', 'Amihud Illiquidity', 'Amihud illiquidity ratio', 'Liquidity Indicators'),
    ]
    
    # Create DataFrame
    legend_df = pd.DataFrame(legend_data, columns=['Column_Name', 'Full_Name', 'Description', 'Category'])
    legend_df.index = legend_df.index + 1  # Start index from 1
    
    return legend_df

def export_legend_to_csv(filename='indicator_legend.csv'):
    """
    Export indicator legend to CSV file
    
    Args:
        filename (str): Output filename
    """
    legend_df = get_indicator_legend()
    legend_df.to_csv(filename, index=True)
    print(f"✅ Legend exported to {filename}")
    print(f"📊 Total indicators: {len(legend_df)}")
    return legend_df

def print_legend_summary():
    """
    Print a summary of indicators by category
    """
    legend_df = get_indicator_legend()
    
    print("📈 TECHNICAL INDICATORS LEGEND")
    print("=" * 50)
    
    category_counts = legend_df['Category'].value_counts()
    for category, count in category_counts.items():
        print(f"{category}: {count} indicators")
    
    print(f"\nTotal: {len(legend_df)} indicators")
    print("=" * 50)
    
    return legend_df