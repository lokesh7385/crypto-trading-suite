import pandas as pd
import numpy as np
import ta
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class TechnicalAnalysis:
    def __init__(self, config):
        self.config = config
    
    def calculate_rsi(self, prices: pd.Series, period: int = None) -> pd.Series:
        """Calculate RSI indicator"""
        period = period or self.config.RSI_PERIOD
        return ta.momentum.RSIIndicator(prices, window=period).rsi()
    
    def calculate_macd(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD indicator"""
        macd = ta.trend.MACD(
            prices, 
            window_fast=self.config.MACD_FAST,
            window_slow=self.config.MACD_SLOW,
            window_sign=self.config.MACD_SIGNAL
        )
        return macd.macd(), macd.macd_signal(), macd.macd_diff()
    
    def calculate_bollinger_bands(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate Bollinger Bands"""
        bb = ta.volatility.BollingerBands(
            prices, 
            window=self.config.BOLLINGER_PERIOD,
            window_dev=self.config.BOLLINGER_STD
        )
        return bb.bollinger_hband(), bb.bollinger_lband(), bb.bollinger_mavg()
    
    def calculate_stochastic(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Tuple[pd.Series, pd.Series]:
        """Calculate Stochastic Oscillator"""
        stoch = ta.momentum.StochasticOscillator(high, low, close, window=period)
        return stoch.stoch(), stoch.stoch_signal()
    
    def calculate_volume_indicators(self, prices: pd.Series, volumes: pd.Series) -> Dict[str, pd.Series]:
        """Calculate volume-based indicators"""
        indicators = {}
        
        # Volume Weighted Average Price (VWAP)
        indicators['vwap'] = ta.volume.VolumeWeightedAveragePrice(
            high=prices, low=prices, close=prices, volume=volumes
        ).volume_weighted_average_price()
        
        # On Balance Volume (OBV)
        indicators['obv'] = ta.volume.OnBalanceVolumeIndicator(close=prices, volume=volumes).on_balance_volume()
        
        # Volume Rate of Change
        indicators['vroc'] = ta.volume.VolumeRateOfChangeIndicator(close=prices, volume=volumes, window=25).volume_rate_of_change()
        
        return indicators
    
    def calculate_support_resistance(self, prices: pd.Series, window: int = 20) -> Tuple[float, float]:
        """Calculate dynamic support and resistance levels"""
        try:
            recent_prices = prices.tail(window)
            resistance = recent_prices.max()
            support = recent_prices.min()
            return support, resistance
        except Exception as e:
            logger.error(f"Error calculating support/resistance: {e}")
            return None, None
    
    def calculate_volatility(self, prices: pd.Series, window: int = 20) -> float:
        """Calculate price volatility"""
        try:
            returns = prices.pct_change().dropna()
            volatility = returns.rolling(window=window).std().iloc[-1]
            return volatility
        except Exception as e:
            logger.error(f"Error calculating volatility: {e}")
            return 0.0
    
    def generate_signals(self, ohlcv_data: pd.DataFrame) -> Dict[str, any]:
        """Generate trading signals based on technical indicators"""
        try:
            signals = {}
            
            # Extract price data
            close = ohlcv_data['close']
            high = ohlcv_data['high']
            low = ohlcv_data['low']
            volume = ohlcv_data['volume']
            
            # Calculate indicators
            rsi = self.calculate_rsi(close)
            macd, macd_signal, macd_diff = self.calculate_macd(close)
            bb_upper, bb_lower, bb_middle = self.calculate_bollinger_bands(close)
            stoch_k, stoch_d = self.calculate_stochastic(high, low, close)
            volume_indicators = self.calculate_volume_indicators(close, volume)
            
            # Get latest values
            current_rsi = rsi.iloc[-1]
            current_macd = macd.iloc[-1]
            current_macd_signal = macd_signal.iloc[-1]
            current_price = close.iloc[-1]
            current_bb_upper = bb_upper.iloc[-1]
            current_bb_lower = bb_lower.iloc[-1]
            current_stoch_k = stoch_k.iloc[-1]
            current_stoch_d = stoch_d.iloc[-1]
            
            # Generate buy signals
            buy_signals = []
            buy_strength = 0
            
            # RSI oversold
            if current_rsi < self.config.RSI_OVERSOLD:
                buy_signals.append(f"RSI oversold ({current_rsi:.2f})")
                buy_strength += 0.3
            
            # MACD bullish crossover
            if macd_diff.iloc[-1] > 0 and macd_diff.iloc[-2] <= 0:
                buy_signals.append("MACD bullish crossover")
                buy_strength += 0.4
            
            # Price near lower Bollinger Band
            if current_price <= current_bb_lower * 1.02:
                buy_signals.append("Price near lower Bollinger Band")
                buy_strength += 0.2
            
            # Stochastic oversold
            if current_stoch_k < 20 and current_stoch_d < 20:
                buy_signals.append("Stochastic oversold")
                buy_strength += 0.2
            
            # Volume confirmation
            if volume_indicators['vroc'].iloc[-1] > 0:
                buy_signals.append("Positive volume momentum")
                buy_strength += 0.1
            
            # Generate sell signals
            sell_signals = []
            sell_strength = 0
            
            # RSI overbought
            if current_rsi > self.config.RSI_OVERBOUGHT:
                sell_signals.append(f"RSI overbought ({current_rsi:.2f})")
                sell_strength += 0.3
            
            # MACD bearish crossover
            if macd_diff.iloc[-1] < 0 and macd_diff.iloc[-2] >= 0:
                sell_signals.append("MACD bearish crossover")
                sell_strength += 0.4
            
            # Price near upper Bollinger Band
            if current_price >= current_bb_upper * 0.98:
                sell_signals.append("Price near upper Bollinger Band")
                sell_strength += 0.2
            
            # Stochastic overbought
            if current_stoch_k > 80 and current_stoch_d > 80:
                sell_signals.append("Stochastic overbought")
                sell_strength += 0.2
            
            # Volume confirmation
            if volume_indicators['vroc'].iloc[-1] < 0:
                sell_signals.append("Negative volume momentum")
                sell_strength += 0.1
            
            # Determine overall signal
            if buy_strength > sell_strength and buy_strength >= 0.5:
                signal_type = "BUY"
                signal_strength = min(buy_strength, 1.0)
                signal_reasons = buy_signals
            elif sell_strength > buy_strength and sell_strength >= 0.5:
                signal_type = "SELL"
                signal_strength = min(sell_strength, 1.0)
                signal_reasons = sell_signals
            else:
                signal_type = "HOLD"
                signal_strength = 0.0
                signal_reasons = []
            
            signals = {
                'signal_type': signal_type,
                'signal_strength': signal_strength,
                'reasons': signal_reasons,
                'indicators': {
                    'rsi': current_rsi,
                    'macd': current_macd,
                    'macd_signal': current_macd_signal,
                    'bb_upper': current_bb_upper,
                    'bb_lower': current_bb_lower,
                    'stoch_k': current_stoch_k,
                    'stoch_d': current_stoch_d,
                    'price': current_price
                }
            }
            
            return signals
            
        except Exception as e:
            logger.error(f"Error generating signals: {e}")
            return {
                'signal_type': 'HOLD',
                'signal_strength': 0.0,
                'reasons': ['Error in signal generation'],
                'indicators': {}
            }
    
    def calculate_risk_reward_ratio(self, entry_price: float, stop_loss: float, take_profit: float) -> float:
        """Calculate risk-reward ratio"""
        try:
            risk = abs(entry_price - stop_loss)
            reward = abs(take_profit - entry_price)
            return reward / risk if risk > 0 else 0
        except Exception as e:
            logger.error(f"Error calculating risk-reward ratio: {e}")
            return 0.0
    
    def is_trend_strong(self, prices: pd.Series, window: int = 20) -> bool:
        """Determine if the current trend is strong"""
        try:
            # Calculate linear regression slope
            x = np.arange(len(prices.tail(window)))
            y = prices.tail(window).values
            slope = np.polyfit(x, y, 1)[0]
            
            # Calculate R-squared to measure trend strength
            y_pred = np.polyval(np.polyfit(x, y, 1), x)
            r_squared = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
            
            # Trend is strong if slope is significant and R-squared is high
            return abs(slope) > 0.001 and r_squared > 0.7
        except Exception as e:
            logger.error(f"Error calculating trend strength: {e}")
            return False
