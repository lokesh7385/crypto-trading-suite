import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from technical_analysis import TechnicalAnalysis

logger = logging.getLogger(__name__)

class MemecoinTradingStrategy:
    def __init__(self, config, technical_analysis: TechnicalAnalysis):
        self.config = config
        self.ta = technical_analysis
        self.active_trades = {}
        self.daily_stats = {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_pnl': 0.0,
            'max_drawdown': 0.0
        }
    
    def analyze_memecoin(self, symbol: str, ohlcv_data: pd.DataFrame) -> Dict:
        """Analyze a memecoin and generate trading decision"""
        try:
            if ohlcv_data.empty or len(ohlcv_data) < 50:
                return {'action': 'HOLD', 'reason': 'Insufficient data', 'confidence': 0.0}
            
            # Generate technical signals
            signals = self.ta.generate_signals(ohlcv_data)
            
            # Additional memecoin-specific analysis
            memecoin_analysis = self._analyze_memecoin_patterns(ohlcv_data)
            
            # Combine technical and memecoin analysis
            final_decision = self._combine_analysis(signals, memecoin_analysis)
            
            return final_decision
            
        except Exception as e:
            logger.error(f"Error analyzing memecoin {symbol}: {e}")
            return {'action': 'HOLD', 'reason': 'Analysis error', 'confidence': 0.0}
    
    def _analyze_memecoin_patterns(self, ohlcv_data: pd.DataFrame) -> Dict:
        """Analyze memecoin-specific patterns"""
        try:
            analysis = {
                'volume_spike': False,
                'price_momentum': 0.0,
                'volatility': 0.0,
                'trend_strength': 0.0,
                'support_resistance': (0.0, 0.0)
            }
            
            # Volume analysis
            volume = ohlcv_data['volume']
            avg_volume = volume.rolling(20).mean()
            current_volume = volume.iloc[-1]
            
            if current_volume > avg_volume.iloc[-1] * 2:
                analysis['volume_spike'] = True
            
            # Price momentum
            close_prices = ohlcv_data['close']
            returns = close_prices.pct_change()
            analysis['price_momentum'] = returns.tail(5).sum()
            
            # Volatility
            analysis['volatility'] = self.ta.calculate_volatility(close_prices)
            
            # Trend strength
            analysis['trend_strength'] = 1.0 if self.ta.is_trend_strong(close_prices) else 0.0
            
            # Support and resistance
            support, resistance = self.ta.calculate_support_resistance(close_prices)
            analysis['support_resistance'] = (support, resistance)
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error in memecoin pattern analysis: {e}")
            return {}
    
    def _combine_analysis(self, technical_signals: Dict, memecoin_analysis: Dict) -> Dict:
        """Combine technical and memecoin analysis for final decision"""
        try:
            # Base decision on technical signals
            action = technical_signals['signal_type']
            confidence = technical_signals['signal_strength']
            reasons = technical_signals['reasons']
            
            # Adjust based on memecoin patterns
            if memecoin_analysis.get('volume_spike', False):
                confidence += 0.1
                reasons.append("High volume spike detected")
            
            if memecoin_analysis.get('price_momentum', 0) > 0.05:
                confidence += 0.1
                reasons.append("Strong positive momentum")
            elif memecoin_analysis.get('price_momentum', 0) < -0.05:
                confidence -= 0.1
                reasons.append("Strong negative momentum")
            
            # Volatility adjustment
            volatility = memecoin_analysis.get('volatility', 0)
            if volatility > 0.1:  # High volatility
                if action == 'BUY':
                    confidence -= 0.1
                    reasons.append("High volatility - reducing confidence")
                elif action == 'SELL':
                    confidence += 0.1
                    reasons.append("High volatility - increasing sell confidence")
            
            # Trend strength adjustment
            if memecoin_analysis.get('trend_strength', 0) > 0.8:
                confidence += 0.1
                reasons.append("Strong trend confirmation")
            
            # Cap confidence at 1.0
            confidence = min(confidence, 1.0)
            
            # Final decision logic
            if confidence < 0.4:
                action = 'HOLD'
                reasons.append("Low confidence - holding position")
            
            return {
                'action': action,
                'confidence': confidence,
                'reasons': reasons,
                'technical_indicators': technical_signals['indicators'],
                'memecoin_patterns': memecoin_analysis
            }
            
        except Exception as e:
            logger.error(f"Error combining analysis: {e}")
            return {'action': 'HOLD', 'reason': 'Analysis combination error', 'confidence': 0.0}
    
    def calculate_position_size(self, symbol: str, confidence: float, available_balance: float) -> float:
        """Calculate position size based on confidence and risk management"""
        try:
            # Base position size
            base_size = self.config.MAX_POSITION_SIZE
            
            # Adjust based on confidence
            if confidence >= 0.8:
                size_multiplier = 1.0
            elif confidence >= 0.6:
                size_multiplier = 0.8
            elif confidence >= 0.4:
                size_multiplier = 0.5
            else:
                size_multiplier = 0.0
            
            # Adjust based on current open trades
            open_trades_count = len(self.active_trades)
            if open_trades_count >= self.config.MAX_OPEN_TRADES:
                size_multiplier = 0.0
            
            # Adjust based on daily performance
            if self.daily_stats['total_pnl'] < -self.config.MAX_DAILY_LOSS:
                size_multiplier *= 0.5
            
            # Calculate final position size
            position_size = base_size * size_multiplier
            
            # Ensure we don't exceed available balance
            position_size = min(position_size, available_balance * 0.95)  # Keep 5% buffer
            
            return max(0, position_size)
            
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return 0.0
    
    def calculate_stop_loss_take_profit(self, entry_price: float, action: str, 
                                      volatility: float) -> Tuple[float, float]:
        """Calculate stop loss and take profit levels"""
        try:
            # Base percentages from config
            base_stop_loss = self.config.STOP_LOSS_PERCENT
            base_take_profit = self.config.TAKE_PROFIT_PERCENT
            
            # Adjust based on volatility
            volatility_multiplier = 1.0 + (volatility * 2)  # Higher volatility = wider stops
            
            if action == 'BUY':
                stop_loss = entry_price * (1 - base_stop_loss * volatility_multiplier)
                take_profit = entry_price * (1 + base_take_profit * volatility_multiplier)
            else:  # SELL
                stop_loss = entry_price * (1 + base_stop_loss * volatility_multiplier)
                take_profit = entry_price * (1 - base_take_profit * volatility_multiplier)
            
            return stop_loss, take_profit
            
        except Exception as e:
            logger.error(f"Error calculating stop loss/take profit: {e}")
            return 0.0, 0.0
    
    def should_close_position(self, symbol: str, current_price: float, 
                            entry_price: float, position_side: str) -> Dict:
        """Determine if a position should be closed"""
        try:
            if symbol not in self.active_trades:
                return {'should_close': False, 'reason': 'Position not found'}
            
            trade = self.active_trades[symbol]
            stop_loss = trade.get('stop_loss', 0)
            take_profit = trade.get('take_profit', 0)
            
            # Check stop loss
            if position_side == 'BUY':
                if current_price <= stop_loss:
                    return {'should_close': True, 'reason': 'Stop loss hit', 'type': 'stop_loss'}
                if current_price >= take_profit:
                    return {'should_close': True, 'reason': 'Take profit hit', 'type': 'take_profit'}
            else:  # SELL
                if current_price >= stop_loss:
                    return {'should_close': True, 'reason': 'Stop loss hit', 'type': 'stop_loss'}
                if current_price <= take_profit:
                    return {'should_close': True, 'reason': 'Take profit hit', 'type': 'take_profit'}
            
            # Check time-based exit (optional)
            entry_time = trade.get('entry_time')
            if entry_time:
                time_in_trade = datetime.now() - entry_time
                if time_in_trade > timedelta(hours=4):  # Exit after 4 hours if no clear direction
                    return {'should_close': True, 'reason': 'Time-based exit', 'type': 'time'}
            
            return {'should_close': False, 'reason': 'Position active'}
            
        except Exception as e:
            logger.error(f"Error checking position close: {e}")
            return {'should_close': False, 'reason': 'Error in analysis'}
    
    def update_trade_stats(self, trade_result: Dict):
        """Update trading statistics"""
        try:
            self.daily_stats['total_trades'] += 1
            
            if trade_result.get('pnl', 0) > 0:
                self.daily_stats['winning_trades'] += 1
            else:
                self.daily_stats['losing_trades'] += 1
            
            self.daily_stats['total_pnl'] += trade_result.get('pnl', 0)
            
            # Update max drawdown
            if self.daily_stats['total_pnl'] < self.daily_stats['max_drawdown']:
                self.daily_stats['max_drawdown'] = self.daily_stats['total_pnl']
            
            # Calculate win rate
            if self.daily_stats['total_trades'] > 0:
                self.daily_stats['win_rate'] = (
                    self.daily_stats['winning_trades'] / self.daily_stats['total_trades']
                )
            
        except Exception as e:
            logger.error(f"Error updating trade stats: {e}")
    
    def reset_daily_stats(self):
        """Reset daily statistics"""
        self.daily_stats = {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_pnl': 0.0,
            'max_drawdown': 0.0,
            'win_rate': 0.0
        }
    
    def get_risk_metrics(self) -> Dict:
        """Get current risk metrics"""
        try:
            total_exposure = sum(trade.get('position_size', 0) for trade in self.active_trades.values())
            
            return {
                'open_positions': len(self.active_trades),
                'total_exposure': total_exposure,
                'daily_pnl': self.daily_stats['total_pnl'],
                'daily_drawdown': self.daily_stats['max_drawdown'],
                'win_rate': self.daily_stats['win_rate'],
                'max_daily_loss': self.config.MAX_DAILY_LOSS,
                'remaining_daily_loss': self.config.MAX_DAILY_LOSS + self.daily_stats['total_pnl']
            }
            
        except Exception as e:
            logger.error(f"Error getting risk metrics: {e}")
            return {}
    
    def add_active_trade(self, symbol: str, trade_data: Dict):
        """Add a new active trade"""
        self.active_trades[symbol] = trade_data
    
    def remove_active_trade(self, symbol: str):
        """Remove a completed trade"""
        if symbol in self.active_trades:
            del self.active_trades[symbol]
    
    def get_active_trades(self) -> Dict:
        """Get all active trades"""
        return self.active_trades.copy()
