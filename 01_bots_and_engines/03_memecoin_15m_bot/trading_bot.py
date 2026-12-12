import logging
import schedule
import time
from datetime import datetime, timedelta
from typing import Dict, List
import pandas as pd

from config import Config
from database import Database
from exchange_interface import ExchangeInterface
from technical_analysis import TechnicalAnalysis
from trading_strategy import MemecoinTradingStrategy

logger = logging.getLogger(__name__)

class MemecoinTradingBot:
    def __init__(self):
        self.config = Config()
        self.setup_logging()
        
        # Initialize components
        self.db = Database(self.config.DB_PATH)
        self.exchange = ExchangeInterface(self.config)
        self.ta = TechnicalAnalysis(self.config)
        self.strategy = MemecoinTradingStrategy(self.config, self.ta)
        
        # Bot state
        self.is_running = False
        self.last_analysis_time = {}
        
        logger.info("Memecoin Trading Bot initialized successfully")
    
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=getattr(logging, self.config.LOG_LEVEL),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.LOG_FILE),
                logging.StreamHandler()
            ]
        )
    
    def start(self):
        """Start the trading bot"""
        try:
            logger.info("Starting Memecoin Trading Bot...")
            self.is_running = True
            
            # Schedule main trading loop every 15 minutes
            schedule.every(15).minutes.do(self.trading_cycle)
            
            # Schedule daily reset at midnight
            schedule.every().day.at("00:00").do(self.reset_daily_stats)
            
            # Run initial analysis
            self.trading_cycle()
            
            # Main loop
            while self.is_running:
                schedule.run_pending()
                time.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("Bot stopped by user")
            self.stop()
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
            self.stop()
    
    def stop(self):
        """Stop the trading bot"""
        logger.info("Stopping Memecoin Trading Bot...")
        self.is_running = False
        
        # Close all open positions (optional)
        # self.close_all_positions()
        
        logger.info("Bot stopped successfully")
    
    def trading_cycle(self):
        """Main trading cycle - runs every 15 minutes"""
        try:
            logger.info("Starting trading cycle...")
            current_time = datetime.now()
            
            # Check if we should trade (avoid trading during low liquidity hours)
            if not self._should_trade_now():
                logger.info("Skipping trading cycle - outside trading hours")
                return
            
            # Get account balance
            balance = self.exchange.get_balance(self.config.BASE_CURRENCY)
            available_balance = balance.get('free', 0)
            
            if available_balance < self.config.MAX_POSITION_SIZE:
                logger.warning(f"Insufficient balance: {available_balance} {self.config.BASE_CURRENCY}")
                return
            
            # Analyze each memecoin
            for symbol in self.config.MEMECOINS:
                try:
                    self._analyze_and_trade_symbol(symbol, available_balance)
                    time.sleep(1)  # Rate limiting
                except Exception as e:
                    logger.error(f"Error analyzing {symbol}: {e}")
                    continue
            
            # Check existing positions
            self._check_existing_positions()
            
            # Update performance metrics
            self._update_performance_metrics()
            
            logger.info("Trading cycle completed")
            
        except Exception as e:
            logger.error(f"Error in trading cycle: {e}")
    
    def _should_trade_now(self) -> bool:
        """Check if we should trade at the current time"""
        current_hour = datetime.now().hour
        
        # Avoid trading during low liquidity hours (2 AM - 6 AM UTC)
        if 2 <= current_hour < 6:
            return False
        
        return True
    
    def _analyze_and_trade_symbol(self, symbol: str, available_balance: float):
        """Analyze a single symbol and execute trades if needed"""
        try:
            # Check if market is active
            if not self.exchange.is_market_active(symbol):
                logger.info(f"Market {symbol} is not active - skipping")
                return
            
            # Get OHLCV data
            ohlcv_data = self.exchange.get_ohlcv(symbol, self.config.TIMEFRAME, limit=100)
            
            if ohlcv_data.empty:
                logger.warning(f"No OHLCV data for {symbol}")
                return
            
            # Analyze using strategy
            analysis = self.strategy.analyze_memecoin(symbol, ohlcv_data)
            
            # Log analysis results
            logger.info(f"{symbol} Analysis: {analysis['action']} (Confidence: {analysis['confidence']:.2f})")
            for reason in analysis['reasons']:
                logger.info(f"  - {reason}")
            
            # Execute trades based on analysis
            if analysis['action'] == 'BUY' and analysis['confidence'] >= 0.6:
                self._execute_buy_order(symbol, analysis, available_balance)
            elif analysis['action'] == 'SELL' and analysis['confidence'] >= 0.6:
                self._execute_sell_order(symbol, analysis, available_balance)
            
            # Store signal in database
            self.db.add_signal({
                'symbol': symbol,
                'signal_type': analysis['action'],
                'strength': analysis['confidence'],
                'timestamp': datetime.now(),
                'indicators': analysis.get('technical_indicators', {})
            })
            
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
    
    def _execute_buy_order(self, symbol: str, analysis: Dict, available_balance: float):
        """Execute a buy order"""
        try:
            # Check if we already have a position
            if symbol in self.strategy.get_active_trades():
                logger.info(f"Already have position in {symbol} - skipping buy")
                return
            
            # Calculate position size
            position_size = self.strategy.calculate_position_size(
                symbol, analysis['confidence'], available_balance
            )
            
            if position_size <= 0:
                logger.info(f"Position size too small for {symbol}")
                return
            
            # Get current price
            ticker = self.exchange.get_ticker(symbol)
            if not ticker or 'last' not in ticker:
                logger.error(f"Could not get price for {symbol}")
                return
            
            current_price = ticker['last']
            
            # Calculate stop loss and take profit
            volatility = analysis.get('memecoin_patterns', {}).get('volatility', 0.05)
            stop_loss, take_profit = self.strategy.calculate_stop_loss_take_profit(
                current_price, 'BUY', volatility
            )
            
            # Calculate amount in base currency
            amount = self.exchange.calculate_order_size(symbol, position_size)
            
            if amount <= 0:
                logger.error(f"Invalid amount calculated for {symbol}")
                return
            
            # Place order
            order = self.exchange.place_order(
                symbol=symbol,
                side='buy',
                amount=amount,
                order_type='market'
            )
            
            if order and 'id' in order:
                # Record trade in database
                trade_id = self.db.add_trade({
                    'symbol': symbol,
                    'side': 'BUY',
                    'amount': amount,
                    'price': current_price,
                    'timestamp': datetime.now(),
                    'status': 'open',
                    'order_id': order['id'],
                    'stop_loss': stop_loss,
                    'take_profit': take_profit,
                    'strategy': 'memecoin_strategy',
                    'notes': f"Confidence: {analysis['confidence']:.2f}, Reasons: {', '.join(analysis['reasons'])}"
                })
                
                # Add to active trades
                self.strategy.add_active_trade(symbol, {
                    'trade_id': trade_id,
                    'order_id': order['id'],
                    'entry_price': current_price,
                    'position_size': position_size,
                    'stop_loss': stop_loss,
                    'take_profit': take_profit,
                    'entry_time': datetime.now(),
                    'side': 'BUY'
                })
                
                logger.info(f"Buy order executed for {symbol}: {amount} @ {current_price}")
                logger.info(f"Stop Loss: {stop_loss}, Take Profit: {take_profit}")
            else:
                logger.error(f"Failed to place buy order for {symbol}")
                
        except Exception as e:
            logger.error(f"Error executing buy order for {symbol}: {e}")
    
    def _execute_sell_order(self, symbol: str, analysis: Dict, available_balance: float):
        """Execute a sell order"""
        try:
            # Check if we have a position to sell
            if symbol not in self.strategy.get_active_trades():
                logger.info(f"No position in {symbol} to sell")
                return
            
            trade = self.strategy.get_active_trades()[symbol]
            
            # Get current price
            ticker = self.exchange.get_ticker(symbol)
            if not ticker or 'last' not in ticker:
                logger.error(f"Could not get price for {symbol}")
                return
            
            current_price = ticker['last']
            entry_price = trade['entry_price']
            
            # Calculate PnL
            if trade['side'] == 'BUY':
                pnl = (current_price - entry_price) * trade['position_size']
            else:
                pnl = (entry_price - current_price) * trade['position_size']
            
            # Place sell order
            order = self.exchange.place_order(
                symbol=symbol,
                side='sell',
                amount=trade['position_size'],
                order_type='market'
            )
            
            if order and 'id' in order:
                # Update trade in database
                self.db.update_trade(trade['trade_id'], {
                    'status': 'closed',
                    'pnl': pnl
                })
                
                # Remove from active trades
                self.strategy.remove_active_trade(symbol)
                
                # Update statistics
                self.strategy.update_trade_stats({'pnl': pnl})
                
                logger.info(f"Sell order executed for {symbol}: PnL = {pnl:.2f} USDT")
            else:
                logger.error(f"Failed to place sell order for {symbol}")
                
        except Exception as e:
            logger.error(f"Error executing sell order for {symbol}: {e}")
    
    def _check_existing_positions(self):
        """Check existing positions for stop loss/take profit"""
        try:
            active_trades = self.strategy.get_active_trades()
            
            for symbol, trade in active_trades.items():
                try:
                    # Get current price
                    ticker = self.exchange.get_ticker(symbol)
                    if not ticker or 'last' not in ticker:
                        continue
                    
                    current_price = ticker['last']
                    entry_price = trade['entry_price']
                    position_side = trade['side']
                    
                    # Check if position should be closed
                    close_check = self.strategy.should_close_position(
                        symbol, current_price, entry_price, position_side
                    )
                    
                    if close_check['should_close']:
                        logger.info(f"Closing position in {symbol}: {close_check['reason']}")
                        
                        # Execute sell order
                        if position_side == 'BUY':
                            self._execute_sell_order(symbol, {
                                'action': 'SELL',
                                'confidence': 1.0,
                                'reasons': [close_check['reason']]
                            }, 0)
                        else:
                            # For short positions, we need to buy back
                            self._execute_buy_order(symbol, {
                                'action': 'BUY',
                                'confidence': 1.0,
                                'reasons': [close_check['reason']]
                            }, 0)
                
                except Exception as e:
                    logger.error(f"Error checking position for {symbol}: {e}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error checking existing positions: {e}")
    
    def _update_performance_metrics(self):
        """Update performance metrics in database"""
        try:
            current_date = datetime.now().strftime('%Y-%m-%d')
            risk_metrics = self.strategy.get_risk_metrics()
            
            self.db.update_daily_performance(current_date, {
                'total_trades': risk_metrics.get('open_positions', 0),
                'winning_trades': int(risk_metrics.get('win_rate', 0) * risk_metrics.get('open_positions', 0)),
                'losing_trades': int((1 - risk_metrics.get('win_rate', 0)) * risk_metrics.get('open_positions', 0)),
                'total_pnl': risk_metrics.get('daily_pnl', 0),
                'max_drawdown': risk_metrics.get('daily_drawdown', 0),
                'win_rate': risk_metrics.get('win_rate', 0)
            })
            
        except Exception as e:
            logger.error(f"Error updating performance metrics: {e}")
    
    def reset_daily_stats(self):
        """Reset daily statistics"""
        try:
            self.strategy.reset_daily_stats()
            logger.info("Daily statistics reset")
        except Exception as e:
            logger.error(f"Error resetting daily stats: {e}")
    
    def get_status(self) -> Dict:
        """Get current bot status"""
        try:
            risk_metrics = self.strategy.get_risk_metrics()
            active_trades = self.strategy.get_active_trades()
            
            return {
                'is_running': self.is_running,
                'last_cycle': getattr(self, 'last_analysis_time', {}),
                'risk_metrics': risk_metrics,
                'active_trades': len(active_trades),
                'available_balance': self.exchange.get_balance(self.config.BASE_CURRENCY).get('free', 0),
                'total_balance': self.exchange.get_balance(self.config.BASE_CURRENCY).get('total', 0)
            }
        except Exception as e:
            logger.error(f"Error getting bot status: {e}")
            return {}
    
    def close_all_positions(self):
        """Close all open positions (emergency function)"""
        try:
            logger.warning("Closing all positions...")
            active_trades = self.strategy.get_active_trades()
            
            for symbol, trade in active_trades.items():
                try:
                    if trade['side'] == 'BUY':
                        self._execute_sell_order(symbol, {
                            'action': 'SELL',
                            'confidence': 1.0,
                            'reasons': ['Emergency close']
                        }, 0)
                    else:
                        self._execute_buy_order(symbol, {
                            'action': 'BUY',
                            'confidence': 1.0,
                            'reasons': ['Emergency close']
                        }, 0)
                    
                    time.sleep(1)  # Rate limiting
                    
                except Exception as e:
                    logger.error(f"Error closing position in {symbol}: {e}")
                    continue
            
            logger.info("All positions closed")
            
        except Exception as e:
            logger.error(f"Error closing all positions: {e}")


if __name__ == "__main__":
    bot = MemecoinTradingBot()
    bot.start()
