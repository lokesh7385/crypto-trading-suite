import ccxt
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
import time

logger = logging.getLogger(__name__)

class ExchangeInterface:
    def __init__(self, config):
        self.config = config
        self.exchange = None
        self.init_exchange()
    
    def init_exchange(self):
        """Initialize exchange connection"""
        try:
            exchange_class = getattr(ccxt, self.config.EXCHANGE)
            
            if self.config.SANDBOX:
                self.exchange = exchange_class({
                    'apiKey': self.config.API_KEY,
                    'secret': self.config.API_SECRET,
                    'sandbox': True,
                    'enableRateLimit': True,
                    'options': {
                        'defaultType': 'spot'
                    }
                })
                logger.info(f"Initialized {self.config.EXCHANGE} in sandbox mode")
            else:
                self.exchange = exchange_class({
                    'apiKey': self.config.API_KEY,
                    'secret': self.config.API_SECRET,
                    'enableRateLimit': True,
                    'options': {
                        'defaultType': 'spot'
                    }
                })
                logger.info(f"Initialized {self.config.EXCHANGE} in live mode")
            
            # Test connection
            self.exchange.load_markets()
            logger.info("Exchange connection successful")
            
        except Exception as e:
            logger.error(f"Error initializing exchange: {e}")
            raise
    
    def get_ohlcv(self, symbol: str, timeframe: str = '15m', limit: int = 100) -> pd.DataFrame:
        """Get OHLCV data for a symbol"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching OHLCV for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_ticker(self, symbol: str) -> Dict:
        """Get current ticker information"""
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            return {
                'symbol': ticker['symbol'],
                'last': ticker['last'],
                'bid': ticker['bid'],
                'ask': ticker['ask'],
                'volume_24h': ticker['baseVolume'],
                'change_24h': ticker['percentage'],
                'high_24h': ticker['high'],
                'low_24h': ticker['low']
            }
        except Exception as e:
            logger.error(f"Error fetching ticker for {symbol}: {e}")
            return {}
    
    def get_balance(self, currency: str = None) -> Dict:
        """Get account balance"""
        try:
            balance = self.exchange.fetch_balance()
            
            if currency:
                return {
                    'free': balance[currency]['free'],
                    'used': balance[currency]['used'],
                    'total': balance[currency]['total']
                }
            else:
                return balance
                
        except Exception as e:
            logger.error(f"Error fetching balance: {e}")
            return {}
    
    def get_open_orders(self, symbol: str = None) -> List[Dict]:
        """Get open orders"""
        try:
            orders = self.exchange.fetch_open_orders(symbol)
            return orders
        except Exception as e:
            logger.error(f"Error fetching open orders: {e}")
            return []
    
    def place_order(self, symbol: str, side: str, amount: float, price: float = None, 
                   order_type: str = 'market') -> Dict:
        """Place a new order"""
        try:
            order_params = {
                'symbol': symbol,
                'type': order_type,
                'side': side,
                'amount': amount
            }
            
            if price and order_type == 'limit':
                order_params['price'] = price
            
            order = self.exchange.create_order(**order_params)
            
            logger.info(f"Order placed: {side} {amount} {symbol} at {price or 'market'}")
            return order
            
        except Exception as e:
            logger.error(f"Error placing order: {e}")
            return {}
    
    def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an existing order"""
        try:
            result = self.exchange.cancel_order(order_id, symbol)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Error cancelling order {order_id}: {e}")
            return False
    
    def get_order_status(self, order_id: str, symbol: str) -> Dict:
        """Get order status"""
        try:
            order = self.exchange.fetch_order(order_id, symbol)
            return {
                'id': order['id'],
                'symbol': order['symbol'],
                'side': order['side'],
                'amount': order['amount'],
                'filled': order['filled'],
                'remaining': order['remaining'],
                'status': order['status'],
                'price': order['price'],
                'cost': order['cost']
            }
        except Exception as e:
            logger.error(f"Error fetching order status: {e}")
            return {}
    
    def get_trade_history(self, symbol: str = None, limit: int = 100) -> List[Dict]:
        """Get trade history"""
        try:
            trades = self.exchange.fetch_my_trades(symbol, limit=limit)
            return trades
        except Exception as e:
            logger.error(f"Error fetching trade history: {e}")
            return []
    
    def get_market_info(self, symbol: str) -> Dict:
        """Get market information including fees and limits"""
        try:
            market = self.exchange.market(symbol)
            return {
                'symbol': market['symbol'],
                'base': market['base'],
                'quote': market['quote'],
                'precision': market['precision'],
                'limits': market['limits'],
                'maker_fee': market.get('maker', 0.001),
                'taker_fee': market.get('taker', 0.001)
            }
        except Exception as e:
            logger.error(f"Error fetching market info for {symbol}: {e}")
            return {}
    
    def calculate_order_size(self, symbol: str, usdt_amount: float) -> float:
        """Calculate the order size in base currency"""
        try:
            ticker = self.get_ticker(symbol)
            if not ticker or 'last' not in ticker:
                return 0
            
            # Get market precision
            market_info = self.get_market_info(symbol)
            precision = market_info.get('precision', {}).get('amount', 8)
            
            # Calculate amount in base currency
            amount = usdt_amount / ticker['last']
            
            # Round to precision
            amount = round(amount, precision)
            
            return amount
            
        except Exception as e:
            logger.error(f"Error calculating order size: {e}")
            return 0
    
    def get_24h_volume(self, symbol: str) -> float:
        """Get 24-hour volume for a symbol"""
        try:
            ticker = self.get_ticker(symbol)
            return ticker.get('volume_24h', 0)
        except Exception as e:
            logger.error(f"Error getting 24h volume: {e}")
            return 0
    
    def is_market_active(self, symbol: str) -> bool:
        """Check if market is active and trading"""
        try:
            ticker = self.get_ticker(symbol)
            volume_24h = ticker.get('volume_24h', 0)
            
            # Check if volume meets minimum requirement
            return volume_24h >= self.config.MIN_VOLUME_24H
            
        except Exception as e:
            logger.error(f"Error checking market activity: {e}")
            return False
    
    def get_best_prices(self, symbol: str) -> Tuple[float, float]:
        """Get best bid and ask prices"""
        try:
            ticker = self.get_ticker(symbol)
            return ticker.get('bid', 0), ticker.get('ask', 0)
        except Exception as e:
            logger.error(f"Error getting best prices: {e}")
            return 0, 0
    
    def wait_for_order_fill(self, order_id: str, symbol: str, timeout: int = 300) -> bool:
        """Wait for an order to be filled"""
        try:
            start_time = time.time()
            
            while time.time() - start_time < timeout:
                order_status = self.get_order_status(order_id, symbol)
                
                if order_status.get('status') == 'closed':
                    logger.info(f"Order {order_id} filled successfully")
                    return True
                elif order_status.get('status') == 'canceled':
                    logger.info(f"Order {order_id} was cancelled")
                    return False
                
                time.sleep(5)  # Wait 5 seconds before checking again
            
            logger.warning(f"Order {order_id} fill timeout")
            return False
            
        except Exception as e:
            logger.error(f"Error waiting for order fill: {e}")
            return False
