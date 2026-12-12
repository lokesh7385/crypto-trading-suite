import os
from dotenv import load_dotenv

load_dotenv()
print(os.getenv('kD6uAwbDvC9JCcIaXA'))

class Config:
    # Exchange Configuration
    EXCHANGE = 'bybit'  # or 'kucoin', 'okx', etc.
    API_KEY = os.getenv('API_KEY')
    API_SECRET = os.getenv('API_SECRET')
    SANDBOX = os.getenv('SANDBOX', 'true').lower() == 'true'
    
    # Trading Configuration
    TIMEFRAME = '15m'
    BASE_CURRENCY = 'USDT'
    MAX_POSITION_SIZE = float(os.getenv('MAX_POSITION_SIZE', '100'))  # USDT
    STOP_LOSS_PERCENT = float(os.getenv('STOP_LOSS_PERCENT', '0.05'))  # 5%
    TAKE_PROFIT_PERCENT = float(os.getenv('TAKE_PROFIT_PERCENT', '0.15'))  # 15%
    
    # Memecoin Configuration
    MEMECOINS = [
        'DOGEUSDT', 'SHIBUSDT', 'PEPEUSDT', 'FLOKIUSDT', 
        'BONKUSDT', 'WIFUSDT', 'BOMEUSDT', 'MYROUSDT'
    ]
    
    # Technical Analysis Parameters
    RSI_PERIOD = 14
    RSI_OVERBOUGHT = 70
    RSI_OVERSOLD = 30
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    BOLLINGER_PERIOD = 20
    BOLLINGER_STD = 2
    
    # Risk Management
    MAX_OPEN_TRADES = int(os.getenv('MAX_OPEN_TRADES', '3'))
    MAX_DAILY_LOSS = float(os.getenv('MAX_DAILY_LOSS', '50'))  # USDT
    MIN_VOLUME_24H = float(os.getenv('MIN_VOLUME_24H', '1000000'))  # Minimum 24h volume
    
    # Database Configuration
    DB_PATH = 'trades.db'
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = 'trading_bot.log'
