import sqlite3
import json
from datetime import datetime
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Trades table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        amount REAL NOT NULL,
                        price REAL NOT NULL,
                        timestamp DATETIME NOT NULL,
                        status TEXT NOT NULL,
                        order_id TEXT,
                        trade_id TEXT,
                        pnl REAL DEFAULT 0,
                        stop_loss REAL,
                        take_profit REAL,
                        strategy TEXT,
                        notes TEXT
                    )
                ''')
                
                # Performance table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS performance (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date DATE NOT NULL,
                        total_trades INTEGER DEFAULT 0,
                        winning_trades INTEGER DEFAULT 0,
                        losing_trades INTEGER DEFAULT 0,
                        total_pnl REAL DEFAULT 0,
                        max_drawdown REAL DEFAULT 0,
                        win_rate REAL DEFAULT 0
                    )
                ''')
                
                # Signals table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS signals (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        signal_type TEXT NOT NULL,
                        strength REAL NOT NULL,
                        timestamp DATETIME NOT NULL,
                        indicators TEXT,
                        executed BOOLEAN DEFAULT FALSE
                    )
                ''')
                
                conn.commit()
                logger.info("Database initialized successfully")
                
        except Exception as e:
            logger.error(f"Error initializing database: {e}")
    
    def add_trade(self, trade_data: Dict) -> int:
        """Add a new trade to the database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO trades (symbol, side, amount, price, timestamp, status, order_id, trade_id, stop_loss, take_profit, strategy, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    trade_data['symbol'],
                    trade_data['side'],
                    trade_data['amount'],
                    trade_data['price'],
                    trade_data['timestamp'],
                    trade_data['status'],
                    trade_data.get('order_id'),
                    trade_data.get('trade_id'),
                    trade_data.get('stop_loss'),
                    trade_data.get('take_profit'),
                    trade_data.get('strategy'),
                    trade_data.get('notes')
                ))
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Error adding trade: {e}")
            return -1
    
    def update_trade(self, trade_id: int, updates: Dict):
        """Update trade information"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
                values = list(updates.values()) + [trade_id]
                cursor.execute(f"UPDATE trades SET {set_clause} WHERE id = ?", values)
                conn.commit()
        except Exception as e:
            logger.error(f"Error updating trade: {e}")
    
    def get_trades(self, symbol: Optional[str] = None, limit: int = 100) -> List[Dict]:
        """Get trade history"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                
                if symbol:
                    cursor.execute('''
                        SELECT * FROM trades WHERE symbol = ? ORDER BY timestamp DESC LIMIT ?
                    ''', (symbol, limit))
                else:
                    cursor.execute('''
                        SELECT * FROM trades ORDER BY timestamp DESC LIMIT ?
                    ''', (limit,))
                
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error getting trades: {e}")
            return []
    
    def get_open_trades(self) -> List[Dict]:
        """Get all open trades"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM trades WHERE status IN ('open', 'pending') ORDER BY timestamp DESC
                ''')
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error getting open trades: {e}")
            return []
    
    def add_signal(self, signal_data: Dict) -> int:
        """Add a new trading signal"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO signals (symbol, signal_type, strength, timestamp, indicators)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    signal_data['symbol'],
                    signal_data['signal_type'],
                    signal_data['strength'],
                    signal_data['timestamp'],
                    json.dumps(signal_data.get('indicators', {}))
                ))
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Error adding signal: {e}")
            return -1
    
    def get_daily_performance(self, date: str) -> Optional[Dict]:
        """Get performance metrics for a specific date"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM performance WHERE date = ?
                ''', (date,))
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception as e:
            logger.error(f"Error getting daily performance: {e}")
            return None
    
    def update_daily_performance(self, date: str, performance_data: Dict):
        """Update or insert daily performance data"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO performance (date, total_trades, winning_trades, losing_trades, total_pnl, max_drawdown, win_rate)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    date,
                    performance_data.get('total_trades', 0),
                    performance_data.get('winning_trades', 0),
                    performance_data.get('losing_trades', 0),
                    performance_data.get('total_pnl', 0),
                    performance_data.get('max_drawdown', 0),
                    performance_data.get('win_rate', 0)
                ))
                conn.commit()
        except Exception as e:
            logger.error(f"Error updating daily performance: {e}")
