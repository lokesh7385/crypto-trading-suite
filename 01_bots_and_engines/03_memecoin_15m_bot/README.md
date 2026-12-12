# 🐕 Memecoin Trading Bot

A sophisticated automated trading bot designed specifically for memecoin trading on cryptocurrency exchanges with a 15-minute timeframe strategy.

## 🚀 Features

- **15-Minute Timeframe Trading**: Optimized for short-term memecoin volatility
- **Multi-Exchange Support**: Compatible with Binance, KuCoin, OKX, and more
- **Advanced Technical Analysis**: RSI, MACD, Bollinger Bands, Stochastic, Volume analysis
- **Memecoin-Specific Patterns**: Volume spikes, momentum analysis, volatility adjustment
- **Risk Management**: Dynamic stop-loss, take-profit, position sizing
- **Real-time Dashboard**: Web-based monitoring and control interface
- **Database Tracking**: Complete trade history and performance analytics
- **Configurable Parameters**: Adjustable risk levels and trading strategies

## 📋 Prerequisites

- Python 3.8 or higher
- API keys from a supported cryptocurrency exchange
- Basic understanding of cryptocurrency trading
- **IMPORTANT**: Only use with funds you can afford to lose

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd memecoin-trading-bot
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   # Copy the example file
   cp env_example.txt .env
   
   # Edit .env with your API keys and settings
   nano .env
   ```

4. **Configure your exchange API keys**
   - Get API keys from your exchange (Binance, KuCoin, etc.)
   - Set `SANDBOX=true` for testing, `false` for live trading
   - Adjust position sizes and risk parameters

## ⚙️ Configuration

### Exchange Settings
- `EXCHANGE`: Choose your exchange (binance, kucoin, okx)
- `API_KEY`: Your exchange API key
- `API_SECRET`: Your exchange API secret
- `SANDBOX`: Set to `true` for testing, `false` for live trading

### Trading Parameters
- `MAX_POSITION_SIZE`: Maximum position size in USDT
- `STOP_LOSS_PERCENT`: Stop loss percentage (default: 5%)
- `TAKE_PROFIT_PERCENT`: Take profit percentage (default: 15%)
- `MAX_OPEN_TRADES`: Maximum number of concurrent positions
- `MAX_DAILY_LOSS`: Maximum daily loss limit in USDT

### Memecoin List
The bot is pre-configured to trade popular memecoins:
- DOGE/USDT, SHIB/USDT, PEPE/USDT, FLOKI/USDT
- BONK/USDT, WIF/USDT, BOME/USDT, MYRO/USDT

## 🚀 Usage

### Starting the Trading Bot

1. **Command Line Mode**
   ```bash
   python trading_bot.py
   ```

2. **Dashboard Mode (Recommended)**
   ```bash
   python dashboard.py
   ```
   Then open your browser to: http://127.0.0.1:8050

### Dashboard Features

- **Bot Control**: Start/Stop/Emergency Stop buttons
- **Real-time Statistics**: Total trades, win rate, PnL, active positions
- **Performance Charts**: PnL over time, trade distribution
- **Trade History**: Recent trades table with PnL tracking
- **Active Positions**: Current open positions and their status
- **Settings Panel**: Adjust trading parameters in real-time

## 📊 Trading Strategy

### Technical Indicators
- **RSI (Relative Strength Index)**: Identifies overbought/oversold conditions
- **MACD**: Trend following momentum indicator
- **Bollinger Bands**: Volatility and price channel analysis
- **Stochastic Oscillator**: Momentum and reversal signals
- **Volume Analysis**: Volume spikes and momentum confirmation

### Memecoin-Specific Logic
- **Volume Spike Detection**: Identifies unusual trading activity
- **Momentum Analysis**: Tracks short-term price movements
- **Volatility Adjustment**: Adjusts stop-loss based on market volatility
- **Trend Strength**: Confirms trend direction and strength

### Risk Management
- **Dynamic Position Sizing**: Based on confidence level and available balance
- **Stop Loss**: Automatic exit at predetermined loss levels
- **Take Profit**: Automatic exit at predetermined profit levels
- **Daily Loss Limits**: Prevents excessive daily losses
- **Maximum Open Trades**: Limits exposure to multiple positions

## 🔒 Safety Features

- **Sandbox Mode**: Test with paper trading before going live
- **Emergency Stop**: Immediately close all positions
- **Rate Limiting**: Respects exchange API limits
- **Error Handling**: Graceful handling of API failures
- **Logging**: Comprehensive logging for debugging and monitoring

## 📈 Performance Tracking

The bot automatically tracks:
- Trade history and PnL
- Win/loss ratios
- Daily performance metrics
- Risk metrics and exposure
- Technical indicator values

## ⚠️ Important Warnings

1. **Risk Disclosure**: Cryptocurrency trading is highly risky. Only trade with funds you can afford to lose.

2. **API Security**: Never share your API keys. Use API keys with trading permissions only (not withdrawal).

3. **Testing**: Always test in sandbox mode before using real funds.

4. **Monitoring**: Regularly monitor the bot's performance and adjust parameters as needed.

5. **Market Conditions**: Memecoins are highly volatile. The bot may not perform well in all market conditions.

## 🐛 Troubleshooting

### Common Issues

1. **API Connection Errors**
   - Verify API keys are correct
   - Check if exchange is accessible
   - Ensure API has trading permissions

2. **Insufficient Balance**
   - Check account balance
   - Adjust `MAX_POSITION_SIZE` in config
   - Verify minimum order sizes

3. **Rate Limiting**
   - Bot automatically handles rate limits
   - Increase delays if needed

4. **Database Errors**
   - Check file permissions for `trades.db`
   - Delete database file to reset if corrupted

### Logs
Check the `trading_bot.log` file for detailed error information and trading activity.

## 🔧 Customization

### Adding New Memecoins
Edit `config.py` and add new symbols to the `MEMECOINS` list:
```python
MEMECOINS = [
    'DOGE/USDT', 'SHIB/USDT', 'PEPE/USDT',
    'YOUR_NEW_COIN/USDT'  # Add here
]
```

### Modifying Trading Strategy
Edit `trading_strategy.py` to implement custom logic:
- Adjust confidence thresholds
- Modify risk calculations
- Add new technical indicators

### Changing Timeframes
Modify `TIMEFRAME` in config (supports: 1m, 5m, 15m, 1h, 4h, 1d)

## 📚 API Documentation

The bot uses the `ccxt` library for exchange integration. Refer to:
- [CCXT Documentation](https://docs.ccxt.com/)
- [Exchange-specific API docs](https://docs.ccxt.com/#exchanges)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational purposes. Use at your own risk.

## ⚖️ Disclaimer

This software is provided "as is" without warranty. The authors are not responsible for any financial losses incurred from using this bot. Cryptocurrency trading involves substantial risk and may not be suitable for all investors.

## 🆘 Support

For issues and questions:
1. Check the logs in `trading_bot.log`
2. Review the troubleshooting section
3. Check exchange status and API documentation
4. Open an issue on GitHub

---

**Remember: Never invest more than you can afford to lose! 🚨**
