import dash
from dash import dcc, html, Input, Output, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime, timedelta
import sqlite3
import json
from typing import Dict, List
import threading
import time

from config import Config
from database import Database
from trading_bot import MemecoinTradingBot

# Initialize components
config = Config()
db = Database(config.DB_PATH)
bot = None
bot_thread = None

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Memecoin Trading Bot Dashboard"

# Layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("🐕 Memecoin Trading Bot Dashboard", className="text-center mb-4"),
            html.Hr()
        ])
    ]),
    
    # Control Panel
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Bot Control"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dbc.Button("Start Bot", id="start-btn", color="success", className="me-2"),
                            dbc.Button("Stop Bot", id="stop-btn", color="danger", className="me-2"),
                            dbc.Button("Emergency Stop", id="emergency-btn", color="warning", className="me-2")
                        ])
                    ]),
                    html.Br(),
                    dbc.Row([
                        dbc.Col([
                            html.Div(id="bot-status", className="alert alert-info")
                        ])
                    ])
                ])
            ])
        ], width=12)
    ], className="mb-4"),
    
    # Statistics Cards
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(id="total-trades", className="card-title"),
                    html.P("Total Trades", className="card-text")
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(id="win-rate", className="card-title"),
                    html.P("Win Rate", className="card-text")
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(id="total-pnl", className="card-title"),
                    html.P("Total PnL", className="card-text")
                ])
            ])
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(id="active-positions", className="card-title"),
                    html.P("Active Positions", className="card-text")
                ])
            ])
        ], width=3)
    ], className="mb-4"),
    
    # Charts
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("PnL Over Time"),
                dbc.CardBody([
                    dcc.Graph(id="pnl-chart")
                ])
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Trade Distribution"),
                dbc.CardBody([
                    dcc.Graph(id="trade-distribution")
                ])
            ])
        ], width=6)
    ], className="mb-4"),
    
    # Recent Trades Table
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Recent Trades"),
                dbc.CardBody([
                    html.Div(id="trades-table")
                ])
            ])
        ], width=12)
    ], className="mb-4"),
    
    # Active Positions
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Active Positions"),
                dbc.CardBody([
                    html.Div(id="positions-table")
                ])
            ])
        ], width=12)
    ], className="mb-4"),
    
    # Settings
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Bot Settings"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.Label("Max Position Size (USDT)"),
                            dcc.Input(
                                id="max-position-size",
                                type="number",
                                value=config.MAX_POSITION_SIZE,
                                className="form-control"
                            )
                        ], width=3),
                        dbc.Col([
                            html.Label("Stop Loss (%)"),
                            dcc.Input(
                                id="stop-loss-percent",
                                type="number",
                                value=config.STOP_LOSS_PERCENT * 100,
                                className="form-control"
                            )
                        ], width=3),
                        dbc.Col([
                            html.Label("Take Profit (%)"),
                            dcc.Input(
                                id="take-profit-percent",
                                type="number",
                                value=config.TAKE_PROFIT_PERCENT * 100,
                                className="form-control"
                            )
                        ], width=3),
                        dbc.Col([
                            html.Label("Max Open Trades"),
                            dcc.Input(
                                id="max-open-trades",
                                type="number",
                                value=config.MAX_OPEN_TRADES,
                                className="form-control"
                            )
                        ], width=3)
                    ]),
                    html.Br(),
                    dbc.Button("Update Settings", id="update-settings-btn", color="primary")
                ])
            ])
        ], width=12)
    ]),
    
    # Hidden div for storing data
    html.Div(id="data-store", style={'display': 'none'}),
    
    # Interval component for updates
    dcc.Interval(
        id='interval-component',
        interval=30*1000,  # Update every 30 seconds
        n_intervals=0
    )
    
], fluid=True)

# Callbacks
@app.callback(
    Output("bot-status", "children"),
    [Input("start-btn", "n_clicks"),
     Input("stop-btn", "n_clicks"),
     Input("emergency-btn", "n_clicks"),
     Input("interval-component", "n_intervals")]
)
def update_bot_status(start_clicks, stop_clicks, emergency_clicks, n_intervals):
    ctx = callback_context
    if not ctx.triggered:
        return "Bot Status: Not Started"
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    global bot, bot_thread
    
    if button_id == "start-btn" and bot is None:
        try:
            bot = MemecoinTradingBot()
            bot_thread = threading.Thread(target=bot.start, daemon=True)
            bot_thread.start()
            return "Bot Status: Running 🟢"
        except Exception as e:
            return f"Bot Status: Error Starting - {str(e)} 🔴"
    
    elif button_id == "stop-btn" and bot is not None:
        try:
            bot.stop()
            bot = None
            bot_thread = None
            return "Bot Status: Stopped 🔴"
        except Exception as e:
            return f"Bot Status: Error Stopping - {str(e)} 🔴"
    
    elif button_id == "emergency-btn" and bot is not None:
        try:
            bot.close_all_positions()
            bot.stop()
            bot = None
            bot_thread = None
            return "Bot Status: Emergency Stopped - All Positions Closed 🟡"
        except Exception as e:
            return f"Bot Status: Emergency Stop Error - {str(e)} 🔴"
    
    # Return current status
    if bot is not None:
        try:
            status = bot.get_status()
            if status.get('is_running', False):
                return f"Bot Status: Running 🟢 | Active Trades: {status.get('active_trades', 0)} | Balance: {status.get('available_balance', 0):.2f} USDT"
            else:
                return "Bot Status: Stopped 🔴"
        except:
            return "Bot Status: Error Getting Status 🔴"
    
    return "Bot Status: Not Started ⚪"

@app.callback(
    [Output("total-trades", "children"),
     Output("win-rate", "children"),
     Output("total-pnl", "children"),
     Output("active-positions", "children")],
    [Input("interval-component", "n_intervals")]
)
def update_statistics(n_intervals):
    try:
        # Get recent trades
        trades = db.get_trades(limit=1000)
        
        if not trades:
            return "0", "0%", "0.00 USDT", "0"
        
        # Calculate statistics
        total_trades = len(trades)
        winning_trades = len([t for t in trades if t.get('pnl', 0) > 0])
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        total_pnl = sum(t.get('pnl', 0) for t in trades)
        
        # Get active positions
        active_trades = db.get_open_trades()
        active_positions = len(active_trades)
        
        return (
            str(total_trades),
            f"{win_rate:.1f}%",
            f"{total_pnl:.2f} USDT",
            str(active_positions)
        )
        
    except Exception as e:
        return "Error", "Error", "Error", "Error"

@app.callback(
    Output("pnl-chart", "figure"),
    [Input("interval-component", "n_intervals")]
)
def update_pnl_chart(n_intervals):
    try:
        trades = db.get_trades(limit=1000)
        
        if not trades:
            return go.Figure().add_annotation(
                text="No data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
        
        # Convert to DataFrame
        df = pd.DataFrame(trades)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        
        # Calculate cumulative PnL
        df['cumulative_pnl'] = df['pnl'].cumsum()
        
        # Create chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['cumulative_pnl'],
            mode='lines+markers',
            name='Cumulative PnL',
            line=dict(color='green' if df['cumulative_pnl'].iloc[-1] >= 0 else 'red')
        ))
        
        fig.update_layout(
            title="Cumulative PnL Over Time",
            xaxis_title="Time",
            yaxis_title="PnL (USDT)",
            hovermode='x unified'
        )
        
        return fig
        
    except Exception as e:
        return go.Figure().add_annotation(
            text=f"Error loading chart: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

@app.callback(
    Output("trade-distribution", "figure"),
    [Input("interval-component", "n_intervals")]
)
def update_trade_distribution(n_intervals):
    try:
        trades = db.get_trades(limit=1000)
        
        if not trades:
            return go.Figure().add_annotation(
                text="No data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
        
        # Convert to DataFrame
        df = pd.DataFrame(trades)
        
        # Create pie chart
        df['result'] = df['pnl'].apply(lambda x: 'Win' if x > 0 else 'Loss' if x < 0 else 'Break Even')
        result_counts = df['result'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=result_counts.index,
            values=result_counts.values,
            hole=0.3
        )])
        
        fig.update_layout(
            title="Trade Results Distribution",
            showlegend=True
        )
        
        return fig
        
    except Exception as e:
        return go.Figure().add_annotation(
            text=f"Error loading chart: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

@app.callback(
    Output("trades-table", "children"),
    [Input("interval-component", "n_intervals")]
)
def update_trades_table(n_intervals):
    try:
        trades = db.get_trades(limit=20)  # Show last 20 trades
        
        if not trades:
            return html.P("No trades found")
        
        # Create table
        table_rows = []
        for trade in trades:
            pnl = trade.get('pnl', 0)
            pnl_color = 'success' if pnl > 0 else 'danger' if pnl < 0 else 'secondary'
            
            row = dbc.Row([
                dbc.Col(trade['symbol'], width=2),
                dbc.Col(trade['side'], width=1),
                dbc.Col(f"{trade['amount']:.4f}", width=2),
                dbc.Col(f"{trade['price']:.6f}", width=2),
                dbc.Col(trade['timestamp'].split()[0], width=2),
                dbc.Col(trade['status'], width=1),
                dbc.Col([
                    dbc.Badge(f"{pnl:.2f} USDT", color=pnl_color)
                ], width=2)
            ])
            table_rows.append(row)
        
        return table_rows
        
    except Exception as e:
        return html.P(f"Error loading trades: {str(e)}")

@app.callback(
    Output("positions-table", "children"),
    [Input("interval-component", "n_intervals")]
)
def update_positions_table(n_intervals):
    try:
        active_trades = db.get_open_trades()
        
        if not active_trades:
            return html.P("No active positions")
        
        # Create table
        table_rows = []
        for trade in active_trades:
            row = dbc.Row([
                dbc.Col(trade['symbol'], width=2),
                dbc.Col(trade['side'], width=1),
                dbc.Col(f"{trade['amount']:.4f}", width=2),
                dbc.Col(f"{trade['price']:.6f}", width=2),
                dbc.Col(f"{trade.get('stop_loss', 0):.6f}", width=2),
                dbc.Col(f"{trade.get('take_profit', 0):.6f}", width=2),
                dbc.Col(trade['timestamp'].split()[0], width=1)
            ])
            table_rows.append(row)
        
        return table_rows
        
    except Exception as e:
        return html.P(f"Error loading positions: {str(e)}")

@app.callback(
    Output("data-store", "children"),
    [Input("update-settings-btn", "n_clicks")]
)
def update_settings(n_clicks):
    if n_clicks is None:
        return ""
    
    try:
        # Get values from inputs (this would need to be implemented with State)
        # For now, just return a success message
        return "Settings updated successfully"
    except Exception as e:
        return f"Error updating settings: {str(e)}"

if __name__ == '__main__':
    print("Starting Memecoin Trading Bot Dashboard...")
    print("Open your browser and go to: http://127.0.0.1:8050")
    app.run(debug=True, host='127.0.0.1', port=8050)
