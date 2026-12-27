import discord
from discord.ext import commands
import aiohttp
from aiohttp import web
import pandas as pd
import numpy as np
import ta
import asyncio
import os
import warnings
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta
import motor.motor_asyncio
import yfinance as yf

from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import mplfinance as mpf
import io

warnings.filterwarnings("ignore", category=RuntimeWarning, message="All-NaN slice encountered")

# === CONFIGURATION ===
FINNHUB_API_KEY = os.getenv('FINNHUB_API_KEY')
TWELVEDATA_API_KEY = os.getenv('TWELVEDATA_API_KEY')
DISCORD_TOKEN = os.getenv('DISCORD_TOKEN')
MONGODB_URI = os.getenv('MONGODB_URI')
PORT = int(os.getenv('PORT', 10000))
ALPACA_API_KEY = os.getenv('ALPACA_API_KEY')
ALPACA_SECRET_KEY = os.getenv('ALPACA_SECRET_KEY')
FRED_API_KEY = os.getenv('FRED_API_KEY')

client = motor.motor_asyncio.AsyncIOMotorClient(MONGODB_URI)
db = client['trading_bot']
watchlist_collection = db['watchlist']
holdings_collection = db['holdings']

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix='!', intents=intents, help_command=None)
bot._skip_check = lambda x, y: False

last_command_time = {}
user_busy = {}
cancellation_flags = {}

data_cache = {}
CACHE_DURATION = timedelta(minutes=10)

# ====================
# RATE LIMITERS
# ====================
class RateLimiter:
    def __init__(self, max_calls, period):
        self.max_calls = max_calls
        self.period = period
        self.calls = []
        self.lock = asyncio.Lock()

    async def wait_if_needed(self):
        async with self.lock:
            now = datetime.now()
            self.calls = [t for t in self.calls if now - t < timedelta(seconds=self.period)]
            if len(self.calls) >= self.max_calls:
                oldest = self.calls[0]
                sleep_time = (oldest + timedelta(seconds=self.period) - now).total_seconds()
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
            self.calls.append(now)

twelvedata_limiter = RateLimiter(max_calls=8, period=60)
finnhub_limiter = RateLimiter(max_calls=60, period=60)
coingecko_limiter = RateLimiter(max_calls=30, period=60)
fred_limiter = RateLimiter(max_calls=100, period=60)

# ====================
# WEB SERVER
# ====================
async def handle_health(request):
    return web.Response(text="OK")

async def start_web_server():
    app = web.Application()
    app.router.add_get('/', handle_health)
    app.router.add_get('/health', handle_health)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '0.0.0.0', PORT)
    await site.start()
    print(f"✅ Web server running on port {PORT}")

# ====================
# WATCHLIST FUNCTIONS
# ====================
async def load_watchlist():
    try:
        doc = await watchlist_collection.find_one({'_id': 'main'})
        if doc:
            return {"stocks": doc.get('stocks', []), "crypto": doc.get('crypto', [])}
        else:
            default = {
                "_id": "main",
                "stocks": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "VUG", "QUBT", "TSLA", "LYFT", "NFLX", "ORCL", "UBER", "HOOD", "SOFI", "SPY", "NIO", "PLTR", "GRAB", "LMT", "MARA", "SOUN", "APLD", "CLSK", "OPEN", "ASML", "RIOT", "AAL", "F", "FCEL"],
                "crypto": ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "DOGE/USD", "PEPE/USD", "LINK/USD"]
            }
            await watchlist_collection.insert_one(default)
            return default
    except Exception as e:
        print(f"❌ Error loading watchlist: {e}")
        return {"stocks": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "VUG", "QUBT", "TSLA", "LYFT", "NFLX", "ORCL", "UBER", "HOOD", "SOFI", "SPY", "NIO", "PLTR", "GRAB", "LMT", "MARA", "SOUN", "APLD", "CLSK", "OPEN", "ASML", "RIOT", "AAL", "F", "FCEL"],
                "crypto": ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "DOGE/USD", "PEPE/USD", "LINK/USD"]}

async def save_watchlist(watchlist):
    try:
        await watchlist_collection.replace_one(
            {'_id': 'main'},
            {'_id': 'main', 'stocks': watchlist['stocks'], 'crypto': watchlist['crypto']},
            upsert=True
        )
        print(f"✅ Watchlist saved")
        return True
    except Exception as e:
        print(f"❌ Error saving watchlist: {e}")
        return False

def normalize_symbol(symbol):
    symbol = symbol.upper()
    crypto_map = {
        'BTC': 'BTC/USD', 'ETH': 'ETH/USD', 'SOL': 'SOL/USD',
        'XRP': 'XRP/USD', 'DOGE': 'DOGE/USD', 'PEPE': 'PEPE/USD',
        'ADA': 'ADA/USD', 'DOT': 'DOT/USD', 'LINK': 'LINK/USD'
    }
    if symbol in crypto_map:
        return crypto_map[symbol]
    if '/' in symbol:
        return symbol
    return symbol

def get_tradingview_web_link(symbol):
    if '/' in symbol:
        base = symbol.split('/')[0]
        exchange = "BINANCE"
        tv_symbol = f"{exchange}:{base}USDT"
    else:
        exchange = "NASDAQ"
        tv_symbol = f"{exchange}:{symbol}"
    return f"https://www.tradingview.com/chart/?symbol={tv_symbol}"

# ====================
# DATA FETCHING
# ====================
async def fetch_finnhub(symbol, timeframe):
    resolution_map = {'5min': '5', '15min': '15', '30min': '30', '1h': '60', '4h': '240', 'daily': 'D', 'weekly': 'W'}
    resolution = resolution_map.get(timeframe)
    if not resolution:
        return None
    url = "https://finnhub.io/api/v1/stock/candle"
    params = {
        'symbol': symbol, 'resolution': resolution,
        'from': int((datetime.now() - timedelta(days=60)).timestamp()),
        'to': int(datetime.now().timestamp()), 'token': FINNHUB_API_KEY
    }
    await finnhub_limiter.wait_if_needed()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get(url, params=params) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                if data.get('s') != 'ok':
                    return None
                df = pd.DataFrame({
                    'timestamp': pd.to_datetime(data['t'], unit='s'),
                    'open': data['o'], 'high': data['h'],
                    'low': data['l'], 'close': data['c'], 'volume': data['v']
                }).set_index('timestamp')
                return df
    except Exception:
        return None

async def fetch_twelvedata(symbol, timeframe):
    interval_map = {'5min': '5min', '15min': '15min', '30min': '30min', '1h': '1h', '4h': '4h', 'daily': '1day', 'weekly': '1week'}
    interval = interval_map.get(timeframe)
    if not interval:
        return None
    url = "https://api.twelvedata.com/time_series"
    params = {'symbol': symbol, 'interval': interval, 'apikey': TWELVEDATA_API_KEY, 'outputsize': 500}
    await twelvedata_limiter.wait_if_needed()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get(url, params=params) as resp:
                if resp.status == 429:
                    await asyncio.sleep(60)
                    return None
                data = await resp.json()
                if 'values' not in data:
                    return None
                df = pd.DataFrame(data['values'])
                df = df.rename(columns={'datetime': 'timestamp'})
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
                df = df.astype(float).sort_index()
                return df
    except Exception:
        return None

async def fetch_coingecko_ohlc(symbol, timeframe):
    base = symbol.split('/')[0].lower()
    coin_map = {'btc': 'bitcoin', 'eth': 'ethereum', 'sol': 'solana', 'xrp': 'ripple', 'doge': 'dogecoin',
                'pepe': 'pepecoin', 'ada': 'cardano', 'dot': 'polkadot', 'link': 'chainlink'}
    coin_id = coin_map.get(base)
    if not coin_id:
        return None
    days_map = {'5min': 1, '15min': 2, '30min': 2, '1h': 7, '4h': 7, 'daily': 30, 'weekly': 90}
    days = days_map.get(timeframe)
    if not days:
        return None
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/ohlc"
    params = {'vs_currency': 'usd', 'days': days}
    await coingecko_limiter.wait_if_needed()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get(url, params=params) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                df['volume'] = np.nan
                return df
    except Exception:
        return None

async def fetch_ohlcv(symbol, timeframe):
    cache_key = f"{symbol}_{timeframe}"
    now = datetime.now()
    if cache_key in data_cache and data_cache[cache_key][1] > now:
        return data_cache[cache_key][0]
    df = None
    is_crypto = '/' in symbol
    if timeframe == '30min' and not is_crypto and ALPACA_API_KEY and ALPACA_SECRET_KEY:
        try:
            client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
            request = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Minute,
                                       timeframe_multiplier=15, start=now - timedelta(days=60), end=now)
            bars = await asyncio.to_thread(client.get_stock_bars, request)
            if bars.data:
                df_15 = bars.df.reset_index(level=0, drop=True)
                df_15.index = pd.to_datetime(df_15.index)
                df_30 = df_15.resample('30T').agg({'open': 'first', 'high': 'max', 'low': 'min',
                                                   'close': 'last', 'volume': 'sum'}).dropna()
                if not df_30.empty:
                    df = df_30
        except Exception as e:
            print(f"Alpaca 15min fetch failed: {e}")
    if df is None and not is_crypto and ALPACA_API_KEY and ALPACA_SECRET_KEY:
        tf_map = {'5min': (TimeFrame.Minute, 5), '15min': (TimeFrame.Minute, 15), '1h': (TimeFrame.Hour, 1),
                  '4h': (TimeFrame.Hour, 4), 'daily': (TimeFrame.Day, 1), 'weekly': (TimeFrame.Week, 1)}
        if timeframe in tf_map:
            tf, mult = tf_map[timeframe]
            try:
                client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)
                request = StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf, timeframe_multiplier=mult,
                                           start=now - timedelta(days=60), end=now)
                bars = await asyncio.to_thread(client.get_stock_bars, request)
                if bars.data:
                    df = bars.df.reset_index(level=0, drop=True)[['open', 'high', 'low', 'close', 'volume']]
            except Exception as e:
                print(f"Alpaca fetch failed: {e}")
    if df is None and not is_crypto:
        df = await fetch_finnhub(symbol, timeframe)
    if df is None and not is_crypto:
        df = await fetch_twelvedata(symbol, timeframe)
    if is_crypto:
        if ALPACA_API_KEY and ALPACA_SECRET_KEY:
            tf_map = {'5min': (TimeFrame.Minute, 5), '15min': (TimeFrame.Minute, 15), '1h': (TimeFrame.Hour, 1),
                      '4h': (TimeFrame.Hour, 4), 'daily': (TimeFrame.Day, 1), 'weekly': (TimeFrame.Week, 1)}
            if timeframe in tf_map:
                tf, mult = tf_map[timeframe]
                try:
                    client = CryptoHistoricalDataClient()
                    alpaca_symbol = symbol
                    request = CryptoBarsRequest(symbol_or_symbols=alpaca_symbol, timeframe=tf,
                                                timeframe_multiplier=mult, start=now - timedelta(days=60), end=now)
                    bars = await asyncio.to_thread(client.get_crypto_bars, request)
                    if bars.data:
                        df = bars.df.reset_index(level=0, drop=True)[['open', 'high', 'low', 'close', 'volume']]
                except Exception as e:
                    print(f"Alpaca crypto fetch failed: {e}")
        if df is None:
            df = await fetch_coingecko_ohlc(symbol, timeframe)
    if df is not None and not df.empty:
        data_cache[cache_key] = (df, now + CACHE_DURATION)
    return df

async def fetch_fred_series(series_id, limit=1):
    if not FRED_API_KEY:
        return None
    url = f"https://api.stlouisfed.org/fred/series/observations"
    params = {
        'series_id': series_id,
        'api_key': FRED_API_KEY,
        'file_type': 'json',
        'sort_order': 'desc',
        'limit': limit,
        'observation_start': (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    }
    await fred_limiter.wait_if_needed()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get(url, params=params) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                obs = data.get('observations', [])
                if not obs:
                    return None
                results = []
                for o in obs:
                    try:
                        v = float(o['value'])
                        results.append((o['date'], v))
                    except (ValueError, KeyError):
                        continue
                return results
    except Exception as e:
        print(f"FRED fetch failed for {series_id}: {e}")
        return None

async def fetch_market_regime():
    regime = {
        'junk_spread': None,
        'junk_spread_status': 'unknown',
        'treasury_10y': None,
        'treasury_10y_status': 'unknown',
        'vix': None,
        'vix_status': 'unknown',
        'private_credit': 'manual',
        'tripwires_tripped': 0,
        'tripwires_total': 2,
        'regime': 'UNKNOWN',
        'regime_color': 0x888888,
        'flashing_count': 0,
        'signs': []
    }
    junk_data = await fetch_fred_series('BAMLH0A0HYM2', limit=5)
    if junk_data:
        latest_spread = junk_data[0][1]
        regime['junk_spread'] = latest_spread
        if latest_spread >= 5.0:
            regime['junk_spread_status'] = 'FLASHING'
            regime['tripwires_tripped'] += 1
        elif latest_spread >= 4.0:
            regime['junk_spread_status'] = 'WATCH'
        else:
            regime['junk_spread_status'] = 'CALM'
    try:
        tnx = yf.Ticker('^TNX')
        hist = tnx.history(period='5d')
        if not hist.empty:
            yield_10y = float(hist['Close'].iloc[-1])
            regime['treasury_10y'] = yield_10y
            if yield_10y >= 5.31:
                regime['treasury_10y_status'] = 'FLASHING'
                regime['tripwires_tripped'] += 1
            elif yield_10y >= 5.0:
                regime['treasury_10y_status'] = 'WATCH'
            else:
                regime['treasury_10y_status'] = 'CALM'
    except Exception as e:
        print(f"10Y Treasury fetch failed: {e}")
    try:
        vix = yf.Ticker('^VIX')
        hist = vix.history(period='5d')
        if not hist.empty:
            vix_val = float(hist['Close'].iloc[-1])
            regime['vix'] = vix_val
            if vix_val >= 30:
                regime['vix_status'] = 'FLASHING'
            elif vix_val >= 22:
                regime['vix_status'] = 'WATCH'
            else:
                regime['vix_status'] = 'CALM'
    except Exception as e:
        print(f"VIX fetch failed: {e}")
    regime['private_credit'] = 'MANUAL (check end of March)'
    if regime['tripwires_tripped'] >= 2:
        regime['regime'] = 'CRASH-READY'
        regime['regime_color'] = 0xff0000
    elif regime['tripwires_tripped'] == 1:
        regime['regime'] = 'CAUTION'
        regime['regime_color'] = 0xffff00
    elif regime['junk_spread'] is not None:
        regime['regime'] = 'BOOM-READY'
        regime['regime_color'] = 0x00ff00
    signs = [
        {'name': 'Something new (AI)', 'status': 'FLASHING', 'detail': 'AI debt $1.1T, $1T bank exposure'},
        {'name': 'Prices stretched', 'status': 'FLASHING', 'detail': 'CAPE 38, Buffett 210%, top10 39%'},
        {'name': 'Leverage', 'status': 'FLASHING', 'detail': 'Margin debt $1.36T, Nov drop $87.6B'},
        {'name': 'Wired into system', 'status': 'WATCH', 'detail': 'Private credit $1.5T, 4 qtrs blocked'},
        {'name': 'Confidence cracks', 'status': 'WATCH', 'detail': 'Junk spread 3.71%, VIX ~20'},
    ]
    regime['signs'] = signs
    regime['flashing_count'] = sum(1 for s in signs if s['status'] == 'FLASHING')
    return regime

async def fetch_analyst_ratings(symbol, limit=3):
    url = "https://finnhub.io/api/v1/stock/recommendation"
    params = {'symbol': symbol, 'token': FINNHUB_API_KEY}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            async with session.get(url, params=params) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json()
                return data[:limit] if data else []
    except Exception:
        return []

async def fetch_earnings_upcoming(symbol, days=90):
    try:
        stock = yf.Ticker(symbol)
        earnings_dates = stock.earnings_dates
        if earnings_dates is None or earnings_dates.empty:
            return []
        today = datetime.now().date()
        upcoming = []
        for date, row in earnings_dates.iterrows():
            e_date = date.date() if hasattr(date, 'date') else datetime.strptime(str(date), '%Y-%m-%d').date()
            if e_date >= today:
                eps_est = row.get('epsEstimated') if 'epsEstimated' in row else row.get('epsEstimate')
                eps_est = 'N/A' if eps_est is None or pd.isna(eps_est) else f"{eps_est:.2f}"
                upcoming.append({'date': e_date.strftime('%Y-%m-%d'), 'epsEstimate': eps_est, 'hour': 'AMC'})
        return upcoming
    except Exception:
        return []

# ====================
# INDICATORS
# ====================
def calculate_indicators(df):
    df['ema5'] = ta.trend.ema_indicator(df['close'], window=5)
    df['ema13'] = ta.trend.ema_indicator(df['close'], window=13)
    df['ema50'] = ta.trend.ema_indicator(df['close'], window=50)
    df['ema200'] = ta.trend.ema_indicator(df['close'], window=200)
    bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=3)
    df['bb_upper'] = bb.bollinger_hband()
    df['bb_lower'] = bb.bollinger_lband()
    df['bb_basis'] = bb.bollinger_mavg()
    df['rsi'] = ta.momentum.rsi(df['close'], window=14)
    if 'volume' in df.columns and df['volume'].notna().any():
        df['volume_avg'] = df['volume'].rolling(window=20).mean()
    else:
        df['volume_avg'] = None
    return df

def get_signals(df):
    if len(df) < 2:
        return {}
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    signals = {}
    signals['price'] = latest['close']
    signals['ema5'] = latest['ema5']
    signals['ema13'] = latest['ema13']
    signals['ema50'] = latest['ema50']
    signals['ema200'] = latest['ema200']
    if 'volume' in latest and 'volume_avg' in latest and pd.notna(latest['volume_avg']):
        signals['volume'] = latest['volume']
        signals['volume_avg'] = latest['volume_avg']
    else:
        signals['volume'] = None
        signals['volume_avg'] = None
    signals['trend'] = 'UPTREND' if latest['close'] > latest['ema50'] and latest['ema5'] > latest['ema13'] else 'DOWNTREND'
    signals['support_20'] = df['low'].tail(20).min()
    signals['resistance_20'] = df['high'].tail(20).max()
    signals['ema5_above_13'] = latest['ema5'] > latest['ema13']
    signals['ema13_above_50'] = latest['ema13'] > latest['ema50']
    signals['ema5_cross_above_13'] = prev['ema5'] <= prev['ema13'] and latest['ema5'] > latest['ema13']
    signals['ema5_cross_below_13'] = prev['ema5'] >= prev['ema13'] and latest['ema5'] < latest['ema13']
    signals['ema13_cross_above_50'] = prev['ema13'] <= prev['ema50'] and latest['ema13'] > latest['ema50']
    signals['ema13_cross_below_50'] = prev['ema13'] >= prev['ema50'] and latest['ema13'] < latest['ema50']
    signals['touch_upper_bb'] = latest['high'] >= latest['bb_upper']
    signals['touch_lower_bb'] = latest['low'] <= latest['bb_lower']
    signals['rsi'] = latest['rsi']
    signals['rsi_overbought'] = latest['rsi'] >= 75
    signals['rsi_oversold'] = latest['rsi'] <= 25
    signals['buy_signal'] = signals['ema5_cross_above_13'] and latest['rsi'] >= 50
    signals['sell_signal'] = signals['ema5_cross_below_13'] and latest['rsi'] <= 50
    signals['overbought_triangle'] = signals['touch_upper_bb'] and signals['rsi_overbought']
    signals['oversold_triangle'] = signals['touch_lower_bb'] and signals['rsi_oversold']
    bullish = [signals['ema5_cross_above_13'], signals['ema13_cross_above_50'], signals['buy_signal'],
               signals['oversold_triangle'], signals['rsi_oversold']]
    bearish = [signals['ema5_cross_below_13'], signals['ema13_cross_below_50'], signals['sell_signal'],
               signals['overbought_triangle'], signals['rsi_overbought']]
    signals['bullish_count'] = sum(bullish)
    signals['bearish_count'] = sum(bearish)
    signals['net_score'] = signals['bullish_count'] - signals['bearish_count']
    return signals

def get_rating(signals):
    net = signals['net_score']
    rsi = signals['rsi']
    buy_signal = signals['buy_signal']
    sell_signal = signals['sell_signal']
    above_200 = signals['price'] > signals['ema200'] if not pd.isna(signals['ema200']) else False
    ob_triangle = signals['overbought_triangle']
    os_triangle = signals['oversold_triangle']
    if net >= 2 or (buy_signal and rsi >= 60) or os_triangle:
        return "STRONG BUY", 0x00ff00
    elif net == 1 or (buy_signal and rsi >= 50):
        return "BUY", 0x00cc00
    elif net == 0 and (above_200 or signals['rsi_oversold'] or os_triangle):
        return "WEAK BUY", 0x88ff88
    elif net <= -2 or (sell_signal and rsi <= 40) or ob_triangle:
        return "STRONG SELL", 0xff0000
    elif net == -1 or (sell_signal and rsi <= 50):
        return "SELL", 0xcc0000
    elif net == 0 and (not above_200 or signals['rsi_overbought'] or ob_triangle):
        return "WEAK SELL", 0xff8888
    else:
        return "NEUTRAL", 0xffff00

# ====================
# MOE'S THREE QUESTIONS
# ====================
def moe_three_questions(df, signals):
    price = signals['price']
    ema5, ema13, ema50 = signals['ema5'], signals['ema13'], signals['ema50']
    q1 = price > ema5 if not pd.isna(ema5) else False
    q2 = price > ema13 if not pd.isna(ema13) else False
    q3 = price > ema50 if not pd.isna(ema50) else False
    stacked = (not pd.isna(ema5) and not pd.isna(ema13) and not pd.isna(ema50)
               and ema5 > ema13 > ema50)
    both_above_50 = (not pd.isna(ema5) and not pd.isna(ema13) and not pd.isna(ema50)
                     and ema5 > ema50 and ema13 > ema50)
    lines = []
    lines.append(f"1. Above 5 EMA?   {'🟢 YES' if q1 else '🔴 NO'}  (${ema5:.2f})" if not pd.isna(ema5) else "1. Above 5 EMA?   ⚪ N/A")
    if q2:
        leg = "→ bounce has legs"
    else:
        leg = "→ bounce may fail (rejected at 13)"
    lines.append(f"2. Above 13 EMA?  {'🟢 YES' if q2 else '🔴 NO'}  (${ema13:.2f}) {leg}" if not pd.isna(ema13) else "2. Above 13 EMA?  ⚪ N/A")
    if q3:
        trend = "→ trend intact"
    else:
        trend = "→ trend broken (don't argue with 50)"
    lines.append(f"3. Above 50 EMA?  {'🟢 YES' if q3 else '🔴 NO'}  (${ema50:.2f}) {trend}" if not pd.isna(ema50) else "3. Above 50 EMA?  ⚪ N/A")
    if stacked:
        lines.append("Stack: 5 > 13 > 50 ✅ (strongest bullish alignment)")
    elif both_above_50:
        lines.append("5 & 13 both above 50? 🟢 YES → strong bullish signal")
    elif not pd.isna(ema5) and not pd.isna(ema13) and not pd.isna(ema50) and ema5 < ema13 < ema50:
        lines.append("Stack: 5 < 13 < 50 🔴 (bearish alignment)")
    else:
        lines.append("Stack: mixed – no clean alignment")
    return "\n".join(lines)

# ====================
# CHANNEL DETECTION
# ====================
def detect_channel(df, lookback=20):
    if len(df) < lookback:
        return None
    recent = df.tail(lookback)
    floor = recent['low'].min()
    ceiling = recent['high'].max()
    if ceiling <= floor:
        return None
    price = df['close'].iloc[-1]
    tolerance = (ceiling - floor) * 0.02
    floor_touches = int((recent['low'] <= floor + tolerance).sum())
    ceiling_touches = int((recent['high'] >= ceiling - tolerance).sum())
    pos = (price - floor) / (ceiling - floor) if ceiling > floor else 0.5
    if pos <= 0.33:
        zone = "LOWER THIRD → near bounce zone"
    elif pos >= 0.67:
        zone = "UPPER THIRD → near resistance"
    else:
        zone = "MIDDLE → no edge"
    last_close = df['close'].iloc[-1]
    broken_up = last_close > ceiling
    broken_down = last_close < floor
    if broken_up:
        status = "🔴 BROKEN UP – strong candle closed above ceiling"
    elif broken_down:
        status = "🔴 BROKEN DOWN – strong candle closed below floor"
    else:
        status = "INTACT (no close outside yet)"
    return {
        'floor': floor, 'ceiling': ceiling,
        'floor_touches': floor_touches, 'ceiling_touches': ceiling_touches,
        'position': pos, 'zone': zone, 'status': status,
        'broken_up': broken_up, 'broken_down': broken_down
    }

# ====================
# PANIC LINE
# ====================
def compute_panic_line(df, signals, channel):
    price = signals['price']
    candidates = []
    if channel:
        candidates.append(('Channel floor', channel['floor']))
    candidates.append(('20-day low', signals['support_20']))
    swing_lows = df['low'].tail(40).nsmallest(5).values
    for s in swing_lows:
        candidates.append(('Recent swing low', s))
    below = [(name, lvl) for name, lvl in candidates if lvl < price]
    if not below:
        return None
    below.sort(key=lambda x: x[1], reverse=True)
    name, level = below[0]
    return {'price': level, 'label': name, 'timeframe': 'DAILY CLOSE'}

# ====================
# DOUBLE BOTTOM DETECTION
# ====================
def detect_double_bottom(df, lookback=60):
    if len(df) < lookback:
        return None
    recent = df.tail(lookback)
    lows = recent['low'].values
    window = 5
    swing_low_idx = []
    for i in range(window, len(lows) - window):
        if lows[i] == min(lows[i-window:i+window+1]):
            swing_low_idx.append(i)
    if len(swing_low_idx) < 2:
        return None
    i1, i2 = swing_low_idx[-2], swing_low_idx[-1]
    l1, l2 = lows[i1], lows[i2]
    if abs(l1 - l2) / l1 > 0.03:
        return None
    neckline = recent['high'].iloc[i1:i2+1].max()
    price = df['close'].iloc[-1]
    breakout = price > neckline
    return {'first_low': l1, 'second_low': l2, 'neckline': neckline,
            'breakout': breakout, 'near_second_low': abs(price - l2) / l2 < 0.03,
            'low1_date': recent.index[i1], 'low2_date': recent.index[i2],
            'neckline_idx': i2}

# ====================
# CLOSE VS WICK
# ====================
def is_candle_closed(df):
    try:
        last_ts = df.index[-1]
        if hasattr(last_ts, 'date'):
            last_date = last_ts.date()
        else:
            last_date = datetime.strptime(str(last_ts)[:10], '%Y-%m-%d').date()
        return last_date < datetime.now().date()
    except Exception:
        return True

# ====================
# SELL SIGNALS
# ====================
def get_sell_signal(df, signals):
    current_price = signals['price']
    ema13 = signals['ema13']
    ema50 = signals['ema50']
    rsi = signals['rsi']
    structure = analyze_structure(df)
    channel = detect_channel(df)
    sell_now = False
    if structure['last_event'] == 'CHoCH' and structure['last_event_direction'] == 'down':
        sell_now = True
    if structure['last_event'] == 'BOS' and structure['last_event_direction'] == 'down':
        sell_now = True
    if not pd.isna(ema50) and current_price < ema50:
        sell_now = True
    if rsi < 40:
        sell_now = True
    if sell_now:
        return 'SELL_NOW', 0xff0000
    sell_reduce = False
    if signals['ema5_cross_below_13']:
        sell_reduce = True
    if signals['ema13_cross_below_50']:
        sell_reduce = True
    if rsi > 75:
        sell_reduce = True
    if channel and channel['position'] >= 0.67:
        sell_reduce = True
    if sell_reduce:
        return 'SELL_REDUCE', 0xff8800
    return 'HOLD', 0x00ff00

# ====================
# REAL HISTORICAL SETUP FINDER
# ====================
def find_real_setup(df, signals, channel, double_bottom, structure):
    lookback_df = df.tail(60).copy()
    lookback_df = calculate_indicators(lookback_df)
    n = len(lookback_df)
    best = None

    if double_bottom and double_bottom.get('neckline'):
        neck = double_bottom['neckline']
        for i in range(n - 1, 0, -1):
            row = lookback_df.iloc[i]
            prev = lookback_df.iloc[i - 1]
            if row['close'] > neck and prev['close'] <= neck:
                best = {
                    'type': f"Double bottom breakout above ${neck:.2f}",
                    'date': lookback_df.index[i],
                    'price': float(row['close']),
                    'stop': float(min(prev['low'], double_bottom['second_low'])),
                }
                break

    if not best and channel and channel.get('floor'):
        floor = channel['floor']
        tol = (channel['ceiling'] - floor) * 0.05
        for i in range(n - 1, 1, -1):
            row = lookback_df.iloc[i]
            prev = lookback_df.iloc[i - 1]
            touched_floor = prev['low'] <= floor + tol
            crossed_5 = prev['close'] <= prev['ema5'] and row['close'] > row['ema5']
            if touched_floor and crossed_5:
                best = {
                    'type': f"Channel floor bounce at ${floor:.2f}",
                    'date': lookback_df.index[i],
                    'price': float(row['close']),
                    'stop': float(floor),
                }
                break

    if not best:
        try:
            struct_full = analyze_structure(lookback_df)
            up_events = [e for e in struct_full.get('choch_events', []) if e.get('direction') == 'up']
            if up_events:
                ev = sorted(up_events, key=lambda x: x['date'])[-1]
                idx = None
                for i in range(n - 1, -1, -1):
                    if lookback_df.index[i] >= ev['date']:
                        idx = i
                        break
                if idx is not None:
                    row = lookback_df.iloc[idx]
                    best = {
                        'type': f"CHoCH UP near ${ev['price']:.2f}",
                        'date': lookback_df.index[idx],
                        'price': float(row['close']),
                        'stop': float(row['low']),
                    }
        except Exception:
            pass

    if not best:
        last = lookback_df.iloc[-1]
        best = {
            'type': "Current setup (no historical trigger found)",
            'date': lookback_df.index[-1],
            'price': float(last['close']),
            'stop': float(signals['support_20']),
        }

    cur = float(lookback_df['close'].iloc[-1])
    buy = best['price']
    best['result_pct'] = (cur - buy) / buy * 100 if buy else 0
    best['current_price'] = cur
    return best

# ====================
# 8-TEST 2027 FORECAST
# ====================
def get_forecast_tests():
    return [
        {'name': 'Reset', 'status': 'GREEN', 'detail': 'Double bottom formed, 6 days up 7%'},
        {'name': 'Profits', 'status': 'GREEN', 'detail': '$273 → $367 → $428 → $499 (2028)'},
        {'name': 'Price', 'status': 'GREEN', 'detail': 'Forward P/E $17 (below 5yr avg 19.7)'},
        {'name': 'Calendar', 'status': 'GREEN', 'detail': 'Year 3 avg +17.2% — best of cycle'},
        {'name': 'AI money', 'status': 'GREEN', 'detail': '$470B → $870B → $1.3T earmarked'},
        {'name': 'Cash', 'status': 'GREEN', 'detail': 'Money market $8T record ($3.11T retail)'},
        {'name': 'Rates', 'status': 'YELLOW', 'detail': '5% yields OK (26/35 up), but year after Fed raises = 12.4% avg'},
        {'name': 'Big years', 'status': 'GREEN', 'detail': '22/76 years up 20%+, 56/76 up — Dow 60K next'},
    ]

def get_forecast_summary():
    tests = get_forecast_tests()
    green = sum(1 for t in tests if t['status'] == 'GREEN')
    yellow = sum(1 for t in tests if t['status'] == 'YELLOW')
    red = sum(1 for t in tests if t['status'] == 'RED')
    return {'tests': tests, 'green': green, 'yellow': yellow, 'red': red,
            'sp_target': 9250, 'current_sp': 7378, 'upside': 25.4,
            'bear_case': 'Stifel: 7,900 then 7,000 · Goldman: 8,280 · Downside: 6,600 (-11%)'}

# ====================
# HOLDINGS FUNCTIONS
# ====================
async def load_holdings(user_id):
    try:
        docs = await holdings_collection.find({'user_id': str(user_id)}).to_list(length=100)
        return [{'symbol': d['symbol'], 'entry': d['entry'], 'date': d.get('date', '')} for d in docs]
    except Exception as e:
        print(f"Error loading holdings: {e}")
        return []

async def save_holding(user_id, symbol, entry):
    try:
        await holdings_collection.update_one(
            {'user_id': str(user_id), 'symbol': symbol},
            {'$set': {'user_id': str(user_id), 'symbol': symbol, 'entry': entry, 'date': datetime.now().isoformat()}},
            upsert=True
        )
        return True
    except Exception as e:
        print(f"Error saving holding: {e}")
        return False

async def remove_holding(user_id, symbol):
    try:
        result = await holdings_collection.delete_one({'user_id': str(user_id), 'symbol': symbol})
        return result.deleted_count > 0
    except Exception as e:
        print(f"Error removing holding: {e}")
        return False

# ====================
# CHART GENERATION
# ====================
def generate_chart_image(df, symbol, timeframe):
    if len(df) < 20:
        return None
    if timeframe in ['5min', '15min', '1h']:
        chart_data = df[['open', 'high', 'low', 'close', 'volume']].tail(50).copy()
    else:
        chart_data = df[['open', 'high', 'low', 'close', 'volume']].tail(30).copy()
    chart_data.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    mc = mpf.make_marketcolors(up='#26a69a', down='#ef5350', edge='white', wick='white', volume='in', inherit=True)
    s = mpf.make_mpf_style(marketcolors=mc, gridstyle='--', y_on_right=False, facecolor='#1e1e1e',
                           figcolor='#1e1e1e', gridcolor='#444444')
    apds = []
    chart_len = len(chart_data)
    if not df['ema5'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema5'].tail(chart_len), color='#00ff00', width=2.5, label='EMA5'))
    if not df['ema13'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema13'].tail(chart_len), color='#ffd700', width=2.5, label='EMA13'))
    if not df['ema50'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema50'].tail(chart_len), color='#ff4444', width=2.5, label='EMA50'))
    if not df['ema200'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema200'].tail(chart_len), color='#ff00ff', width=3.5, label='EMA200'))
    try:
        volume_all_nan = chart_data['Volume'].isna().all()
        fig, axes = mpf.plot(chart_data, type='candle', style=s, addplot=apds, volume=not volume_all_nan,
                             figsize=(10,6), returnfig=True, title=f'{symbol} – {timeframe}', tight_layout=True)
        if apds:
            axes[0].legend(loc='upper left', fontsize=9, facecolor='#333333', edgecolor='white',
                           labelcolor='white', framealpha=0.8)
        axes[0].tick_params(colors='white')
        axes[0].yaxis.label.set_color('white')
        axes[0].xaxis.label.set_color('white')
        axes[0].set_facecolor('#1e1e1e')
        if not volume_all_nan:
            axes[2].set_ylabel('Volume', color='white')
            axes[2].tick_params(colors='white')
            axes[2].yaxis.label.set_color('white')
            axes[2].set_facecolor('#1e1e1e')
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmpfile:
            fig.savefig(tmpfile.name, format='PNG', dpi=120, bbox_inches='tight', facecolor=s['facecolor'])
            tmpfile.flush()
            with open(tmpfile.name, 'rb') as f:
                img_data = f.read()
        os.unlink(tmpfile.name)
        plt.close(fig)
        return io.BytesIO(img_data)
    except Exception as e:
        print(f"Chart generation failed: {e}")
        try:
            plt.close('all')
        except Exception:
            pass
        return None

def generate_replay_chart(df, symbol, timeframe, setup):
    """Safe replay chart: same dark EMA candles + separate Floor (blue) & Ceiling (red) + Panic (white) + T1/T2 + full legend."""
    if len(df) < 30:
        return None
    if timeframe in ['5min', '15min', '1h']:
        chart_data = df[['open', 'high', 'low', 'close', 'volume']].tail(50).copy()
    else:
        chart_data = df[['open', 'high', 'low', 'close', 'volume']].tail(40).copy()
    chart_data.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    mc = mpf.make_marketcolors(up='#26a69a', down='#ef5350', edge='white', wick='white', volume='in', inherit=True)
    s = mpf.make_mpf_style(marketcolors=mc, gridstyle='--', y_on_right=False, facecolor='#1e1e1e',
                           figcolor='#1e1e1e', gridcolor='#444444')
    apds = []
    chart_len = len(chart_data)
    if not df['ema5'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema5'].tail(chart_len), color='#00ff00', width=2.0, label='EMA5'))
    if not df['ema13'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema13'].tail(chart_len), color='#ffd700', width=2.0, label='EMA13'))
    if not df['ema50'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema50'].tail(chart_len), color='#ff4444', width=2.0, label='EMA50'))
    if not df['ema200'].tail(chart_len).isna().all():
        apds.append(mpf.make_addplot(df['ema200'].tail(chart_len), color='#ff00ff', width=3.0, label='EMA200'))
    try:
        volume_all_nan = chart_data['Volume'].isna().all()
        fig, axes = mpf.plot(chart_data, type='candle', style=s, addplot=apds, volume=not volume_all_nan,
                             figsize=(10, 6), returnfig=True, title=f'{symbol} - {timeframe} - REPLAY', tight_layout=True)
        ax = axes[0]

        if setup.get('channel'):
            ch = setup['channel']
            ax.axhline(y=ch['floor'], color='#00aaff', linestyle='--', linewidth=1.7, alpha=0.9)
            ax.text(chart_data.index[0], ch['floor'], f" Floor ${ch['floor']:.2f}", fontsize=8, color='#00aaff', va='bottom')
            ax.axhline(y=ch['ceiling'], color='#ff4444', linestyle='--', linewidth=1.7, alpha=0.9)
            ax.text(chart_data.index[0], ch['ceiling'], f" Ceiling ${ch['ceiling']:.2f}", fontsize=8, color='#ff4444', va='top')

        if setup.get('panic'):
            ax.axhline(y=setup['panic']['price'], color='white', linestyle='-', linewidth=2.0, alpha=0.9)
            ax.text(chart_data.index[0], setup['panic']['price'], f" PANIC ${setup['panic']['price']:.2f}", fontsize=8, color='white', va='bottom')

        if setup.get('targets'):
            for t in setup['targets']:
                ax.axhline(y=t['price'], color=t.get('color', '#ff8800'), linestyle=':', linewidth=1.5, alpha=0.9)
                ax.text(chart_data.index[0], t['price'], f" {t['label']} ${t['price']:.2f}", fontsize=8, color=t.get('color', '#ff8800'), va='top')

        if setup.get('buy_point'):
            bp = setup['buy_point']
            try:
                ax.plot(bp['date'], bp['price'], marker='^', color='#00ff00', markersize=12, linestyle='None', zorder=10)
            except Exception:
                pass

        ax.tick_params(colors='white')
        ax.yaxis.label.set_color('white')
        ax.xaxis.label.set_color('white')
        ax.set_facecolor('#1e1e1e')

        handles = []
        labels = []
        if setup.get('channel'):
            handles.append(mlines.Line2D([], [], color='#00aaff', linestyle='--', linewidth=1.7))
            labels.append('Floor = Support / Buy zone (Blue dashed)')
            handles.append(mlines.Line2D([], [], color='#ff4444', linestyle='--', linewidth=1.7))
            labels.append('Ceiling = Resistance / Sell zone (Red dashed)')
        if setup.get('panic'):
            handles.append(mlines.Line2D([], [], color='white', linestyle='-', linewidth=2.0))
            labels.append('Panic Line = Exit if daily close below (White)')
        if setup.get('targets'):
            for t in setup['targets']:
                if t.get('label') == 'T1':
                    handles.append(mlines.Line2D([], [], color='#ff8800', linestyle=':', linewidth=1.5))
                    labels.append('T1 = Sell 1/3 (Orange dotted)')
                elif t.get('label') == 'T2':
                    handles.append(mlines.Line2D([], [], color='#ff4444', linestyle=':', linewidth=1.5))
                    labels.append('T2 = Sell 1/3 (Red dotted)')
        if setup.get('buy_point'):
            handles.append(mlines.Line2D([], [], color='#00ff00', marker='^', markersize=12, linestyle='None'))
            labels.append('BUY trigger candle (Green triangle)')

        handles.append(mlines.Line2D([], [], color='#00ff00', linewidth=2.0))
        labels.append('EMA5 (Green)')
        handles.append(mlines.Line2D([], [], color='#ffd700', linewidth=2.0))
        labels.append('EMA13 (Yellow)')
        handles.append(mlines.Line2D([], [], color='#ff4444', linewidth=2.0))
        labels.append('EMA50 (Red solid)')
        handles.append(mlines.Line2D([], [], color='#ff00ff', linewidth=3.0))
        labels.append('EMA200 (Purple)')

        ax.legend(handles, labels, loc='upper left', fontsize=7.2, facecolor='#333333',
                  edgecolor='white', labelcolor='white', framealpha=0.92, ncol=1)

        if not volume_all_nan and len(axes) > 2:
            axes[2].set_ylabel('Volume', color='white')
            axes[2].tick_params(colors='white')
            axes[2].yaxis.label.set_color('white')
            axes[2].set_facecolor('#1e1e1e')
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmpfile:
            fig.savefig(tmpfile.name, format='PNG', dpi=110, bbox_inches='tight', facecolor=s['facecolor'])
            tmpfile.flush()
            with open(tmpfile.name, 'rb') as f:
                img_data = f.read()
        os.unlink(tmpfile.name)
        plt.close(fig)
        return io.BytesIO(img_data)
    except Exception as e:
        print(f"Replay chart generation failed: {e}")
        try:
            plt.close('all')
        except Exception:
            pass
        return None

# ====================
# PEG RATIO
# ====================
async def get_peg_ratio(symbol):
    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        peg = None
        for field in ['pegRatio', 'pegRatio5yr', 'pegRatioTTM', 'trailingPEG']:
            val = info.get(field)
            if val and isinstance(val, (int, float)) and val > 0:
                peg = float(val)
                break
        if peg is None:
            pe = info.get('trailingPE')
            earnings_growth = info.get('earningsGrowth') or info.get('earningsQuarterlyGrowth') or info.get('earningsGrowth5y')
            if pe and earnings_growth and isinstance(earnings_growth, (int, float)) and earnings_growth != 0:
                peg = pe / (earnings_growth * 100)
                if peg <= 0:
                    peg = None
        if peg is None or peg <= 0:
            return None, None
        emoji = "🟢" if peg < 1.0 else "🟡" if peg < 2.0 else "🔴"
        return peg, f"{emoji} {peg:.2f}"
    except Exception as e:
        print(f"Error fetching PEG for {symbol}: {e}")
        return None, None

# ====================
# EMBED FORMATTING
# ====================
def format_embed(symbol, signals, timeframe, peg_str=None):
    if not signals:
        return discord.Embed(title=f"Error", description=f"No data for {symbol}", color=0xff0000)
    sym_type = "Crypto" if '/' in symbol else "Stock"
    rating, color = get_rating(signals)
    if signals.get('volume') and signals.get('volume_avg') and signals['volume_avg'] > 0:
        vol_ratio = signals['volume'] / signals['volume_avg']
        vol_status = "High" if vol_ratio > 1.5 else "Low" if vol_ratio < 0.5 else "Normal"
        vol_display = f"{vol_status} ({vol_ratio:.1f}x)"
    else:
        vol_display = "N/A (no volume data)"
    reasons = []
    if signals['ema5_cross_above_13']:
        reasons.append("EMA5 ↑ EMA13")
    if signals['ema13_cross_above_50']:
        reasons.append("EMA13 ↑ EMA50")
    if signals['ema5_cross_below_13']:
        reasons.append("EMA5 ↓ EMA13")
    if signals['ema13_cross_below_50']:
        reasons.append("EMA13 ↓ EMA50")
    if signals['oversold_triangle']:
        reasons.append("🔻 Oversold BB touch")
    if signals['overbought_triangle']:
        reasons.append("🔺 Overbought BB touch")
    if signals['rsi_oversold']:
        reasons.append("RSI Oversold")
    if signals['rsi_overbought']:
        reasons.append("RSI Overbought")
    if signals['price'] > signals['ema200'] and not pd.isna(signals['ema200']):
        reasons.append("Above 200 EMA")
    elif signals['price'] < signals['ema200'] and not pd.isna(signals['ema200']):
        reasons.append("Below 200 EMA")
    if not reasons:
        reasons.append("No significant signals")
    reason_str = " | ".join(reasons)
    if signals['overbought_triangle']:
        bb_status = "🔴 Overbought (touch)"
    elif signals['oversold_triangle']:
        bb_status = "🟢 Oversold (touch)"
    else:
        bb_status = "⚪ Normal"
    support = signals['support_20']
    resistance = signals['resistance_20']
    stop_loss = support
    target = resistance + (resistance - support)
    ema_items = [(signals['ema5'], '5', '🟢'), (signals['ema13'], '13', '🟡'),
                 (signals['ema50'], '50', '🔴'), (signals['ema200'], '200', '🟣')]
    valid_items = [(val, lbl, emoji) for val, lbl, emoji in ema_items if not pd.isna(val)]
    valid_items.sort(reverse=True)
    ema_lines = [f"{emoji} {lbl}: ${val:.2f}" for val, lbl, emoji in valid_items]
    ema_text = "\n".join(ema_lines) if valid_items else "N/A"
    web_url = get_tradingview_web_link(symbol)
    tv_field = f"📊 **View on TradingView:** [Click here]({web_url})"
    embed = discord.Embed(title=f"{rating}", description=f"**{symbol}** · ${signals['price']:.2f}", color=color)
    embed.add_field(name="RSI", value=f"{signals['rsi']:.1f}", inline=True)
    embed.add_field(name="Trend", value=signals['trend'], inline=True)
    embed.add_field(name="Volume", value=vol_display, inline=True)
    if peg_str and '/' not in symbol:
        embed.add_field(name="PEG Ratio", value=peg_str, inline=True)
    embed.add_field(name="EMAs (sorted)", value=ema_text, inline=False)
    embed.add_field(name="Bollinger Bands", value=bb_status, inline=True)
    embed.add_field(name="Reason", value=reason_str, inline=False)
    embed.add_field(name="Support", value=f"${support:.2f}", inline=True)
    embed.add_field(name="Resistance", value=f"${resistance:.2f}", inline=True)
    embed.add_field(name="Stop Loss", value=f"${stop_loss:.2f}", inline=True)
    embed.add_field(name="Target", value=f"${target:.2f}", inline=True)
    embed.add_field(name="📊 TradingView", value=tv_field, inline=False)
    embed.set_footer(text=f"{sym_type} · {timeframe}")
    return embed

# ====================
# COMBINED REPORT
# ====================
async def send_combined_symbol_report(ctx, symbol, symbol_signals):
    timeframe_priority = {'5min': 1, '15min': 2, '30min': 3, '1h': 4, '4h': 5, 'daily': 6, 'weekly': 7}
    best_tf, best_score = None, -float('inf')
    for tf, data in symbol_signals.items():
        strength = abs(data['signals']['net_score'])
        if strength > best_score or (strength == best_score and timeframe_priority.get(tf, 99) < timeframe_priority.get(best_tf, 99)):
            best_score, best_tf = strength, tf
    if not best_tf:
        return
    best_data = symbol_signals[best_tf]
    df, signals = best_data['df'], best_data['signals']
    peg_str = None
    if '/' not in symbol:
        _, peg_str = await get_peg_ratio(symbol)
    main_embed = format_embed(symbol, signals, best_tf, peg_str=peg_str)
    try:
        chart_buffer = generate_chart_image(df, symbol, best_tf)
        if chart_buffer:
            file = discord.File(chart_buffer, filename='chart.png')
            main_embed.set_image(url='attachment://chart.png')
            main_embed.description = f"**{symbol}** · ${signals['price']:.2f} · ⭐ **Primary: {best_tf}**"
            await ctx.send(embed=main_embed, file=file)
        else:
            await ctx.send(embed=main_embed)
    except Exception as e:
        print(f"Chart generation failed: {e}")
        await ctx.send(embed=main_embed)
    await send_symbol_timeframe_summary(ctx, symbol, symbol_signals)

async def send_symbol_timeframe_summary(ctx, symbol, symbol_signals):
    timeframe_order = {'5min': 1, '15min': 2, '30min': 3, '1h': 4, '4h': 5, 'daily': 6, 'weekly': 7}
    sorted_timeframes = sorted(symbol_signals.keys(), key=lambda x: timeframe_order.get(x, 99))
    bullish_count = sum(1 for data in symbol_signals.values() if data['signals']['net_score'] > 0)
    bearish_count = sum(1 for data in symbol_signals.values() if data['signals']['net_score'] < 0)
    total = len(symbol_signals)
    summary_lines = []
    for tf in sorted_timeframes:
        net = symbol_signals[tf]['signals']['net_score']
        if net >= 2:
            emoji, signal_text = "🟢", "STRONG BUY"
        elif net == 1:
            emoji, signal_text = "🟢", "BUY"
        elif net == 0:
            emoji, signal_text = "⚪", "NEUTRAL"
        elif net == -1:
            emoji, signal_text = "🔴", "SELL"
        else:
            emoji, signal_text = "🔴", "STRONG SELL"
        summary_lines.append(f"{emoji} {tf}: {signal_text} (Score: {net})")
    embed = discord.Embed(title=f"📊 MULTI-TIMEFRAME SUMMARY: {symbol}", description="\n".join(summary_lines), color=0x3498db)
    if bullish_count == total:
        recommendation = "🎯 **RECOMMENDATION: STRONG BUY - All timeframes aligned!**"
    elif bearish_count == total:
        recommendation = "🎯 **RECOMMENDATION: STRONG SELL - All timeframes aligned!**"
    elif bullish_count >= total * 0.6:
        recommendation = "🎯 **RECOMMENDATION: CAUTIOUS BUY - Most timeframes bullish**"
    elif bearish_count >= total * 0.6:
        recommendation = "🎯 **RECOMMENDATION: CAUTIOUS SELL - Most timeframes bearish**"
    else:
        recommendation = "🎯 **RECOMMENDATION: NEUTRAL - Mixed signals**"
    embed.add_field(name="", value=recommendation, inline=False)
    await ctx.send(embed=embed)

# ====================
# OPTIONS FLOW
# ====================
async def get_stock_price(symbol):
    try:
        stock = yf.Ticker(symbol)
        data = stock.history(period="1d")
        return float(data['Close'].iloc[-1]) if not data.empty else None
    except Exception:
        return None

def get_key_expirations(ticker):
    try:
        stock = yf.Ticker(ticker)
        expirations = stock.options
        if not expirations:
            return []
        today = datetime.now().date()
        exp_dates = [datetime.strptime(e, '%Y-%m-%d').date() for e in expirations]
        key_exps = []
        for exp_date, exp_str in zip(exp_dates, expirations):
            dte = (exp_date - today).days
            if 0 <= dte <= 7:
                key_exps.append((exp_str, dte, "🔥 WEEKLY (0-7 DTE)"))
                break
        for exp_date, exp_str in zip(exp_dates, expirations):
            dte = (exp_date - today).days
            if 8 <= dte <= 21:
                key_exps.append((exp_str, dte, "💎 MONTHLY (8-21 DTE)"))
                break
        best_exp, best_dte, min_diff = None, None, float('inf')
        for exp_date, exp_str in zip(exp_dates, expirations):
            dte = (exp_date - today).days
            diff = abs(dte - 38)
            if diff < min_diff:
                min_diff, best_exp, best_dte = diff, exp_str, dte
        if best_exp and best_dte:
            key_exps.append((best_exp, best_dte, "🛡️ PRIMARY (30-45 DTE)"))
        return key_exps
    except Exception as e:
        print(f"Error getting key expirations: {e}")
        return []

def format_premium(volume, last_price):
    try:
        premium = volume * 100 * last_price
        if premium >= 1000000:
            return f"${premium/1000000:.1f}M"
        elif premium >= 1000:
            return f"${premium/1000:.0f}K"
        else:
            return f"${premium:.0f}"
    except:
        return "N/A"

def get_whale_emoji(premium):
    if premium >= 1_000_000:
        return "🐋🐋"
    elif premium >= 100_000:
        return "🐋"
    elif premium >= 10_000:
        return "🐬"
    else:
        return "🐟"

def analyze_expiration(opt_chain, current_price, dte, min_volume=5):
    if opt_chain.calls.empty and opt_chain.puts.empty:
        return []
    calls, puts = opt_chain.calls.copy(), opt_chain.puts.copy()
    if not calls.empty:
        calls['type'] = 'CALL'
    if not puts.empty:
        puts['type'] = 'PUT'
    all_options = pd.concat([calls, puts], ignore_index=True)
    analyzed = []
    for _, opt in all_options.iterrows():
        try:
            volume = opt.get('volume', 0)
            oi = opt.get('openInterest', 0)
            strike = opt.get('strike', 0)
            last = opt.get('lastPrice', 0)
            opt_type = opt.get('type', 'CALL')
            if pd.isna(volume) or pd.isna(oi) or volume < min_volume or oi == 0:
                continue
            vol_oi_ratio = volume / oi
            premium = volume * 100 * last
            distance_pct = abs(strike - current_price) / current_price * 100
            analyzed.append({'strike': strike, 'type': opt_type, 'volume': int(volume), 'oi': int(oi),
                             'vol_oi_ratio': vol_oi_ratio, 'last': last, 'premium': format_premium(volume, last),
                             'raw_premium': premium, 'distance_pct': distance_pct, 'dte': dte})
        except:
            continue
    return analyzed

def add_field_safe(embed, name, value, inline=False):
    if len(value) <= 1024:
        embed.add_field(name=name, value=value, inline=inline)
    else:
        chunks = [value[i:i+1024] for i in range(0, len(value), 1024)]
        for i, chunk in enumerate(chunks):
            suffix = f" (cont.)" if i > 0 else ""
            embed.add_field(name=f"{name}{suffix}", value=chunk, inline=inline)

@bot.command(name='flow')
async def options_flow(ctx, ticker: str):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        await ctx.send(f"🔍 Analyzing options flow for **{ticker.upper()}**...")
        current_price = await get_stock_price(ticker.upper())
        if not current_price:
            await ctx.send(f"❌ Could not fetch current price for {ticker.upper()}")
            return
        key_exps = get_key_expirations(ticker.upper())
        if not key_exps:
            await ctx.send(f"❌ No options expirations found for {ticker.upper()}")
            return
        stock = yf.Ticker(ticker.upper())
        embed = discord.Embed(title=f"🔍 OPTIONS FLOW: {ticker.upper()}", description=f"Current Price: **${current_price:.2f}**", color=0x00ff00)
        high_prob_options, lottery_options = [], []
        for exp_str, dte, label in key_exps:
            opt_chain = stock.option_chain(exp_str)
            analyzed = analyze_expiration(opt_chain, current_price, dte)
            analyzed.sort(key=lambda x: x['vol_oi_ratio'], reverse=True)
            significant = [opt for opt in analyzed if opt['volume'] >= 5 and opt['oi'] > 0][:10]
            for opt in significant:
                if 30 <= dte <= 45 and opt['distance_pct'] <= 20:
                    high_prob_options.append((label, exp_str, dte, opt))
                else:
                    lottery_options.append((label, exp_str, dte, opt))
        hp_text = ""
        for label, exp_str, dte, opt in high_prob_options[:6]:
            strike, whale = f"${opt['strike']:.2f}", get_whale_emoji(opt['raw_premium'])
            distance, prob_est = f"{opt['distance_pct']:.1f}% away", "High" if opt['distance_pct'] < 10 else "Moderate"
            hp_text += f"**{strike} {opt['type']}** ({label})\n   • Vol: {opt['volume']} ({opt['vol_oi_ratio']:.1f}x)  Premium: {opt['premium']} {whale}\n   • DTE: {dte}  Distance: {distance} – Prob: {prob_est}\n\n"
        if hp_text:
            add_field_safe(embed, "📈 HIGH PROBABILITY SETUPS (30-45 DTE, Near Money)", hp_text, inline=False)
        lt_text = ""
        for label, exp_str, dte, opt in lottery_options[:10]:
            strike, whale = f"${opt['strike']:.2f}", get_whale_emoji(opt['raw_premium'])
            lt_text += f"**{strike} {opt['type']}** ({label})\n   • Vol: {opt['volume']} ({opt['vol_oi_ratio']:.1f}x)  Premium: {opt['premium']} {whale}\n   • DTE: {dte}\n\n"
        if lt_text:
            add_field_safe(embed, "🎰 LOTTERY / OTHER ACTIVITY", lt_text, inline=False)
        if not high_prob_options and not lottery_options:
            await ctx.send("ℹ️ No significant options activity found for this ticker.")
            return
        explanation = """
📊 **WHALE RATINGS:**
• 🐋🐋 = >$1M premium (massive institutional)
• 🐋 = $100K–$1M (strong interest)
• 🐬 = $10K–$100K (notable)
• 🐟 = <$10K (small)

💡 **TIP:** Focus on **High Probability Setups** (30-45 DTE, within 20% of money) for consistent wins.
        """
        embed.add_field(name="", value=explanation, inline=False)
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error analyzing options: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

@bot.command(name='scanflow')
async def scan_options_flow(ctx):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        watchlist = await load_watchlist()
        symbols = watchlist['stocks']
        if not symbols:
            await ctx.send("No stocks in watchlist to scan.")
            return
        await ctx.send(f"🔍 **SCANNING {len(symbols)} SYMBOLS FOR UNUSUAL OPTIONS ACTIVITY**")
        await ctx.send(f"⏱️ Checking weekly (0‑7 DTE) and primary (30‑45 DTE) expirations...\n")
        all_unusual = []
        for symbol in symbols:
            if await check_cancel(ctx):
                break
            try:
                current_price = await get_stock_price(symbol)
                if not current_price:
                    continue
                stock = yf.Ticker(symbol)
                key_exps = get_key_expirations(symbol)
                for exp_str, dte, label in key_exps:
                    if "WEEKLY" in label or "PRIMARY" in label:
                        opt_chain = stock.option_chain(exp_str)
                        calls = opt_chain.calls
                        if calls.empty:
                            continue
                        for _, opt in calls.iterrows():
                            try:
                                volume = opt.get('volume', 0)
                                oi = opt.get('openInterest', 0)
                                strike = opt.get('strike', 0)
                                last = opt.get('lastPrice', 0)
                                if pd.isna(volume) or pd.isna(oi):
                                    continue
                                if oi > 0 and volume > 0:
                                    vol_oi_ratio = volume / oi
                                    if vol_oi_ratio >= 1.5 and volume >= 10:
                                        distance_pct = abs(strike - current_price) / current_price * 100
                                        if distance_pct <= 20:
                                            premium = volume * 100 * last
                                            all_unusual.append({'symbol': symbol, 'strike': strike, 'expiration': exp_str,
                                                                'dte': dte, 'volume': int(volume), 'oi': int(oi),
                                                                'ratio': vol_oi_ratio, 'price': current_price,
                                                                'premium': format_premium(volume, last), 'raw_premium': premium,
                                                                'distance': distance_pct, 'label': label})
                            except:
                                continue
                await asyncio.sleep(2)
            except Exception as e:
                print(f"Error scanning {symbol}: {e}")
                continue
        high_prob = [opt for opt in all_unusual if 30 <= opt['dte'] <= 45 and opt['distance'] <= 20]
        lottery = [opt for opt in all_unusual if opt not in high_prob]
        high_prob.sort(key=lambda x: x['raw_premium'], reverse=True)
        lottery.sort(key=lambda x: x['raw_premium'], reverse=True)
        if not all_unusual:
            await ctx.send("📭 No unusual options activity detected in your watchlist.")
            return
        embed = discord.Embed(title="🔥 UNUSUAL OPTIONS ACTIVITY SUMMARY",
                              description=f"Found {len(all_unusual)} unusual setups across your watchlist", color=0x00ff00)
        hp_text = ""
        for opt in high_prob[:8]:
            whale = get_whale_emoji(opt['raw_premium'])
            hp_text += f"**{opt['symbol']} ${opt['strike']:.2f} CALL** ({opt['label']})\n   • Vol: {opt['volume']} ({opt['ratio']:.1f}x)  Premium: {opt['premium']} {whale}\n   • DTE: {opt['dte']}  Distance: {opt['distance']:.1f}%\n\n"
        if hp_text:
            add_field_safe(embed, "📈 HIGH PROBABILITY SETUPS (30-45 DTE, Near Money)", hp_text, inline=False)
        lt_text = ""
        for opt in lottery[:12]:
            whale = get_whale_emoji(opt['raw_premium'])
            lt_text += f"**{opt['symbol']} ${opt['strike']:.2f} CALL** ({opt['label']})\n   • Vol: {opt['volume']} ({opt['ratio']:.1f}x)  Premium: {opt['premium']} {whale}\n   • DTE: {opt['dte']}\n\n"
        if lt_text:
            add_field_safe(embed, "🎰 LOTTERY / OTHER ACTIVITY", lt_text, inline=False)
        explanation = """
📊 **WHALE RATINGS:**
• 🐋🐋 = >$1M premium (massive institutional)
• 🐋 = $100K–$1M (strong interest)
• 🐬 = $10K–$100K (notable)
• 🐟 = <$10K (small)

💡 **TIP:** Focus on **High Probability Setups** (30-45 DTE, within 20% of money) for consistent wins.
        """
        embed.add_field(name="", value=explanation, inline=False)
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error scanning options flow: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# MARKET STRUCTURE
# ====================
def find_swings(df, window=5):
    if len(df) < window * 2 + 1:
        return [], []
    highs, lows = df['high'].values, df['low'].values
    idx = df.index
    swing_highs, swing_lows = [], []
    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i-window:i+window+1]):
            swing_highs.append((idx[i], highs[i]))
        if lows[i] == min(lows[i-window:i+window+1]):
            swing_lows.append((idx[i], lows[i]))
    return swing_highs, swing_lows

def analyze_structure(df, window=5):
    if len(df) < 50:
        return {'trend': 'insufficient data', 'last_event': None, 'last_event_direction': None,
                'bos_events': [], 'choch_events': [], 'description': 'Not enough data.', 'event_points': None}
    highs, lows = find_swings(df, window)
    current_price = df['close'].iloc[-1]
    price_40_ago = df['close'].iloc[-40] if len(df) >= 40 else df['close'].iloc[0]
    pct_change = (current_price - price_40_ago) / price_40_ago * 100
    if pct_change > 3:
        trend = 'uptrend'
    elif pct_change < -3:
        trend = 'downtrend'
    else:
        if len(highs) >= 2 and highs[-1][1] > highs[-2][1]:
            trend = 'uptrend'
        elif len(lows) >= 2 and lows[-1][1] < lows[-2][1]:
            trend = 'downtrend'
        else:
            trend = 'sideways'
    bos_events, choch_events = [], []
    for i in range(1, min(len(highs), 10)):
        if highs[i][1] > highs[i-1][1]:
            bos_events.append({'type': 'BOS', 'direction': 'up', 'price': highs[i][1], 'date': highs[i][0], 'index': i})
    for i in range(1, min(len(lows), 10)):
        if lows[i][1] < lows[i-1][1]:
            bos_events.append({'type': 'BOS', 'direction': 'down', 'price': lows[i][1], 'date': lows[i][0], 'index': i})
    if len(highs) >= 3 and len(lows) >= 3:
        for i in range(2, min(len(lows), 10)):
            if lows[i][1] < lows[i-1][1]:
                choch_events.append({'type': 'CHoCH', 'direction': 'down', 'price': lows[i][1], 'date': lows[i][0], 'index': i})
        for i in range(2, min(len(highs), 10)):
            if highs[i][1] > highs[i-1][1]:
                choch_events.append({'type': 'CHoCH', 'direction': 'up', 'price': highs[i][1], 'date': highs[i][0], 'index': i})
    bos_events = bos_events[-3:] if len(bos_events) > 3 else bos_events
    choch_events = choch_events[-3:] if len(choch_events) > 3 else choch_events
    all_events = bos_events + choch_events
    all_events.sort(key=lambda x: x['date'], reverse=True)
    last_event = all_events[0] if all_events else None
    last_event_type = last_event['type'] if last_event else None
    last_event_direction = last_event['direction'] if last_event else None
    description = f"Trend: {trend}. "
    if last_event_type == 'BOS':
        description += f"Last event: BOS {'↑' if last_event_direction == 'up' else '↓'} (trend continuing)."
    elif last_event_type == 'CHoCH':
        description += f"Last event: CHoCH {'↑' if last_event_direction == 'up' else '↓'} (trend reversing)."
    else:
        description += "No clear BOS or CHoCH events detected."
    return {'trend': trend, 'last_event': last_event_type, 'last_event_direction': last_event_direction,
            'bos_events': bos_events, 'choch_events': choch_events, 'description': description, 'event_points': None}

def generate_structure_chart(df, symbol, structure):
    if len(df) < 50:
        return None
    chart_data = df[['open', 'high', 'low', 'close']].tail(100).copy()
    chart_data.columns = ['Open', 'High', 'Low', 'Close']
    swing_highs, swing_lows = find_swings(df)
    fig, ax = plt.subplots(figsize=(14, 8), facecolor='#1e1e1e')
    ax.set_facecolor('#1e1e1e')
    ax.grid(True, color='#444444', linestyle='--', alpha=0.5)
    dates = chart_data.index
    width = 0.6 * (dates[1] - dates[0]).total_seconds() / (24*3600)
    for idx, row in chart_data.iterrows():
        color = '#26a69a' if row['Close'] >= row['Open'] else '#ef5350'
        ax.bar(idx, row['High'] - row['Low'], bottom=row['Low'], width=width, color=color, alpha=0.5)
        ax.bar(idx, row['Close'] - row['Open'], bottom=row['Open'], width=width, color=color, alpha=1.0)
    for idx, price in swing_highs:
        if idx in chart_data.index:
            ax.plot(idx, price, '^', color='lime', markersize=10, zorder=5, linewidth=2)
    for idx, price in swing_lows:
        if idx in chart_data.index:
            ax.plot(idx, price, 'v', color='red', markersize=10, zorder=5, linewidth=2)
    if structure.get('bos_events'):
        for bos in structure['bos_events'][-3:]:
            if bos['date'] in chart_data.index:
                line_color = '#00aaff' if bos['direction'] == 'up' else '#ff8800'
                ax.axhline(y=bos['price'], color=line_color, linestyle='--', linewidth=1.5, alpha=0.7)
                ax.text(bos['date'], bos['price'], f"BOS {bos['direction'].upper()}", fontsize=8, color=line_color,
                        ha='left', va='bottom', bbox=dict(facecolor='#1e1e1e', alpha=0.7, pad=1))
    if structure.get('choch_events'):
        for choch in structure['choch_events'][-3:]:
            if choch['date'] in chart_data.index:
                line_color = '#ff00ff' if choch['direction'] == 'up' else '#ff4444'
                ax.axhline(y=choch['price'], color=line_color, linestyle='--', linewidth=2, alpha=0.8)
                ax.text(choch['date'], choch['price'], f"CHoCH {choch['direction'].upper()}", fontsize=9, color=line_color,
                        ha='left', va='top', weight='bold', bbox=dict(facecolor='#1e1e1e', alpha=0.8, pad=2))
    all_events = (structure.get('bos_events', []) + structure.get('choch_events', []))
    all_events.sort(key=lambda x: x['date'], reverse=True)
    if all_events:
        last = all_events[0]
        if last['date'] in chart_data.index:
            ax.axhline(y=last['price'], color='white', linestyle='-', linewidth=3, alpha=0.9)
            ax.text(last['date'], last['price'], f"★ MOST RECENT: {last['type']} {last['direction'].upper()}",
                    fontsize=10, color='yellow', ha='left', va='bottom', weight='bold',
                    bbox=dict(facecolor='#1e1e1e', alpha=0.9, pad=3))
    legend_elements = [
        plt.Line2D([0], [0], marker='^', color='w', label='Swing High', markerfacecolor='lime', markersize=8),
        plt.Line2D([0], [0], marker='v', color='w', label='Swing Low', markerfacecolor='red', markersize=8),
        plt.Line2D([0], [0], color='#00aaff', linestyle='--', linewidth=2, label='BOS Up'),
        plt.Line2D([0], [0], color='#ff8800', linestyle='--', linewidth=2, label='BOS Down'),
        plt.Line2D([0], [0], color='#ff00ff', linestyle='--', linewidth=2, label='CHoCH Up'),
        plt.Line2D([0], [0], color='#ff4444', linestyle='--', linewidth=2, label='CHoCH Down'),
        plt.Line2D([0], [0], color='white', linestyle='-', linewidth=3, label='Most Recent Event'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9, facecolor='#333333',
              edgecolor='white', labelcolor='white', framealpha=0.8)
    ax.set_title(f'{symbol} Market Structure - BOS (blue/orange) & CHoCH (purple/red)', color='white', fontsize=14)
    ax.set_xlabel('Date', color='white')
    ax.set_ylabel('Price', color='white')
    ax.tick_params(colors='white')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmpfile:
        plt.savefig(tmpfile.name, format='png', dpi=120, facecolor='#1e1e1e', bbox_inches='tight')
        tmpfile.flush()
        with open(tmpfile.name, 'rb') as f:
            img_data = f.read()
    os.unlink(tmpfile.name)
    plt.close(fig)
    return io.BytesIO(img_data)

# ====================
# STRUCTURE COMMAND
# ====================
@bot.command(name='structure')
async def market_structure(ctx, ticker: str, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        now = datetime.now()
        last = last_command_time.get(ctx.author.id)
        if last and (now - last) < timedelta(seconds=5):
            return
        last_command_time[ctx.author.id] = now
        if ticker.lower() == 'all':
            watchlist = await load_watchlist()
            symbols = watchlist['stocks']
            if not symbols:
                await ctx.send("No stocks in watchlist to scan.")
                return
            if timeframe.lower() == '4hr':
                timeframe = '4h'
            valid_timeframes = ['1h', '4h', 'daily', 'weekly']
            if timeframe not in valid_timeframes:
                await ctx.send(f"Invalid timeframe. Use: {', '.join(valid_timeframes)}")
                return
            await ctx.send(f"🔍 Scanning {len(symbols)} stocks for structure changes on {timeframe}...")
            bos_up, choch_up, bos_down, choch_down = [], [], [], []
            for sym in symbols:
                if await check_cancel(ctx):
                    break
                try:
                    df = await fetch_ohlcv(sym, timeframe)
                    if df is None or len(df) < 50:
                        continue
                    structure = analyze_structure(df)
                    current_price = df['close'].iloc[-1]
                    desc = structure['description'][:100]
                    if structure['last_event'] == 'BOS':
                        if structure['last_event_direction'] == 'up':
                            bos_up.append(f"{sym} (${current_price:.2f}) – {desc}")
                        else:
                            bos_down.append(f"{sym} (${current_price:.2f}) – {desc}")
                    elif structure['last_event'] == 'CHoCH':
                        if structure['last_event_direction'] == 'up':
                            choch_up.append(f"{sym} (${current_price:.2f}) – {desc}")
                        else:
                            choch_down.append(f"{sym} (${current_price:.2f}) – {desc}")
                except Exception as e:
                    print(f"Error scanning {sym}: {e}")
                await asyncio.sleep(0.5)
            embed = discord.Embed(title=f"📊 Market Structure Scan – {timeframe.upper()}", color=0x3498db, timestamp=datetime.now())
            if bos_up:
                embed.add_field(name="🟢 BOS UP (uptrend continuing – HOLD/ADD)", value="\n".join(bos_up[:5]), inline=False)
            if choch_up:
                embed.add_field(name="🟠 CHoCH UP (reversal to uptrend – BUY CALLS)", value="\n".join(choch_up[:5]), inline=False)
            if bos_down:
                embed.add_field(name="🔴 BOS DOWN (downtrend continuing – BUY PUTS)", value="\n".join(bos_down[:5]), inline=False)
            if choch_down:
                embed.add_field(name="🟣 CHoCH DOWN (reversal to downtrend – SELL CALLS / BUY PUTS)", value="\n".join(choch_down[:5]), inline=False)
            if not (bos_up or choch_up or bos_down or choch_down):
                embed.description = "No clear BOS or CHoCH events found."
            await ctx.send(embed=embed)
            return
        symbol = normalize_symbol(ticker)
        if timeframe.lower() == '4hr':
            timeframe = '4h'
        valid_timeframes = ['1h', '4h', 'daily', 'weekly']
        if timeframe not in valid_timeframes:
            await ctx.send(f"Invalid timeframe. Use: {', '.join(valid_timeframes)}")
            return
        await ctx.send(f"🔍 Analyzing market structure for **{symbol}** ({timeframe})...")
        df = await fetch_ohlcv(symbol, timeframe)
        if df is None or df.empty:
            await ctx.send(f"Could not fetch data for {symbol}.")
            return
        structure = analyze_structure(df)
        current_price = df['close'].iloc[-1]
        if structure['last_event'] == 'CHoCH' and structure['last_event_direction'] == 'up':
            action, action_color = "✅ BUY CALLS – Reversal to uptrend detected", 0x00ff00
        elif structure['last_event'] == 'CHoCH' and structure['last_event_direction'] == 'down':
            action, action_color = "🔴 SELL CALLS / BUY PUTS – Reversal to downtrend detected", 0xff0000
        elif structure['last_event'] == 'BOS' and structure['last_event_direction'] == 'up':
            action, action_color = "📈 HOLD/ADD CALLS – Uptrend continuing", 0x00cc00
        elif structure['last_event'] == 'BOS' and structure['last_event_direction'] == 'down':
            action, action_color = "📉 BUY PUTS – Downtrend continuing", 0xcc0000
        else:
            action, action_color = "⏸️ WAIT – No clear signal", 0xffff00
        embed = discord.Embed(title=f"📈 Market Structure: {symbol} ({timeframe.upper()})",
                              description=f"Current Price: **${current_price:.2f}**\n\n**{action}**", color=action_color)
        embed.add_field(name="Trend", value=structure['trend'].capitalize(), inline=True)
        if structure['last_event']:
            emoji = "🟢" if structure['last_event'] == 'BOS' else "🟠"
            direction = "🔼" if structure['last_event_direction'] == 'up' else "🔽"
            embed.add_field(name="📌 Most Recent Event", value=f"{emoji} {structure['last_event']} {direction}", inline=True)
        if structure['bos_events']:
            bos_text = ""
            for i, bos in enumerate(reversed(structure['bos_events'][-3:]), 1):
                date_str = bos['date'].strftime('%m/%d %H:%M') if hasattr(bos['date'], 'strftime') else str(bos['date'])[:16]
                arrow = "🔼" if bos['direction'] == 'up' else "🔽"
                bos_text += f"{i}. {arrow} BOS {bos['direction'].upper()} at ${bos['price']:.2f} ({date_str})\n"
            embed.add_field(name="📊 Recent BOS (Break of Structure)", value=bos_text, inline=False)
        if structure['choch_events']:
            choch_text = ""
            for i, choch in enumerate(reversed(structure['choch_events'][-3:]), 1):
                date_str = choch['date'].strftime('%m/%d %H:%M') if hasattr(choch['date'], 'strftime') else str(choch['date'])[:16]
                arrow = "🔼" if choch['direction'] == 'up' else "🔽"
                choch_text += f"{i}. {arrow} CHoCH {choch['direction'].upper()} at ${choch['price']:.2f} ({date_str})\n"
            embed.add_field(name="🔄 Recent CHoCH (Change of Character)", value=choch_text, inline=False)
        embed.add_field(name="📖 Analysis", value=structure['description'], inline=False)
        embed.add_field(name="💡 What this means",
                        value="**BOS (Break of Structure)**: Trend continues.\n**CHoCH (Change of Character)**: Trend reverses.\n• BOS up + uptrend = HOLD/ADD CALLS\n• BOS down + downtrend = BUY PUTS\n• CHoCH up + downtrend = BUY CALLS\n• CHoCH down + uptrend = SELL CALLS / BUY PUTS", inline=False)
        web_url = get_tradingview_web_link(symbol)
        embed.add_field(name="📊 TradingView", value=f"[Click here for charts]({web_url})", inline=False)
        chart_buffer = generate_structure_chart(df, symbol, structure)
        if chart_buffer:
            file = discord.File(chart_buffer, filename='structure_chart.png')
            embed.set_image(url='attachment://structure_chart.png')
            await ctx.send(embed=embed, file=file)
        else:
            await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# STRENGTH COMMAND (WITH CHART)
# ====================
@bot.command(name='strength')
async def trend_strength(ctx, ticker: str, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        symbol = normalize_symbol(ticker)
        valid_tfs = ['1h', '4h', 'daily']
        if timeframe not in valid_tfs:
            await ctx.send(f"Invalid timeframe. Use: 1h, 4h, daily")
            return
        await ctx.send(f"📊 Analyzing trend strength for **{symbol}** on {timeframe}...")
        df = await fetch_ohlcv(symbol, timeframe)
        if df is None or df.empty:
            await ctx.send(f"Could not fetch data for {symbol}")
            return
        df = calculate_indicators(df)
        current_price = df['close'].iloc[-1]
        rsi = df['rsi'].iloc[-1]
        adx = ta.trend.adx(df['high'], df['low'], df['close'], window=14).iloc[-1]
        avg_volume = df['volume'].tail(20).mean()
        current_volume = df['volume'].iloc[-1]
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
        ema13, ema50, ema200 = df['ema13'].iloc[-1], df['ema50'].iloc[-1], df['ema200'].iloc[-1]
        price_above_ema13, price_above_ema50, price_above_ema200 = current_price > ema13, current_price > ema50, current_price > ema200
        price_last_5, rsi_last_5 = df['close'].tail(5).values, df['rsi'].tail(5).values
        bearish_divergence = bullish_divergence = False
        if len(price_last_5) >= 2 and len(rsi_last_5) >= 2:
            if price_last_5[-1] > price_last_5[-2] and rsi_last_5[-1] < rsi_last_5[-2]:
                bearish_divergence = True
            if price_last_5[-1] < price_last_5[-2] and rsi_last_5[-1] > rsi_last_5[-2]:
                bullish_divergence = True
        trend_strength_msg = f"🟢 STRONG (ADX: {adx:.1f})" if adx > 25 else f"🟡 MODERATE (ADX: {adx:.1f})" if adx > 20 else f"🔴 WEAK / RANGING (ADX: {adx:.1f})"
        rsi_status = "🔴 OVERBOUGHT (sell signal possible)" if rsi > 70 else "🟢 OVERSOLD (buy signal possible)" if rsi < 30 else f"⚪ NEUTRAL ({rsi:.1f})"
        volume_status = f"🔊 HIGH volume ({volume_ratio:.1f}x average)" if volume_ratio > 1.5 else f"🔇 LOW volume ({volume_ratio:.1f}x average)" if volume_ratio < 0.5 else f"📊 NORMAL volume ({volume_ratio:.1f}x average)"
        embed = discord.Embed(title=f"📊 Trend Strength: {symbol} ({timeframe.upper()})", description=f"Current Price: **${current_price:.2f}**", color=0x3498db, timestamp=datetime.now())
        embed.add_field(name="📈 ADX (Trend Strength)", value=trend_strength_msg, inline=True)
        embed.add_field(name="📉 RSI (Momentum)", value=rsi_status, inline=True)
        embed.add_field(name="🔊 Volume", value=volume_status, inline=True)
        embed.add_field(name="📊 Price vs EMA13", value="🟢 Above" if price_above_ema13 else "🔴 Below", inline=True)
        embed.add_field(name="📊 Price vs EMA50", value="🟢 Above" if price_above_ema50 else "🔴 Below", inline=True)
        embed.add_field(name="📊 Price vs EMA200", value="🟢 Above" if price_above_ema200 else "🔴 Below", inline=True)
        if bearish_divergence:
            embed.add_field(name="⚠️ Bearish Divergence", value="Price making higher highs but RSI making lower highs – potential reversal DOWN", inline=False)
        if bullish_divergence:
            embed.add_field(name="✅ Bullish Divergence", value="Price making lower lows but RSI making higher lows – potential reversal UP", inline=False)
        embed.add_field(name="💡 Trading Advice",
                        value="• **ADX > 25** = Strong trend (trade with trend)\n• **ADX < 20** = Weak trend (avoid, wait for breakout)\n• **RSI > 70** = Overbought (consider taking profits)\n• **RSI < 30** = Oversold (look for buying opportunities)\n• **Divergence** = Early reversal warning\nUse `!structure` for exact BOS/CHoCH signals.", inline=False)
        embed.set_footer(text="ADX > 25 = strong trend • RSI extremes = caution")

        chart_buffer = None
        try:
            chart_buffer = await asyncio.wait_for(
                asyncio.to_thread(generate_chart_image, df, symbol, timeframe),
                timeout=15
            )
        except Exception as e:
            print(f"!strength chart failed: {e}")

        if chart_buffer:
            file = discord.File(chart_buffer, filename='strength_chart.png')
            embed.set_image(url='attachment://strength_chart.png')
            await ctx.send(embed=embed, file=file)
        else:
            await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# UPCOMING
# ====================
@bot.command(name='upcoming')
async def upcoming_events(ctx, ticker: str):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        now = datetime.now()
        last = last_command_time.get(ctx.author.id)
        if last and (now - last) < timedelta(seconds=5):
            return
        last_command_time[ctx.author.id] = now
        symbol = ticker.upper()
        if '/' in symbol:
            await ctx.send("Upcoming events are only available for stocks (crypto has no earnings/dividends).")
            return
        await ctx.send(f"🔍 Fetching upcoming events for **{symbol}**...")
        stock = yf.Ticker(symbol)
        earnings_list = []
        try:
            earnings_dates = stock.earnings_dates
            if earnings_dates is not None and not earnings_dates.empty:
                today = datetime.now().date()
                for date, row in earnings_dates.iterrows():
                    e_date = date.date() if hasattr(date, 'date') else datetime.strptime(str(date), '%Y-%m-%d').date()
                    if e_date >= today:
                        eps_est = row.get('epsEstimated') if 'epsEstimated' in row else row.get('epsEstimate')
                        eps_est = 'N/A' if eps_est is None or pd.isna(eps_est) else f"{eps_est:.2f}"
                        exp_move = "N/A"
                        try:
                            expirations = stock.options
                            if expirations:
                                target_exp = None
                                for exp in expirations:
                                    exp_dt = datetime.strptime(exp, '%Y-%m-%d').date()
                                    if exp_dt >= e_date:
                                        target_exp = exp
                                        break
                                if target_exp:
                                    opt_chain = stock.option_chain(target_exp)
                                    calls, puts = opt_chain.calls, opt_chain.puts
                                    current_price = stock.history(period="1d")['Close'].iloc[-1]
                                    if not calls.empty and not puts.empty:
                                        calls['diff'] = abs(calls['strike'] - current_price)
                                        puts['diff'] = abs(puts['strike'] - current_price)
                                        atm_call = calls.loc[calls['diff'].idxmin()]
                                        atm_put = puts.loc[puts['diff'].idxmin()]
                                        call_price = (atm_call['bid'] + atm_call['ask']) / 2 if atm_call['bid'] > 0 and atm_call['ask'] > 0 else atm_call['lastPrice']
                                        put_price = (atm_put['bid'] + atm_put['ask']) / 2 if atm_put['bid'] > 0 and atm_put['ask'] > 0 else atm_put['lastPrice']
                                        straddle = call_price + put_price
                                        exp_move = f"{(straddle / current_price * 100):.1f}%"
                        except:
                            pass
                        earnings_list.append({'date': e_date.strftime('%Y-%m-%d'), 'eps_est': eps_est, 'expected_move': exp_move})
        except Exception as e:
            print(f"Error fetching earnings: {e}")
        dividends_list = []
        try:
            dividends = stock.dividends
            if not dividends.empty:
                today = datetime.now().date()
                for date, amount in dividends.items():
                    d_date = date.date() if hasattr(date, 'date') else datetime.strptime(str(date), '%Y-%m-%d').date()
                    if d_date >= today:
                        dividends_list.append({'date': d_date.strftime('%Y-%m-%d'), 'amount': f"${amount:.2f}"})
        except Exception as e:
            print(f"Error fetching dividends: {e}")
        splits_list = []
        try:
            splits = stock.splits
            if not splits.empty:
                today = datetime.now().date()
                for date, ratio in splits.items():
                    s_date = date.date() if hasattr(date, 'date') else datetime.strptime(str(date), '%Y-%m-%d').date()
                    if s_date >= today:
                        ratio_str = f"{ratio:.0f}:1" if ratio >= 1 else f"1:{int(1/ratio)}"
                        splits_list.append({'date': s_date.strftime('%Y-%m-%d'), 'ratio': ratio_str})
        except Exception as e:
            print(f"Error fetching splits: {e}")
        ratings = await fetch_analyst_ratings(symbol, limit=3)
        if not earnings_list and not dividends_list and not splits_list and not ratings:
            await ctx.send(f"📭 No upcoming events found for {symbol}.")
            return
        embed = discord.Embed(title=f"📅 Upcoming Catalysts for {symbol}", color=0x00ff00, timestamp=datetime.now())
        if earnings_list:
            earnings_text = ""
            for e in earnings_list[:3]:
                earnings_text += f"**{e['date']}** – EPS Est: {e['eps_est']} | Expected Move: {e['expected_move']}\n"
            embed.add_field(name="📊 Earnings (Upcoming)", value=earnings_text, inline=False)
        if dividends_list:
            div_text = ""
            for d in dividends_list[:2]:
                div_text += f"**{d['date']}** – Amount: {d['amount']}\n"
            embed.add_field(name="💰 Dividends", value=div_text, inline=False)
        if splits_list:
            split_text = ""
            for s in splits_list[:2]:
                split_text += f"**{s['date']}** – Ratio: {s['ratio']}\n"
            embed.add_field(name="🔄 Stock Splits", value=split_text, inline=False)
        if ratings:
            ratings_text = ""
            for r in ratings[:3]:
                period = r.get('period', '')
                sb = r.get('strongBuy', 0)
                b = r.get('buy', 0)
                h = r.get('hold', 0)
                s = r.get('sell', 0)
                ss = r.get('strongSell', 0)
                total = sb + b + h + s + ss
                buys = sb + b
                sells = s + ss
                sentiment = "🟢" if buys > sells else "🔴" if sells > buys else "⚪"
                if total > 0:
                    ratings_text += f"**{period}** – {buys} Buy / {h} Hold / {sells} Sell {sentiment}\n"
            if ratings_text:
                embed.add_field(name="📈 Analyst Ratings (Last 3 Months)", value=ratings_text, inline=False)
        web_url = get_tradingview_web_link(symbol)
        embed.add_field(name="📊 TradingView", value=f"[Click here for charts]({web_url})", inline=False)
        embed.set_footer(text="Expected move = implied volatility from options")
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# BACKTEST
# ====================
@bot.command(name='backtest')
async def backtest(ctx, symbol: str, days: int = 365, cost: float = 0.001):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        await ctx.send(f"⏳ Backtesting **{symbol.upper()}** over the last {days} days (cost: {cost*100:.1f}%)...")
        ticker = yf.Ticker(symbol.upper())
        df = ticker.history(period=f"{days}d", interval="1d")
        if df.empty:
            await ctx.send("❌ No historical data found.")
            return
        df = df.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'})
        df = df[['open', 'high', 'low', 'close', 'volume']]
        df = calculate_indicators(df)
        signals_list = [get_signals(df.iloc[:i+1]) for i in range(len(df)) if get_signals(df.iloc[:i+1])]
        dates = df.index.tolist()
        equity, in_position, entry_price, entry_date, position_type, trades, equity_dates = [1.0], False, 0, None, None, [], [dates[0]]
        for i in range(1, len(signals_list)):
            sig, prev_sig = signals_list[i], signals_list[i-1]
            today_open = df['open'].iloc[i] if i < len(df) else None
            if not in_position:
                if prev_sig['net_score'] > 0 and today_open is not None:
                    in_position, position_type, entry_price, entry_date = True, 'long', today_open, df.index[i]
                    equity[-1] *= (1 - cost)
                elif prev_sig['net_score'] < 0 and today_open is not None:
                    in_position, position_type, entry_price, entry_date = True, 'short', today_open, df.index[i]
                    equity[-1] *= (1 - cost)
            elif in_position:
                exit_signal = (position_type == 'long' and prev_sig['net_score'] < 0) or (position_type == 'short' and prev_sig['net_score'] > 0)
                if exit_signal:
                    exit_price = today_open if today_open is not None else df['close'].iloc[-1]
                    exit_date = df.index[i] if today_open is not None else df.index[-1]
                    ret = (exit_price - entry_price) / entry_price if position_type == 'long' else (entry_price - exit_price) / entry_price
                    new_equity = equity[-1] * (1 + ret) * (1 - cost)
                    equity.append(new_equity)
                    equity_dates.append(exit_date)
                    trades.append({'entry_date': entry_date, 'exit_date': exit_date, 'type': position_type, 'ret': ret})
                    in_position = False
        if in_position:
            exit_price = df['close'].iloc[-1]
            exit_date = df.index[-1]
            ret = (exit_price - entry_price) / entry_price if position_type == 'long' else (entry_price - exit_price) / entry_price
            equity.append(equity[-1] * (1 + ret) * (1 - cost))
            equity_dates.append(exit_date)
            trades.append({'entry_date': entry_date, 'exit_date': exit_date, 'type': position_type, 'ret': ret})
        if not trades:
            await ctx.send("No trades generated during this period.")
            return
        final_equity, total_return = equity[-1], (equity[-1] - 1) * 100
        winning_trades = [t for t in trades if t['ret'] > 0]
        losing_trades = [t for t in trades if t['ret'] <= 0]
        win_rate = len(winning_trades) / len(trades) * 100
        avg_win = np.mean([t['ret']*100 for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t['ret']*100 for t in losing_trades]) if losing_trades else 0
        gross_profit, gross_loss = sum(t['ret'] for t in winning_trades), abs(sum(t['ret'] for t in losing_trades))
        profit_factor = gross_profit / gross_loss if gross_loss != 0 else float('inf')
        peak = np.maximum.accumulate(equity)
        max_drawdown = np.max((peak - equity) / peak * 100)
        embed = discord.Embed(title=f"📈 BACKTEST RESULTS: {symbol.upper()}", description=f"Period: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}\nTransaction cost: {cost*100:.1f}% per trade", color=0x00ff00 if total_return > 0 else 0xff0000)
        embed.add_field(name="Total Return", value=f"{total_return:.2f}%", inline=True)
        embed.add_field(name="Win Rate", value=f"{win_rate:.1f}%", inline=True)
        embed.add_field(name="Profit Factor", value=f"{profit_factor:.2f}", inline=True)
        embed.add_field(name="Number of Trades", value=str(len(trades)), inline=True)
        embed.add_field(name="Avg Win", value=f"{avg_win:.2f}%", inline=True)
        embed.add_field(name="Avg Loss", value=f"{avg_loss:.2f}%", inline=True)
        embed.add_field(name="Max Drawdown", value=f"{max_drawdown:.2f}%", inline=True)
        sample = trades[:5]
        trade_list = "\n".join([f"{t['entry_date'].strftime('%m/%d')} {t['type']} {t['ret']*100:+.2f}%" for t in sample])
        embed.add_field(name="Sample Trades", value=trade_list or "None", inline=False)
        await ctx.send(embed=embed)
        plt.figure(figsize=(10, 5))
        plt.plot(equity_dates, equity, color='blue', linewidth=2)
        plt.title(f'{symbol.upper()} Equity Curve (Backtest)')
        plt.ylabel('Equity ($)')
        plt.xlabel('Date')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='PNG')
        buf.seek(0)
        plt.close()
        file = discord.File(buf, filename='equity.png')
        await ctx.send(file=file)
    except Exception as e:
        await ctx.send(f"❌ Backtest error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# SIGNAL (single)
# ====================
@bot.command(name='signal')
async def signal_single(ctx, ticker: str):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        symbol = normalize_symbol(ticker)
        await ctx.send(f"🔍 Fetching multi-timeframe signals for **{symbol}**...")
        all_timeframes = ['5min', '15min', '30min', '1h', '4h', 'daily', 'weekly']
        symbol_signals = {}
        for tf in all_timeframes:
            df = await fetch_ohlcv(symbol, tf)
            if df is not None and not df.empty:
                df_calc = calculate_indicators(df)
                sig = get_signals(df_calc)
                if sig and sig['net_score'] != 0:
                    symbol_signals[tf] = {'signals': sig, 'df': df}
            await asyncio.sleep(0.5)
        if not symbol_signals:
            await ctx.send(f"📭 No active signals found for {symbol} on any timeframe.")
            return
        await send_combined_symbol_report(ctx, symbol, symbol_signals)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# SIGNALS (watchlist)
# ====================
@bot.command(name='signals')
async def signals(ctx):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        now = datetime.now()
        last = last_command_time.get(ctx.author.id)
        if last and (now - last) < timedelta(seconds=5):
            return
        last_command_time[ctx.author.id] = now
        watchlist = await load_watchlist()
        symbols = watchlist['stocks'] + watchlist['crypto']
        all_timeframes = ['5min', '15min', '30min', '1h', '4h', 'daily', 'weekly']
        await ctx.send(f"🔍 **MULTI-TIMEFRAME SIGNAL SCAN**")
        await ctx.send(f"📊 Scanning **{len(symbols)}** symbols across **ALL {len(all_timeframes)} timeframes**")
        await ctx.send(f"⏱️ Timeframes: 5min, 15min, 30min, 1h, 4h, daily, weekly")
        await ctx.send(f"📈 Using Alpaca (high limits) for stocks – this will be fast!")
        await ctx.send("⏳ Results will appear as they come...\n")
        all_symbol_signals = defaultdict(dict)
        found_any = False
        for symbol in symbols:
            if await check_cancel(ctx):
                await ctx.send("🛑 Scan cancelled after processing the last symbol.")
                break
            for tf in all_timeframes:
                df = await fetch_ohlcv(symbol, tf)
                if df is not None and not df.empty:
                    df_calc = calculate_indicators(df)
                    sig = get_signals(df_calc)
                    if sig and sig['net_score'] != 0:
                        found_any = True
                        if symbol not in all_symbol_signals:
                            all_symbol_signals[symbol] = {}
                        all_symbol_signals[symbol][tf] = {'signals': sig, 'df': df}
                await asyncio.sleep(0.5)
            if symbol in all_symbol_signals:
                await send_combined_symbol_report(ctx, symbol, all_symbol_signals[symbol])
        if not found_any and not cancellation_flags.get(ctx.author.id, False):
            await ctx.send(f"📭 No symbols with active signals found.")
        cancellation_flags[ctx.author.id] = False
        if not cancellation_flags.get(ctx.author.id, False):
            await ctx.send(f"✅ Signal scan complete!")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# SCORE (fast scan)
# ====================
@bot.command(name='score')
async def quick_score(ctx, target: str = None, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        now = datetime.now()
        last = last_command_time.get(ctx.author.id)
        if last and (now - last) < timedelta(seconds=5):
            return
        last_command_time[ctx.author.id] = now

        valid_timeframes = ['1h', '4h', 'daily', 'weekly']
        if timeframe not in valid_timeframes:
            await ctx.send(f"Invalid timeframe. Use: {', '.join(valid_timeframes)}")
            return

        if target and target.lower() != 'all':
            symbol = normalize_symbol(target)
            await ctx.send(f"📊 Calculating score for **{symbol}** ({timeframe})...")
            df = await fetch_ohlcv(symbol, timeframe)
            if df is None or df.empty:
                await ctx.send(f"Could not fetch data for {symbol}.")
                return
            df = calculate_indicators(df)
            score, details = await calculate_quick_score(df, symbol, timeframe)
            embed = discord.Embed(title=f"📊 Score: {symbol} ({timeframe.upper()})",
                                  description=f"**Score: {score}/100** – {get_score_rating(score)}",
                                  color=get_score_color(score), timestamp=datetime.now())
            embed.add_field(name="📈 Breakdown", value=details, inline=False)
            embed.set_footer(text="Use !confirm SYMBOL for detailed analysis")
            await ctx.send(embed=embed)
            return

        watchlist = await load_watchlist()
        symbols = watchlist['stocks']
        if not symbols:
            await ctx.send("No stocks in watchlist to scan.")
            return
        await ctx.send(f"🔍 Scanning {len(symbols)} stocks on {timeframe}...")
        results = []
        for sym in symbols:
            if await check_cancel(ctx):
                break
            try:
                df = await fetch_ohlcv(sym, timeframe)
                if df is None or len(df) < 30:
                    continue
                df = calculate_indicators(df)
                score, _ = await calculate_quick_score(df, sym, timeframe)
                current_price = df['close'].iloc[-1]
                results.append({'symbol': sym, 'price': current_price, 'score': score, 'rating': get_score_rating(score)})
            except Exception as e:
                print(f"Error scoring {sym}: {e}")
            await asyncio.sleep(0.3)
        if not results:
            await ctx.send("No stocks could be scored.")
            return
        results.sort(key=lambda x: x['score'], reverse=True)
        embed = discord.Embed(title=f"📊 Quick Score Scan – {timeframe.upper()}",
                              description=f"Found {len(results)} stocks | Higher score = better setup",
                              color=0x3498db, timestamp=datetime.now())
        score_text = ""
        for r in results[:15]:
            emoji = "🟢" if r['score'] >= 70 else "🟡" if r['score'] >= 50 else "🔴"
            score_text += f"{emoji} **{r['symbol']}** ${r['price']:.2f} – {r['score']}/100 ({r['rating']})\n"
        if score_text:
            embed.add_field(name="📈 Results (highest score first)", value=score_text, inline=False)
        embed.set_footer(text="Use !score SYMBOL for details | !confirm SYMBOL for full analysis")
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

async def calculate_quick_score(df, symbol, timeframe):
    if df is None or df.empty:
        return 0, "No data"
    current_price = df['close'].iloc[-1]
    rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else 50
    adx = ta.trend.adx(df['high'], df['low'], df['close'], window=14).iloc[-1] if len(df) >= 20 else 20
    ema5 = df['ema5'].iloc[-1] if 'ema5' in df.columns else current_price
    ema13 = df['ema13'].iloc[-1] if 'ema13' in df.columns else current_price
    ema50 = df['ema50'].iloc[-1] if 'ema50' in df.columns else current_price
    above_5 = current_price > ema5
    above_13 = current_price > ema13
    above_50 = current_price > ema50
    stacked = ema5 > ema13 > ema50
    both_above_50 = ema5 > ema50 and ema13 > ema50
    avg_volume = df['volume'].tail(20).mean()
    current_volume = df['volume'].iloc[-1]
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
    structure = analyze_structure(df)
    channel = detect_channel(df)
    score = 0
    details = []
    if above_5:
        score += 10; details.append("✅ Above 5 EMA: +10")
    else:
        details.append("🔴 Below 5 EMA: 0")
    if above_13:
        score += 10; details.append("✅ Above 13 EMA: +10 (bounce has legs)")
    else:
        details.append("🔴 Below 13 EMA: 0 (bounce may fail)")
    if above_50:
        score += 10; details.append("✅ Above 50 EMA: +10 (trend intact)")
    else:
        score -= 10; details.append("🔴 Below 50 EMA: -10 (trend broken)")
    if stacked:
        score += 10; details.append("✅ 5 > 13 > 50 stacked: +10")
    elif both_above_50:
        score += 5; details.append("🟡 5 & 13 above 50: +5")
    if structure['last_event'] == 'CHoCH' and structure['last_event_direction'] == 'up':
        score += 20; details.append("✅ CHoCH UP: +20")
    elif structure['last_event'] == 'BOS' and structure['last_event_direction'] == 'up':
        score += 15; details.append("✅ BOS UP: +15")
    elif structure['last_event'] == 'CHoCH' and structure['last_event_direction'] == 'down':
        score -= 20; details.append("🔴 CHoCH DOWN: -20")
    elif structure['last_event'] == 'BOS' and structure['last_event_direction'] == 'down':
        score -= 15; details.append("🔴 BOS DOWN: -15")
    if adx > 25:
        score += 10; details.append(f"✅ Strong trend (ADX: {adx:.1f}): +10")
    elif adx > 20:
        score += 5; details.append(f"🟡 Moderate trend (ADX: {adx:.1f}): +5")
    else:
        score -= 5; details.append(f"🔴 Weak trend (ADX: {adx:.1f}): -5")
    if 30 <= rsi <= 70:
        score += 5; details.append(f"✅ RSI neutral ({rsi:.1f}): +5")
    elif rsi < 30:
        score += 5; details.append(f"🟢 RSI oversold ({rsi:.1f}): +5")
    elif rsi > 70:
        score -= 5; details.append(f"🔴 RSI overbought ({rsi:.1f}): -5")
    if volume_ratio > 1.5:
        score += 5; details.append(f"✅ High volume ({volume_ratio:.1f}x): +5")
    elif volume_ratio < 0.7:
        score -= 5; details.append(f"🔴 Low volume ({volume_ratio:.1f}x): -5")
    if channel and not channel['broken_down']:
        if channel['position'] <= 0.33:
            score += 5; details.append("✅ Near channel floor: +5")
        elif channel['position'] >= 0.67:
            score -= 5; details.append("🔴 Near channel ceiling: -5")
    score = max(0, min(100, score))
    return score, "\n".join(details[:12])

def get_score_rating(score):
    if score >= 80: return "STRONG BUY"
    elif score >= 65: return "BUY"
    elif score >= 50: return "NEUTRAL (WAIT)"
    elif score >= 35: return "WEAK / AVOID"
    else: return "STRONG AVOID"

def get_score_color(score):
    if score >= 65: return 0x00ff00
    elif score >= 50: return 0xffff00
    else: return 0xff0000

# ====================
# SCAN (detailed single symbol or watchlist)
# ====================
@bot.command(name='scan')
async def scan(ctx, target: str = 'all', timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        now = datetime.now()
        last = last_command_time.get(ctx.author.id)
        if last and (now - last) < timedelta(seconds=5):
            return
        last_command_time[ctx.author.id] = now

        timeframe = timeframe.lower()
        valid_timeframes = ['5min', '15min', '30min', '1h', '4h', 'daily', 'weekly']
        if timeframe not in valid_timeframes:
            await ctx.send("Invalid timeframe. Use 5min, 15min, 30min, 1h, 4h, daily, or weekly.")
            return

        if target.lower() != 'all':
            symbol = normalize_symbol(target)
            await ctx.send(f"Scanning **{symbol}** ({timeframe})...")
            df = await fetch_ohlcv(symbol, timeframe)
            if df is None or df.empty:
                await ctx.send(f"Could not fetch data for {symbol}.")
                return
            df_calc = calculate_indicators(df)
            signals = get_signals(df_calc)
            peg_str = None
            if '/' not in symbol:
                _, peg_str = await get_peg_ratio(symbol)
            embed = format_embed(symbol, signals, timeframe, peg_str=peg_str)
            three_q = moe_three_questions(df_calc, signals)
            embed.add_field(name="🧭 MOE'S THREE QUESTIONS", value=three_q, inline=False)
            try:
                chart_buffer = generate_chart_image(df_calc, symbol, timeframe)
                if chart_buffer:
                    file = discord.File(chart_buffer, filename='chart.png')
                    embed.set_image(url='attachment://chart.png')
                    await ctx.send(embed=embed, file=file)
                else:
                    await ctx.send(embed=embed)
            except Exception as e:
                print(f"Chart generation failed: {e}")
                await ctx.send(embed=embed)
            return

        watchlist = await load_watchlist()
        symbols = watchlist['stocks'] + watchlist['crypto']
        await ctx.send(f"Scanning all symbols ({len(symbols)}) on {timeframe} timeframe...")
        for symbol in symbols:
            if await check_cancel(ctx):
                break
            df = await fetch_ohlcv(symbol, timeframe)
            if df is not None and not df.empty:
                df_calc = calculate_indicators(df)
                signals = get_signals(df_calc)
                peg_str = None
                if '/' not in symbol:
                    _, peg_str = await get_peg_ratio(symbol)
                embed = format_embed(symbol, signals, timeframe, peg_str=peg_str)
                try:
                    chart_buffer = generate_chart_image(df_calc, symbol, timeframe)
                    if chart_buffer:
                        file = discord.File(chart_buffer, filename='chart.png')
                        embed.set_image(url='attachment://chart.png')
                        await ctx.send(embed=embed, file=file)
                    else:
                        await ctx.send(embed=embed)
                except Exception as e:
                    print(f"Chart generation failed: {e}")
                    await ctx.send(embed=embed)
            await asyncio.sleep(1)
        cancellation_flags[ctx.author.id] = False
        await ctx.send("Scan complete.")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# REGIME COMMAND
# ====================
@bot.command(name='regime')
async def market_regime(ctx):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        await ctx.send("🌍 Fetching market regime (Moe's 5 signs + tripwires)...")
        regime = await fetch_market_regime()

        embed = discord.Embed(
            title="🌍 MARKET REGIME — MOE'S 5 SIGNS CHECKLIST",
            description=f"**Regime: {regime['regime']}**",
            color=regime['regime_color'],
            timestamp=datetime.now()
        )

        signs_text = ""
        for i, s in enumerate(regime['signs'], 1):
            emoji = "🔴" if s['status'] == 'FLASHING' else "🟡" if s['status'] == 'WATCH' else "🟢"
            signs_text += f"{i}. {emoji} **{s['name']}** — {s['status']}\n   {s['detail']}\n\n"
        add_field_safe(embed, "📋 5-SIGN CHECKLIST", signs_text, inline=False)

        tw_text = ""
        if regime['junk_spread'] is not None:
            j_emoji = "🔴" if regime['junk_spread_status'] == 'FLASHING' else "🟡" if regime['junk_spread_status'] == 'WATCH' else "🟢"
            tw_text += f"{j_emoji} **Junk bond spread**: {regime['junk_spread']:.2f}%  (threshold 5%) — {regime['junk_spread_status']}\n"
        else:
            tw_text += "⚪ **Junk bond spread**: N/A (FRED key needed)\n"
        if regime['treasury_10y'] is not None:
            t_emoji = "🔴" if regime['treasury_10y_status'] == 'FLASHING' else "🟡" if regime['treasury_10y_status'] == 'WATCH' else "🟢"
            tw_text += f"{t_emoji} **10Y Treasury**: {regime['treasury_10y']:.2f}%  (threshold 5.31%) — {regime['treasury_10y_status']}\n"
        else:
            tw_text += "⚪ **10Y Treasury**: N/A\n"
        tw_text += f"⚪ **Private credit**: {regime['private_credit']}\n"
        if regime['vix'] is not None:
            v_emoji = "🔴" if regime['vix_status'] == 'FLASHING' else "🟡" if regime['vix_status'] == 'WATCH' else "🟢"
            tw_text += f"{v_emoji} **VIX**: {regime['vix']:.1f} — {regime['vix_status']}\n"
        tw_text += f"\n**Tripwires tripped: {regime['tripwires_tripped']} / 2 auto-checkable**"
        add_field_safe(embed, "🚨 TRIPWIRES", tw_text, inline=False)

        stance = (
            "• Not selling everything\n"
            "• Adding QNDX weekly (dollar-cost averaging)\n"
            "• No margin (too much borrowed money in market)\n"
            "• Cherry-picking a few high-conviction stocks\n"
            "• Watching 3 tripwires, not headlines"
        )
        embed.add_field(name="📋 MOE'S CURRENT STANCE", value=stance, inline=False)

        counter = (
            "• Big tech has real profits (NVDA 55%, MSFT 40%, AAPL 27%)\n"
            "• S&P still up ~6.7% YTD\n"
            "• Banks stronger than 2008\n"
            "• Dec 15→18: S&P +6% in 3 days — panic sellers missed it\n"
            "• Moe: \"Biggest up days happen in scariest stretches\""
        )
        embed.add_field(name="⚖️ COUNTER-ARGUMENT (why not to panic)", value=counter, inline=False)

        embed.add_field(name="📅 NEXT FED DATES", value="**Jan 27** · **Mar 17** · **End of March** (private credit windows)", inline=False)
        embed.set_footer(text="Educational content only, not financial advice. Data: FRED + yfinance")
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# TRIPWIRES COMMAND
# ====================
@bot.command(name='tripwires')
async def tripwires_cmd(ctx):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        await ctx.send("🚨 Checking Moe's 3 tripwires...")
        regime = await fetch_market_regime()

        embed = discord.Embed(
            title="🚨 TRIPWIRES (Moe's Crash Signals)",
            description=f"**Status: {regime['regime']}** — {regime['tripwires_tripped']} of 2 auto-tripwires tripped",
            color=regime['regime_color'],
            timestamp=datetime.now()
        )

        tw_text = ""
        if regime['junk_spread'] is not None:
            j_emoji = "🔴" if regime['junk_spread_status'] == 'FLASHING' else "🟡" if regime['junk_spread_status'] == 'WATCH' else "🟢"
            tw_text += f"{j_emoji} **Junk bond spread**: {regime['junk_spread']:.2f}%\n   Threshold: **5.0%** (close above = FLASHING)\n   Status: {regime['junk_spread_status']}\n\n"
        else:
            tw_text += "⚪ **Junk bond spread**: N/A (FRED key needed)\n\n"
        if regime['treasury_10y'] is not None:
            t_emoji = "🔴" if regime['treasury_10y_status'] == 'FLASHING' else "🟡" if regime['treasury_10y_status'] == 'WATCH' else "🟢"
            tw_text += f"{t_emoji} **10Y Treasury**: {regime['treasury_10y']:.2f}%\n   Threshold: **5.31%** (break above = FLASHING)\n   Status: {regime['treasury_10y_status']}\n\n"
        else:
            tw_text += "⚪ **10Y Treasury**: N/A\n\n"
        tw_text += "⚪ **Private credit**: MANUAL\n   Check end of March (withdrawal windows)\n"
        add_field_safe(embed, "TRIPWIRE STATUS", tw_text, inline=False)

        sequence = (
            "Rates climbing → AI debt stressed → private credit blocking\n"
            "→ junk spread > 5% → margin calls → forced selling\n\n"
            "This is the 1929 / 1987 / 2008 loop.\n"
            "If 2+ tripwires trip: reduce size, raise stops."
        )
        embed.add_field(name="⚠️ CRASH SEQUENCE (if it starts)", value=sequence, inline=False)
        embed.add_field(name="📅 NEXT DATES", value="Jan 27 (Fed) · Mar 17 (Fed) · End of March (private credit)", inline=False)
        embed.set_footer(text="FRED + yfinance data. Not financial advice.")
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# CONFIRM (WITH CHART + CACHE FALLBACK)
# ====================
@bot.command(name='confirm')
async def trade_confirmation(ctx, ticker: str, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        now = datetime.now()
        last = last_command_time.get(ctx.author.id)
        if last and (now - last) < timedelta(seconds=5):
            return
        last_command_time[ctx.author.id] = now

        symbol = normalize_symbol(ticker)
        is_crypto = '/' in symbol

        await ctx.send(f"🔍 Running comprehensive trade confirmation for **{symbol}** ({timeframe})...")

        df = None
        try:
            df = await asyncio.wait_for(fetch_ohlcv(symbol, timeframe), timeout=20)
        except asyncio.TimeoutError:
            pass
        if df is None or df.empty:
            cache_key = f"{symbol}_{timeframe}"
            if cache_key in data_cache:
                df = data_cache[cache_key][0]
        if df is None or df.empty:
            await ctx.send(f"Could not fetch data for {symbol}.")
            return

        df = calculate_indicators(df)
        signals = get_signals(df)
        current_price = signals['price']
        structure = analyze_structure(df)
        channel = detect_channel(df)
        panic = compute_panic_line(df, signals, channel)
        double_bottom = detect_double_bottom(df)
        candle_closed = is_candle_closed(df)

        rsi = signals['rsi']
        adx = ta.trend.adx(df['high'], df['low'], df['close'], window=14).iloc[-1]
        avg_volume = df['volume'].tail(20).mean()
        current_volume = df['volume'].iloc[-1]
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1

        unusual_flow = False
        if not is_crypto:
            try:
                expirations = get_key_expirations(symbol)
                for exp_str, dte, label in expirations[:1]:
                    stock = yf.Ticker(symbol)
                    opt_chain = stock.option_chain(exp_str)
                    calls = opt_chain.calls
                    if not calls.empty:
                        for _, opt in calls.iterrows():
                            volume = opt.get('volume', 0)
                            oi = opt.get('openInterest', 0)
                            if oi > 0 and volume / oi > 1.5:
                                unusual_flow = True
                                break
            except:
                pass

        earnings_soon = False
        if not is_crypto:
            earnings = await fetch_earnings_upcoming(symbol, days=7)
            earnings_soon = len(earnings) > 0

        if is_crypto:
            btc_df = await fetch_ohlcv('BTC/USD', 'daily')
            market_trend = "bullish"
            market_label = "BTC"
            if btc_df is not None and len(btc_df) > 20:
                btc_close = btc_df['close'].iloc[-1]
                btc_20_ago = btc_df['close'].iloc[-20]
                market_trend = "bullish" if btc_close > btc_20_ago else "bearish"
        else:
            spy_df = await fetch_ohlcv('SPY', 'daily')
            market_trend = "bullish"
            market_label = "SPY"
            if spy_df is not None and len(spy_df) > 20:
                spy_close = spy_df['close'].iloc[-1]
                spy_20_ago = spy_df['close'].iloc[-20]
                market_trend = "bullish" if spy_close > spy_20_ago else "bearish"

        regime = await fetch_market_regime()

        score, _ = await calculate_quick_score(df, symbol, timeframe)
        if unusual_flow: score += 10
        if earnings_soon: score -= 15
        if market_trend == "bullish": score += 5
        else: score -= 5
        if double_bottom and double_bottom['breakout']: score += 10
        if regime['regime'] == 'CRASH-READY': score -= 15
        elif regime['regime'] == 'CAUTION': score -= 5
        score = max(0, min(100, score))

        if score >= 80:
            recommendation, rec_color, rec_action = "🟢 HIGH PROBABILITY BUY", 0x00ff00, "BUY with confidence"
            stop_loss, take_profit = current_price * 0.95, current_price * 1.10
        elif score >= 65:
            recommendation, rec_color, rec_action = "🟡 MODERATE PROBABILITY BUY", 0xffff00, "Consider BUY with reduced size"
            stop_loss, take_profit = current_price * 0.93, current_price * 1.07
        elif score >= 50:
            recommendation, rec_color, rec_action = "⚪ NEUTRAL – WAIT FOR CONFIRMATION", 0x888888, "No clear edge. Wait for better setup."
            stop_loss, take_profit = None, None
        elif score >= 35:
            recommendation, rec_color, rec_action = "🟠 MODERATE PROBABILITY SELL", 0xff8800, "Consider reduced size short"
            stop_loss, take_profit = current_price * 1.07, current_price * 0.90
        else:
            recommendation, rec_color, rec_action = "🔴 HIGH PROBABILITY SELL / AVOID", 0xff0000, "AVOID or short"
            stop_loss, take_profit = current_price * 1.10, current_price * 0.85

        type_label = "CRYPTO" if is_crypto else "STOCK"
        embed = discord.Embed(title=f"📊 TRADE CONFIRMATION: {symbol} ({timeframe.upper()})",
                              description=f"Current Price: **${current_price:.2f}**\n\n**{recommendation}** (Score: {score}/100)",
                              color=rec_color, timestamp=datetime.now())

        regime_emoji = "🔴" if regime['regime'] == 'CRASH-READY' else "🟡" if regime['regime'] == 'CAUTION' else "🟢"
        regime_text = (
            f"{regime_emoji} **{regime['regime']}** — {regime['flashing_count']}/5 signs flashing\n"
            f"Tripwires tripped: {regime['tripwires_tripped']}/2 auto\n"
            f"Next Fed: Jan 27 · Mar 17"
        )
        embed.add_field(name="🌍 MARKET REGIME", value=regime_text, inline=False)

        three_q = moe_three_questions(df, signals)
        embed.add_field(name="🧭 MOE'S THREE QUESTIONS (EMA READ)", value=three_q, inline=False)

        if channel:
            channel_text = (f"Floor (support):    ${channel['floor']:.2f}  (held {channel['floor_touches']}x)\n"
                            f"Ceiling (resistance): ${channel['ceiling']:.2f}  (rejected {channel['ceiling_touches']}x)\n"
                            f"Position in channel: {channel['zone']}\n"
                            f"Channel status: {channel['status']}")
            embed.add_field(name="📐 CHANNEL / SUPPORT-RESISTANCE", value=channel_text, inline=False)

        if panic:
            panic_text = (f"Price:      ${panic['price']:.2f} ({panic['label']})\n"
                          f"Timeframe:  {panic['timeframe']}\n"
                          f"Plan:       If daily close below ${panic['price']:.2f} →\n"
                          f"            • Exit half position\n"
                          f"            • Move stop to breakeven\n"
                          f"            • Wait for retest before re-entering")
            if not candle_closed:
                panic_text += f"\n⚠️ Candle still open. Moe waits for CLOSE, not wick."
            embed.add_field(name="🛑 PANIC LINE (PRE-WRITTEN PLAN)", value=panic_text, inline=False)

        if double_bottom:
            db_text = (f"First low: ${double_bottom['first_low']:.2f}\n"
                       f"Second low: ${double_bottom['second_low']:.2f}\n"
                       f"Neckline: ${double_bottom['neckline']:.2f}\n"
                       f"Breakout: {'✅ YES' if double_bottom['breakout'] else '⏳ Not yet'}")
            embed.add_field(name="🔻 DOUBLE BOTTOM ('Bullish W')", value=db_text, inline=False)

        bullish = []
        bearish = []
        if signals['ema5_cross_above_13']: bullish.append("EMA5 ↑ EMA13")
        if signals['ema13_cross_above_50']: bullish.append("EMA13 ↑ EMA50")
        if signals['rsi_oversold']: bullish.append("RSI oversold")
        if unusual_flow: bullish.append("Unusual call options activity")
        if market_trend == "bullish": bullish.append(f"{market_label} in uptrend")
        if double_bottom and double_bottom['breakout']: bullish.append("Double bottom breakout")
        if signals['ema5_cross_below_13']: bearish.append("EMA5 ↓ EMA13")
        if signals['ema13_cross_below_50']: bearish.append("EMA13 ↓ EMA50")
        if signals['rsi_overbought']: bearish.append("RSI overbought")
        if earnings_soon: bearish.append("Earnings in next 7 days")
        if market_trend == "bearish": bearish.append(f"{market_label} in downtrend")
        if channel and channel['broken_down']: bearish.append("Channel broken down")
        if bullish:
            embed.add_field(name="🟢 BULLISH SIGNALS", value="\n".join(f"✅ {b}" for b in bullish[:8]), inline=False)
        if bearish:
            embed.add_field(name="🔴 BEARISH / WARNINGS", value="\n".join(f"⚠️ {b}" for b in bearish[:6]), inline=False)

        if stop_loss and take_profit:
            t1 = channel['ceiling'] if channel and channel['ceiling'] > current_price else take_profit
            t2 = take_profit
            plan_text = (f"Entry:        ${current_price:.2f}\n"
                         f"Stop Loss:    ${stop_loss:.2f}  ({(stop_loss - current_price)/current_price*100:+.1f}%)\n"
                         f"Target 1:     ${t1:.2f}  ({(t1 - current_price)/current_price*100:+.1f}%)\n"
                         f"Target 2:     ${t2:.2f}  ({(t2 - current_price)/current_price*100:+.1f}%)\n"
                         f"Risk/Reward:  {abs((t2 - current_price)/(stop_loss - current_price)):.2f}\n\n"
                         f"Sell in pieces (Moe style):\n"
                         f"• At Target 1 → sell 1/3, raise stop to entry\n"
                         f"• At Target 2 → sell 1/3, trail stop\n"
                         f"• Remainder → trail under 13 EMA\n\n"
                         f"If wrong: exit immediately. Don't hold through confirmation.")
            embed.add_field(name="🎯 TRADE PLAN (POSITION MANAGEMENT)", value=plan_text, inline=False)
        else:
            embed.add_field(name="🎯 SUGGESTED ACTION", value=rec_action, inline=False)

        summary = (f"• Structure: {structure['last_event'] or 'None'} {structure['last_event_direction'] or ''}\n"
                   f"• ADX: {adx:.1f} | RSI: {rsi:.1f}\n"
                   f"• Volume: {volume_ratio:.1f}x avg\n"
                   f"• Trend: {signals['trend']}\n"
                   f"• Market: {market_label} {market_trend.upper()}")
        embed.add_field(name="📈 SIGNAL SUMMARY", value=summary, inline=False)
        web_url = get_tradingview_web_link(symbol)
        embed.add_field(name="📊 TradingView", value=f"[Click here]({web_url})", inline=False)
        embed.set_footer(text=f"{type_label} · Not financial advice. Verify with your own chart.")

        chart_buffer = None
        try:
            chart_buffer = await asyncio.wait_for(
                asyncio.to_thread(generate_chart_image, df, symbol, timeframe),
                timeout=15
            )
        except Exception as e:
            print(f"!confirm chart failed: {e}")

        if chart_buffer:
            file = discord.File(chart_buffer, filename='confirm_chart.png')
            embed.set_image(url='attachment://confirm_chart.png')
            await ctx.send(embed=embed, file=file)
        else:
            await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# ANALYZE (WITH CHART)
# ====================
@bot.command(name='analyze')
async def analyze(ctx, ticker: str, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        symbol = normalize_symbol(ticker)
        is_crypto = '/' in symbol
        valid_tfs = ['1h', '4h', 'daily', 'weekly']
        if timeframe not in valid_tfs:
            await ctx.send(f"Invalid timeframe. Use: {', '.join(valid_tfs)}")
            return
        df = await fetch_ohlcv(symbol, timeframe)
        if df is None or df.empty:
            await ctx.send(f"Could not fetch data for {symbol}.")
            return
        df = calculate_indicators(df)
        signals = get_signals(df)
        current_price = signals['price']
        rsi = signals['rsi']
        adx = ta.trend.adx(df['high'], df['low'], df['close'], window=14).iloc[-1]
        structure = analyze_structure(df)
        channel = detect_channel(df)
        panic = compute_panic_line(df, signals, channel)
        score, _ = await calculate_quick_score(df, symbol, timeframe)
        rating = get_score_rating(score)
        type_label = "CRYPTO" if is_crypto else "STOCK"
        embed = discord.Embed(
            title=f"⚡ Quick Analysis: {symbol} ({timeframe.upper()})",
            description=f"Price: **${current_price:.2f}** · Score: **{score}/100** – {rating}",
            color=get_score_color(score),
            timestamp=datetime.now()
        )
        three_q = moe_three_questions(df, signals)
        embed.add_field(name="🧭 MOE'S THREE QUESTIONS", value=three_q, inline=False)
        if channel:
            embed.add_field(name="📐 CHANNEL",
                            value=f"Floor: ${channel['floor']:.2f} (held {channel['floor_touches']}x)\n"
                                  f"Ceiling: ${channel['ceiling']:.2f} (rejected {channel['ceiling_touches']}x)\n"
                                  f"{channel['zone']}",
                            inline=False)
        if panic:
            embed.add_field(name="🛑 PANIC LINE",
                            value=f"${panic['price']:.2f} ({panic['label']}) · **{panic['timeframe']}**\n"
                                  f"If close below → exit half, move stop to breakeven",
                            inline=False)
        embed.add_field(name="Structure", value=f"{structure['last_event'] or 'None'} {structure['last_event_direction'] or ''}", inline=True)
        embed.add_field(name="ADX", value=f"{adx:.1f}", inline=True)
        embed.add_field(name="RSI", value=f"{rsi:.1f}", inline=True)
        embed.add_field(name="Trend", value=structure['trend'].capitalize(), inline=True)
        regime = await fetch_market_regime()
        regime_emoji = "🔴" if regime['regime'] == 'CRASH-READY' else "🟡" if regime['regime'] == 'CAUTION' else "🟢"
        embed.add_field(name="🌍 MARKET REGIME", value=f"{regime_emoji} {regime['regime']} · {regime['flashing_count']}/5 signs flashing", inline=False)
        embed.set_footer(text=f"{type_label} · Use !confirm for full breakdown | !regime for full checklist")

        chart_buffer = None
        try:
            chart_buffer = await asyncio.wait_for(
                asyncio.to_thread(generate_chart_image, df, symbol, timeframe),
                timeout=15
            )
        except Exception as e:
            print(f"!analyze chart failed: {e}")

        if chart_buffer:
            file = discord.File(chart_buffer, filename='analyze_chart.png')
            embed.set_image(url='attachment://analyze_chart.png')
            await ctx.send(embed=embed, file=file)
        else:
            await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# NOW COMMAND (WITH TOP PICK CHART)
# ====================
@bot.command(name='now')
async def now_dashboard(ctx, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        await ctx.send("🧭 Building your market pulse...")
        regime = await fetch_market_regime()
        forecast = get_forecast_summary()

        watchlist = await load_watchlist()
        symbols = watchlist['stocks'][:10] if watchlist['stocks'] else []
        scored = []
        for sym in symbols:
            try:
                df = await fetch_ohlcv(sym, timeframe)
                if df is None or len(df) < 30:
                    continue
                df = calculate_indicators(df)
                score, _ = await calculate_quick_score(df, sym, timeframe)
                price = df['close'].iloc[-1]
                scored.append({'symbol': sym, 'price': price, 'score': score})
            except Exception as e:
                print(f"Error scoring {sym}: {e}")
        scored.sort(key=lambda x: x['score'], reverse=True)
        high = [s for s in scored if s['score'] >= 65]
        mid = [s for s in scored if 50 <= s['score'] < 65]
        low = [s for s in scored if s['score'] < 50]

        embed = discord.Embed(
            title=f"🧭 MARKET PULSE — {datetime.now().strftime('%b %d, %Y')}",
            description=f"🌍 **{regime['regime']}** · {regime['flashing_count']}/5 signs flashing · {regime['tripwires_tripped']}/2 tripwires · {forecast['green']}/8 bull tests green",
            color=regime['regime_color'],
            timestamp=datetime.now()
        )

        if regime['regime'] == 'CRASH-READY':
            stance = "🔴 **TRADE SMALL SIZE ONLY** — raise stops, consider cash\n• Crash sequence may be starting\n• Do NOT use margin\n• Wait for tripwires to clear"
        elif regime['regime'] == 'CAUTION':
            stance = "🟡 **TRADE WITH REDUCED SIZE** — keep stops tight\n• Signs are flashing, but no crash yet\n• Don't use margin\n• Be selective"
        else:
            stance = "🟢 **TRADE FULL SIZE** — normal rules apply\n• No tripwires tripped\n• Use normal position sizing\n• Keep stops as planned"
        embed.add_field(name="🎯 WHAT TO DO RIGHT NOW", value=stance, inline=False)

        wl_text = ""
        if high:
            wl_text += "🟢 **HIGH SCORE (≥65) — ready to confirm**\n"
            for s in high[:5]:
                wl_text += f"   • **{s['symbol']}** — {s['score']}/100 @ ${s['price']:.2f}\n"
            wl_text += "\n"
        if mid:
            wl_text += "🟡 **MID SCORE (50-64) — watch, don't buy yet**\n"
            for s in mid[:5]:
                wl_text += f"   • **{s['symbol']}** — {s['score']}/100 @ ${s['price']:.2f}\n"
            wl_text += "\n"
        if low:
            wl_text += "🔴 **LOW SCORE (<50) — avoid**\n"
            for s in low[:5]:
                wl_text += f"   • **{s['symbol']}** — {s['score']}/100 @ ${s['price']:.2f}\n"
            wl_text += "\n"
        if not wl_text:
            wl_text = "No watchlist symbols scored."
        add_field_safe(embed, "👀 WATCHLIST — TOP 10", wl_text, inline=False)

        if high:
            sell_text = ""
            for s in high[:3]:
                df = await fetch_ohlcv(s['symbol'], timeframe)
                if df is None or df.empty:
                    continue
                df = calculate_indicators(df)
                sig = get_signals(df)
                ch = detect_channel(df)
                panic = compute_panic_line(df, sig, ch)
                price = s['price']
                stop = panic['price'] if panic else price * 0.95
                t1 = ch['ceiling'] if ch and ch['ceiling'] > price else price * 1.08
                t2 = price * 1.13
                sell_text += (f"**{s['symbol']}** — ${price:.2f}\n"
                              f"   Buy: ${price:.2f} · Stop: ${stop:.2f} ({(stop-price)/price*100:+.1f}%)\n"
                              f"   T1: ${t1:.2f} ({(t1-price)/price*100:+.1f}%) → sell 1/3, raise stop\n"
                              f"   T2: ${t2:.2f} ({(t2-price)/price*100:+.1f}%) → sell 1/3, trail rest\n\n")
            if sell_text:
                add_field_safe(embed, "📈 IF YOU BUY — WHEN TO SELL", sell_text[:1024], inline=False)

        holdings = await load_holdings(ctx.author.id)
        if holdings:
            own_text = ""
            for h in holdings:
                try:
                    df = await fetch_ohlcv(h['symbol'], timeframe)
                    if df is None or df.empty:
                        continue
                    df = calculate_indicators(df)
                    sig = get_signals(df)
                    current = sig['price']
                    entry = h['entry']
                    pnl = (current - entry) / entry * 100
                    sell_sig, sell_color = get_sell_signal(df, sig)
                    if sell_sig == 'SELL_NOW':
                        emoji = "🔴"
                        action = "SELL NOW — exit or short"
                    elif sell_sig == 'SELL_REDUCE':
                        emoji = "🟡"
                        action = "SELL/REDUCE — take partial profits, raise stop"
                    else:
                        emoji = "🟢"
                        action = "HOLD — still bullish"
                    own_text += f"{emoji} **{h['symbol']}** — entry ${entry:.2f}, now ${current:.2f} ({pnl:+.1f}%)\n   {action}\n\n"
                except Exception as e:
                    print(f"Error checking holding {h['symbol']}: {e}")
            if own_text:
                add_field_safe(embed, "🛑 IF YOU OWN IT — SELL SIGNALS", own_text[:1024], inline=False)

        dates_text = "• **Jan 13** — inflation report (8:30 AM)\n• **Jan 27** — Fed decision (2:00 PM)\n• **Mid-Jan** — earnings season starts"
        embed.add_field(name="⏰ WHEN TO LOOK", value=dates_text, inline=False)

        dip_text = (
            "Every year 3 since 1951 had a drop during the year\n"
            "(avg -8% to -11%). Every year finished flat or up.\n"
            "If the dip comes: don't panic-sell. It's the pattern."
        )
        embed.add_field(name="⚠️ DIP WARNING (year 3 pattern)", value=dip_text, inline=False)

        fc_text = f"🟢 {forecast['green']} green · 🟡 {forecast['yellow']} yellow · 🔴 {forecast['red']} red\n"
        fc_text += f"**S&P target: {forecast['sp_target']:,}** (+{forecast['upside']:.1f}%)\n"
        fc_text += f"Bear case: {forecast['bear_case']}"
        embed.add_field(name="📊 2027 FORECAST (8 tests)", value=fc_text, inline=False)

        how_text = (
            "🟢 BOOM-READY  → trade full size, normal rules\n"
            "🟡 CAUTION     → trade reduced size, tight stops\n"
            "🔴 CRASH-READY → small size only, raise stops, cash\n\n"
            "**Buy side:** Score ≥65 → run !confirm SYMBOL\n"
            "Score 50-64 → watch, don't buy yet\n"
            "Score <50 → avoid\n\n"
            "**Sell side:** 🔴 SELL NOW → exit or short\n"
            "🟡 SELL/REDUCE → take partial profits\n"
            "🟢 HOLD → still bullish"
        )
        embed.add_field(name="📖 HOW TO READ THIS", value=how_text, inline=False)

        embed.set_footer(text="Use !confirm SYMBOL for deep dive · !replay SYMBOL for visual example · !hold to track positions")

        chart_file = None
        chart_embed = None
        if high:
            top = high[0]['symbol']
            try:
                top_df = await fetch_ohlcv(top, timeframe)
                if top_df is not None and not top_df.empty and len(top_df) >= 20:
                    top_df = calculate_indicators(top_df)
                    chart_buffer = await asyncio.wait_for(
                        asyncio.to_thread(generate_chart_image, top_df, top, timeframe),
                        timeout=15
                    )
                    if chart_buffer:
                        chart_file = discord.File(chart_buffer, filename='now_chart.png')
                        chart_embed = discord.Embed(
                            title=f"📊 {top} ({timeframe.upper()}) - Top Watchlist Pick",
                            color=0x3498db
                        )
                        chart_embed.set_image(url='attachment://now_chart.png')
            except Exception as e:
                print(f"!now chart failed: {e}")

        await ctx.send(embed=embed)
        if chart_file and chart_embed:
            await ctx.send(embed=chart_embed, file=chart_file)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# HOLD COMMAND
# ====================
@bot.command(name='hold')
async def hold_position(ctx, action: str = None, symbol: str = None, entry: float = None):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        if not action:
            holdings = await load_holdings(ctx.author.id)
            if not holdings:
                await ctx.send("📭 You have no tracked positions.\nUse `!hold add NVDA 136.84` to track a position.")
                return
            embed = discord.Embed(title="📋 YOUR TRACKED POSITIONS", color=0x3498db, timestamp=datetime.now())
            text = ""
            for h in holdings:
                text += f"**{h['symbol']}** — entry ${h['entry']:.2f} (added {h.get('date', '')[:10]})\n"
            embed.description = text
            embed.set_footer(text="Use !hold add SYMBOL ENTRY | !hold remove SYMBOL | !now to see sell signals")
            await ctx.send(embed=embed)
            return

        action = action.lower()
        if action == 'add':
            if not symbol or entry is None:
                await ctx.send("Usage: `!hold add NVDA 136.84`")
                return
            sym = normalize_symbol(symbol.upper())
            if await save_holding(ctx.author.id, sym, entry):
                await ctx.send(f"✅ Added **{sym}** at ${entry:.2f} to your holdings.\nRun `!now` to see sell signals.")
            else:
                await ctx.send("❌ Could not save holding.")
        elif action == 'remove':
            if not symbol:
                await ctx.send("Usage: `!hold remove NVDA`")
                return
            sym = normalize_symbol(symbol.upper())
            if await remove_holding(ctx.author.id, sym):
                await ctx.send(f"✅ Removed **{sym}** from your holdings.")
            else:
                await ctx.send(f"❌ {sym} not found in your holdings.")
        else:
            await ctx.send("Usage: `!hold add SYMBOL ENTRY` | `!hold remove SYMBOL` | `!hold` (list)")
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# REPLAY COMMAND (BULLISH + BEARISH OUTCOMES + SEPARATE FLOOR/CEILING LEGEND)
# ====================
@bot.command(name='replay')
async def replay(ctx, ticker: str, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        symbol = normalize_symbol(ticker)
        await ctx.send(f"📊 Building replay chart for **{symbol}** ({timeframe})...")

        # 1) DATA with timeout + cache fallback
        df = None
        try:
            df = await asyncio.wait_for(fetch_ohlcv(symbol, timeframe), timeout=12)
            print(f"[replay] fetch_ohlcv done for {symbol} {timeframe}: len={0 if df is None else len(df)}")
        except asyncio.TimeoutError:
            print(f"[replay] fetch_ohlcv TIMEOUT for {symbol} {timeframe}")
        except Exception as e:
            print(f"[replay] fetch_ohlcv ERROR for {symbol} {timeframe}: {e}")

        if df is None or df.empty:
            cache_key = f"{symbol}_{timeframe}"
            if cache_key in data_cache:
                df = data_cache[cache_key][0]
                print(f"[replay] using cache for {symbol} {timeframe}: len={len(df)}")
        if df is None or df.empty:
            await ctx.send(f"Could not fetch data for {symbol}. Try again in a few minutes.")
            return

        # 2) ANALYSIS (fast)
        try:
            df = calculate_indicators(df)
            signals = get_signals(df)
            channel = detect_channel(df)
            panic = compute_panic_line(df, signals, channel)
            double_bottom = detect_double_bottom(df)
            structure = analyze_structure(df)
            print(f"[replay] analysis done for {symbol}")
        except Exception as e:
            print(f"[replay] analysis ERROR for {symbol}: {e}")
            await ctx.send(f"❌ Analysis error for {symbol}: {e}")
            return

        # 3) REAL SETUP
        try:
            real = find_real_setup(df, signals, channel, double_bottom, structure)
            print(f"[replay] find_real_setup done for {symbol}: buy={real['price']} date={real['date']}")
        except Exception as e:
            print(f"[replay] find_real_setup ERROR for {symbol}: {e}")
            last = df.iloc[-1]
            real = {
                'type': "Current setup (fallback)",
                'date': df.index[-1],
                'price': float(last['close']),
                'stop': float(signals['support_20']),
                'result_pct': 0.0,
                'current_price': float(last['close']),
            }

        buy_price = real['price']
        buy_date = real['date']
        stop = real['stop'] if real.get('stop') and real['stop'] < buy_price else buy_price * 0.95
        t1 = channel['ceiling'] if channel and channel['ceiling'] > buy_price else buy_price * 1.08
        t2 = buy_price * 1.13
        cur_price = real['current_price']
        result_pct = real['result_pct']
        ema50_val = signals.get('ema50')
        ema50_note = f"${ema50_val:.2f}" if ema50_val is not None and not pd.isna(ema50_val) else "N/A"

        setup = {
            'channel': channel,
            'panic': {'price': stop, 'label': 'Panic line'},
            'double_bottom': double_bottom if double_bottom and double_bottom.get('breakout') else None,
            'buy_point': {'date': buy_date, 'price': buy_price},
            'targets': [
                {'price': t1, 'label': 'T1', 'color': '#ff8800'},
                {'price': t2, 'label': 'T2', 'color': '#ff4444'},
            ]
        }

        # 4) CHART with timeout
        chart_buffer = None
        try:
            chart_buffer = await asyncio.wait_for(
                asyncio.to_thread(generate_replay_chart, df, symbol, timeframe, setup),
                timeout=12
            )
            print(f"[replay] chart generated for {symbol}: {'ok' if chart_buffer else 'None'}")
        except asyncio.TimeoutError:
            print(f"[replay] chart TIMEOUT for {symbol}")
        except Exception as e:
            print(f"[replay] chart ERROR for {symbol}: {e}")

        # 5) TEXT EMBED
        date_str = buy_date.strftime('%b %d, %Y') if hasattr(buy_date, 'strftime') else str(buy_date)[:10]
        embed = discord.Embed(title=f"📊 {symbol} - {timeframe.upper()} REPLAY", color=0x3498db, timestamp=datetime.now())
        embed.add_field(name="What happened", value=f"{real['type']}\nTrigger candle: {date_str}", inline=False)
        three_q = moe_three_questions(df, signals)
        embed.add_field(name="🧭 Moe's Three Questions (current)", value=three_q, inline=False)

        bullish_text = (
            f"**BUY:** ${buy_price:.2f} on {date_str}\n"
            f"**T1:** ${t1:.2f} ({(t1 - buy_price)/buy_price*100:+.1f}%) → sell 1/3, raise stop to entry\n"
            f"**T2:** ${t2:.2f} ({(t2 - buy_price)/buy_price*100:+.1f}%) → sell 1/3, trail rest\n"
            f"**Now:** ${cur_price:.2f} → **{result_pct:+.1f}%** since trigger candle"
        )
        embed.add_field(name="🟢 BULLISH OUTCOME (if it works)", value=bullish_text, inline=False)

        bearish_text = (
            f"**STOP / PANIC LINE:** ${stop:.2f} ({(stop - buy_price)/buy_price*100:+.1f}% from buy)\n"
            f"**If daily close below ${stop:.2f} → exit immediately.**\n"
            f"Loss if stopped: **{(stop - buy_price)/buy_price*100:+.1f}%**\n"
            f"Trend breaks if below 50 EMA ({ema50_note})\n"
            f"If wrong: don't hold through confirmation."
        )
        embed.add_field(name="🔴 BEARISH OUTCOME (if it fails)", value=bearish_text, inline=False)
        embed.set_footer(text="Real historical trigger candle. Educational only. Not financial advice.")

        if chart_buffer:
            file = discord.File(chart_buffer, filename='replay.png')
            embed.set_image(url='attachment://replay.png')
            await ctx.send(embed=embed, file=file)
        else:
            await ctx.send(embed=embed)
    except Exception as e:
        print(f"[replay] OUTER ERROR: {e}")
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# VERIFY
# ====================
@bot.command(name='verify')
async def verify(ctx, ticker: str, timeframe: str = 'daily'):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        symbol = normalize_symbol(ticker)
        is_crypto = '/' in symbol
        live_price = await get_stock_price(symbol)
        df = await fetch_ohlcv(symbol, timeframe)
        if df is None or df.empty:
            await ctx.send(f"Could not fetch data for {symbol}.")
            return
        bot_price = df['close'].iloc[-1]
        diff_pct = abs(live_price - bot_price) / live_price * 100 if live_price else 0
        embed = discord.Embed(
            title=f"🔍 Verify: {symbol} ({timeframe.upper()})",
            color=0x00ff00 if diff_pct < 1 else 0xffff00 if diff_pct < 3 else 0xff0000,
            timestamp=datetime.now()
        )
        embed.add_field(name="Live Price", value=f"${live_price:.2f}" if live_price else "N/A", inline=True)
        embed.add_field(name="Bot Price", value=f"${bot_price:.2f}", inline=True)
        embed.add_field(name="Difference", value=f"{diff_pct:.2f}%", inline=True)
        if diff_pct < 1:
            embed.add_field(name="✅ Status", value="Prices match – bot data is accurate.", inline=False)
        elif diff_pct < 3:
            embed.add_field(name="⚠️ Status", value="Minor difference – check after next candle close.", inline=False)
        else:
            embed.add_field(name="❌ Status", value="Large difference – data source may be stale.", inline=False)
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send(f"❌ Error: {str(e)}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# WATCHLIST
# ====================
@bot.command(name='add')
async def add_symbol(ctx, symbol):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        symbol = normalize_symbol(symbol.upper())
        watchlist = await load_watchlist()
        if '/' in symbol:
            if symbol not in watchlist['crypto']:
                watchlist['crypto'].append(symbol)
                if await save_watchlist(watchlist):
                    await ctx.send(f"✅ Added {symbol} to crypto watchlist.")
                else:
                    await ctx.send("❌ Could not save watchlist.")
            else:
                await ctx.send(f"{symbol} already in crypto watchlist.")
        else:
            if symbol not in watchlist['stocks']:
                watchlist['stocks'].append(symbol)
                if await save_watchlist(watchlist):
                    await ctx.send(f"✅ Added {symbol} to stocks watchlist.")
                else:
                    await ctx.send("❌ Could not save watchlist.")
            else:
                await ctx.send(f"{symbol} already in stocks watchlist.")
    finally:
        user_busy[ctx.author.id] = False

@bot.command(name='remove')
async def remove_symbol(ctx, symbol):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        symbol = normalize_symbol(symbol.upper())
        watchlist = await load_watchlist()
        removed = False
        if symbol in watchlist['stocks']:
            watchlist['stocks'].remove(symbol)
            removed = True
        if symbol in watchlist['crypto']:
            watchlist['crypto'].remove(symbol)
            removed = True
        if removed:
            if await save_watchlist(watchlist):
                await ctx.send(f"✅ Removed {symbol} from watchlist.")
            else:
                await ctx.send("❌ Could not save watchlist.")
        else:
            await ctx.send(f"{symbol} not found in watchlist.")
    finally:
        user_busy[ctx.author.id] = False

@bot.command(name='list')
async def list_watchlist(ctx):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        watchlist = await load_watchlist()
        stocks = ", ".join(watchlist['stocks']) if watchlist['stocks'] else "None"
        cryptos = ", ".join(watchlist['crypto']) if watchlist['crypto'] else "None"
        await ctx.send(f"**Stocks:** {stocks}\n**Crypto:** {cryptos}")
    finally:
        user_busy[ctx.author.id] = False

# ====================
# EVENT HANDLERS
# ====================
@bot.event
async def on_ready():
    print(f'{bot.user} has connected to Discord!')

@bot.event
async def on_message(message):
    if message.author == bot.user:
        return
    await bot.process_commands(message)

@bot.command(name='ping')
async def ping(ctx):
    if user_busy.get(ctx.author.id):
        return
    user_busy[ctx.author.id] = True
    try:
        await ctx.send('pong')
    finally:
        user_busy[ctx.author.id] = False

async def check_cancel(ctx):
    user_id = ctx.author.id
    if cancellation_flags.get(user_id, False):
        cancellation_flags[user_id] = False
        await ctx.send("🛑 Scan cancelled.")
        return True
    return False

@bot.command(name='stopscan')
async def stop_scan(ctx):
    cancellation_flags[ctx.author.id] = True
    await ctx.send("⏹️ Cancelling scan... (will stop after the current symbol)")

@bot.command(name='cancel')
async def cancel_scan(ctx):
    await stop_scan(ctx)

# ====================
# HELP
# ====================
@bot.command(name='help')
async def help_command(ctx):
    try:
        embed = discord.Embed(
            title="📚 5-13-50 Trading Bot Commands",
            description=(
                "All commands use the prefix `!`\n\n"
                "**⭐ START HERE**\n"
                "`!now` – **One-command dashboard**: regime + watchlist + sell signals + top pick chart\n"
                "`!hold` – **Track your positions**: `!hold add NVDA 136.84` · `!hold remove NVDA` · `!hold`\n"
                "`!replay SYMBOL [tf]` – **Visual example**: real historical trigger chart + bullish/bearish outcomes\n\n"
                "**SCAN & SIGNALS**\n"
                "`!score all [tf]` – Fast scan for candidates\n"
                "`!score SYMBOL [tf]` – Score a single symbol\n"
                "`!signals` – Multi-timeframe scan of entire watchlist\n"
                "`!signal SYMBOL` – Multi-timeframe report for a single symbol\n"
                "`!scan SYMBOL [tf]` – Detailed single-symbol scan + chart\n"
                "`!scan all [tf]` – Detailed scan of entire watchlist + charts\n\n"
                "**CONFIRMATION**\n"
                "`!confirm SYMBOL [tf]` – Full Moe-style breakdown + chart\n"
                "`!analyze SYMBOL [tf]` – Quick summary + chart\n\n"
                "**MARKET REGIME**\n"
                "`!regime` – Moe's 5-sign crash checklist + tripwires + stance + counter-argument\n"
                "`!tripwires` – Focused check on Moe's 3 tripwires\n\n"
                "**STRUCTURE & STRENGTH**\n"
                "`!structure SYMBOL [tf]` – BOS/CHoCH analysis + chart\n"
                "`!strength SYMBOL [tf]` – ADX, RSI, volume + chart\n\n"
                "**OPTIONS FLOW**\n"
                "`!flow TICKER` – Unusual options activity\n"
                "`!scanflow` – Scan watchlist for unusual options\n\n"
                "**EVENTS & VERIFY**\n"
                "`!upcoming TICKER` – Earnings, dividends, splits, expected move\n"
                "`!verify SYMBOL [tf]` – Cross-check live price vs bot\n\n"
                "**BACKTESTING**\n"
                "`!backtest SYMBOL [days=365]` – EMA crossover backtest\n\n"
                "**WATCHLIST**\n"
                "`!add SYMBOL` · `!remove SYMBOL` · `!list`\n\n"
                "**UTILITY**\n"
                "`!ping` · `!stopscan` / `!cancel` · `!help`\n\n"
                "**TIMEFRAMES:** 5min, 15min, 30min, 1h, 4h, daily, weekly (default = daily)\n\n"
                "💡 **Flow:** `!now` → `!score all daily` → `!confirm SYMBOL` → `!hold add SYMBOL ENTRY` → `!now` daily\n\n"
                "🪙 **Crypto:** `BTC`, `ETH`, `SOL`, `XRP`, `DOGE`, `PEPE`, `LINK` — auto-converts to `BTC/USD` etc."
            ),
            color=0x3498db
        )
        embed.set_footer(text="Use !help for this menu")
        await ctx.send(embed=embed)
    except Exception as e:
        await ctx.send("📚 Use !help for the command list.")
        print(f"Help command error: {e}")

# ====================
# MAIN
# ====================
async def main():
    asyncio.create_task(start_web_server())
    await bot.start(DISCORD_TOKEN)

if __name__ == '__main__':
    asyncio.run(main())
