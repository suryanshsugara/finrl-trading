# ==========================================
# 📊 SHARED CONFIGURATION
# ==========================================

# 1. API Credentials (FYERS)
CLIENT_ID = "ENTER YOUR CLIENT ID"
SECRET_KEY = "ENTER YOUR SECRET KEY"
REDIRECT_URI = "https://trade.fyers.in/api-login/redirect-uri/index.html"

# 2. Project Paths
DATA_DIR = "./data"
DB_NAME = "market_data.db"
TRAINED_MODEL_DIR = "./trained_models"
LOG_DIR = "./logs"

# 3. Ticker List (Top 40 NSE Companies)
TICKER_LIST = [
    "NSE:RELIANCE-EQ", "NSE:TCS-EQ", "NSE:HDFCBANK-EQ", "NSE:INFY-EQ", "NSE:ICICIBANK-EQ",
    "NSE:SBIN-EQ", "NSE:BHARTIARTL-EQ", "NSE:ITC-EQ", "NSE:KOTAKBANK-EQ", "NSE:LICI-EQ",
    "NSE:LT-EQ", "NSE:HINDUNILVR-EQ", "NSE:AXISBANK-EQ", "NSE:BAJFINANCE-EQ", "NSE:MARUTI-EQ",
    "NSE:ASIANPAINT-EQ", "NSE:TITAN-EQ", "NSE:SUNPHARMA-EQ", "NSE:TATAMOTORS-EQ", "NSE:ULTRACEMCO-EQ",
    "NSE:POWERGRID-EQ", "NSE:NTPC-EQ", "NSE:M&M-EQ", "NSE:JSWSTEEL-EQ", "NSE:TATASTEEL-EQ",
    "NSE:WIPRO-EQ", "NSE:HCLTECH-EQ", "NSE:ADANIENT-EQ", "NSE:ADANIPORTS-EQ", "NSE:COALINDIA-EQ",
    "NSE:ONGC-EQ", "NSE:BPCL-EQ", "NSE:DIVISLAB-EQ", "NSE:DRREDDY-EQ", "NSE:CIPLA-EQ",
    "NSE:EICHERMOT-EQ", "NSE:HEROMOTOCO-EQ", "NSE:INDUSINDBK-EQ", "NSE:GRASIM-EQ", "NSE:BRITANNIA-EQ"
]

# 4. Technical Indicators
INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30", 
    "cci_30", "dx_30", "close_30_sma", "close_60_sma"
]

# 5. Timelines
# Stage 1: Initial Training
STAGE1_START = "2021-01-13"
STAGE1_END = "2026-01-13"

# Stage 2: Refinement
STAGE2_TRAIN_START = "2021-01-01"
STAGE2_TRAIN_END   = "2024-12-31"
STAGE2_TEST_START  = "2025-01-01"
STAGE2_TEST_END    = "2026-12-31"
