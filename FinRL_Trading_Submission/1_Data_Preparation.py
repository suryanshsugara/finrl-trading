import os
import time
import pandas as pd
from datetime import datetime, timedelta
from fyers_apiv3 import fyersModel
from sqlalchemy import create_engine, text
import config

# ==========================================
# 📂 DATA PREPARATION PIPELINE
# ==========================================

def login_to_fyers():
    """Handles login and returns fyersModel instance."""
    session = fyersModel.SessionModel(
        client_id=config.CLIENT_ID,
        secret_key=config.SECRET_KEY,
        redirect_uri=config.REDIRECT_URI,
        response_type="code",
        grant_type="authorization_code"
    )
    generate_token_url = session.generate_authcode()
    print("\n" + "="*50)
    print("🚀 FYERS LOGIN REQUIRED")
    print("="*50)
    print(f"Visit: {generate_token_url}")
    print("\nCopy the 'auth_code' from the URL after login.")
    
    auth_code = input("Paste Auth Code here: ")
    session.set_token(auth_code)
    response = session.generate_token()
    token = response["access_token"]
    return fyersModel.FyersModel(client_id=config.CLIENT_ID, token=token, log_path="")

def fetch_history_chunk(fyers, symbol, start, end):
    """Fetches a small chunk of data (max 30-60 days)."""
    data_params = {
        "symbol": symbol,
        "resolution": "1",  # 1 Minute
        "date_format": "1", 
        "range_from": start,
        "range_to": end,
        "cont_flag": "1"
    }
    try:
        response = fyers.history(data_params)
        if response.get('s') == 'ok':
            return response['candles']
        return []
    except Exception as e:
        print(f"  ⚠️ Error fetching {symbol}: {e}")
        return []

def collect_stock_data(fyers, symbol, start_str, end_str):
    """Loops through dates in 30-day chunks to get full history."""
    all_candles = []
    current_start = datetime.strptime(start_str, "%Y-%m-%d")
    final_end = datetime.strptime(end_str, "%Y-%m-%d")
    
    print(f"\n📥 Fetching: {symbol}")
    while current_start < final_end:
        current_end = current_start + timedelta(days=30)
        if current_end > final_end: current_end = final_end
            
        s_date = current_start.strftime("%Y-%m-%d")
        e_date = current_end.strftime("%Y-%m-%d")
        
        chunk = fetch_history_chunk(fyers, symbol, s_date, e_date)
        if chunk:
            all_candles.extend(chunk)
            print(f"   🔹 Got data: {s_date} -> {e_date} | Rows: {len(chunk)}")
            
        current_start = current_end + timedelta(days=1)
        time.sleep(0.2) 

    if all_candles:
        df = pd.DataFrame(all_candles, columns=['epoch', 'open', 'high', 'low', 'close', 'volume'])
        df['date'] = pd.to_datetime(df['epoch'], unit='s').dt.tz_localize('UTC').dt.tz_convert('Asia/Kolkata')
        df.drop(columns=['epoch'], inplace=True)
        df.drop_duplicates(subset=['date'], inplace=True)
        df.sort_values(by='date', inplace=True)
        
        os.makedirs(config.DATA_DIR, exist_ok=True)
        clean_name = symbol.split(':')[1].replace("-EQ", "")
        filename = os.path.join(config.DATA_DIR, f"{clean_name}_data.csv")
        df.to_csv(filename, index=False)
        print(f"✅ SAVED: {filename}")
        return filename
    return None

def merge_to_sqlite():
    """Merges all CSV files in data/ into a single SQLite database."""
    print("\n" + "="*50)
    print("🔄 MERGING DATA INTO DATABASE")
    print("="*50)
    
    engine = create_engine(f"sqlite:///{config.DB_NAME}")
    all_files = [f for f in os.listdir(config.DATA_DIR) if f.endswith('.csv')]
    
    total_rows = 0
    for filename in all_files:
        try:
            ticker = filename.replace("_data.csv", "")
            df = pd.read_csv(os.path.join(config.DATA_DIR, filename))
            df['tic'] = ticker
            df['date'] = pd.to_datetime(df['date'])
            df.sort_values(by=['tic', 'date'], inplace=True)
            
            df.to_sql("market_data", engine, if_exists='append', index=False)
            total_rows += len(df)
            print(f"   🔹 Merged: {ticker} ({len(df)} rows)")
        except Exception as e:
            print(f"   ⚠️ Error merging {filename}: {e}")

    with engine.connect() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_tic ON market_data(tic);"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_date ON market_data(date);"))

    print(f"\n✅ DATABASE BUILD COMPLETE. Total Rows: {total_rows}")

if __name__ == "__main__":
    # 1. Login
    # fyers = login_to_fyers() 
    
    # 2. Collect Data (Iterate through tickers in config)
    # for ticker in config.TICKER_LIST:
    #     collect_stock_data(fyers, ticker, "2021-01-13", "2026-01-13")
    
    # 3. Merge
    # merge_to_sqlite()
    
    print("\n⚠️ NOTE: This script is for demonstration of the pipeline.")
    print("Uncomment the sections in __main__ to run the full collection.")
