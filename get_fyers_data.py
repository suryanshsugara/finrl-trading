import time
import pandas as pd
from datetime import datetime, timedelta
from fyers_apiv3 import fyersModel

# ==========================================
# ⬇️ USER CONFIGURATION ⬇️
# ==========================================

# 1. Credentials
client_id = "IDJWVOUROL-100"  
secret_key = "00PJUDFDWZ" 
redirect_uri = "https://trade.fyers.in/api-login/redirect-uri/index.html"

# 2. Date Range (Last 5 Years)
end_date_str = "2026-02-15"  # Today
start_date_str = "2021-02-15" # 5 Years ago

# 3. List of 40 Companies
company_list = [
    "NSE:RELIANCE-EQ", "NSE:TCS-EQ", "NSE:HDFCBANK-EQ", "NSE:INFY-EQ", "NSE:ICICIBANK-EQ",
    "NSE:SBIN-EQ", "NSE:BHARTIARTL-EQ", "NSE:ITC-EQ", "NSE:KOTAKBANK-EQ", "NSE:LICI-EQ",
    "NSE:LT-EQ", "NSE:HINDUNILVR-EQ", "NSE:AXISBANK-EQ", "NSE:BAJFINANCE-EQ", "NSE:MARUTI-EQ",
    "NSE:ASIANPAINT-EQ", "NSE:TITAN-EQ", "NSE:SUNPHARMA-EQ", "NSE:TATAMOTORS-EQ", "NSE:ULTRACEMCO-EQ",
    "NSE:POWERGRID-EQ", "NSE:NTPC-EQ", "NSE:M&M-EQ", "NSE:JSWSTEEL-EQ", "NSE:TATASTEEL-EQ",
    "NSE:WIPRO-EQ", "NSE:HCLTECH-EQ", "NSE:ADANIENT-EQ", "NSE:ADANIPORTS-EQ", "NSE:COALINDIA-EQ",
    "NSE:ONGC-EQ", "NSE:BPCL-EQ", "NSE:DIVISLAB-EQ", "NSE:DRREDDY-EQ", "NSE:CIPLA-EQ",
    "NSE:EICHERMOT-EQ", "NSE:HEROMOTOCO-EQ", "NSE:INDUSINDBK-EQ", "NSE:GRASIM-EQ", "NSE:BRITANNIA-EQ"
]

# ==========================================
# ⬆️ LOGIC STARTS HERE ⬆️
# ==========================================

def login_and_get_token():
    """Handles login and returns access token."""
    session = fyersModel.SessionModel(
        client_id=client_id,
        secret_key=secret_key,
        redirect_uri=redirect_uri,
        response_type="code",
        grant_type="authorization_code"
    )
    generate_token_url = session.generate_authcode()
    print("\n" + "="*50)
    print("🚀 ACTION REQUIRED: LOGIN")
    print("="*50)
    print(generate_token_url)
    print("\nCopy the 'auth_code' from the URL after login.")
    
    auth_code = input("Paste Auth Code here: ")
    session.set_token(auth_code)
    response = session.generate_token()
    return response["access_token"]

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
        else:
            return []
    except Exception as e:
        print(f"  ⚠️ Error fetching chunk {start} to {end}: {e}")
        return []

def get_5_year_data(fyers, symbol, start_str, end_str):
    """Loops through dates in 30-day chunks to get full history."""
    all_candles = []
    
    # Convert strings to datetime objects
    current_start = datetime.strptime(start_str, "%Y-%m-%d")
    final_end = datetime.strptime(end_str, "%Y-%m-%d")
    
    print(f"\n📥 Fetching 5 years for: {symbol} (Please wait...)")
    
    # Loop until we reach the end date
    while current_start < final_end:
        # Define chunk end (30 days later)
        current_end = current_start + timedelta(days=30)
        
        # Ensure we don't go past today
        if current_end > final_end:
            current_end = final_end
            
        # Convert back to string for API
        s_date = current_start.strftime("%Y-%m-%d")
        e_date = current_end.strftime("%Y-%m-%d")
        
        # Fetch Data
        chunk = fetch_history_chunk(fyers, symbol, s_date, e_date)
        if chunk:
            all_candles.extend(chunk)
            print(f"   🔹 Got data: {s_date} -> {e_date} | Rows: {len(chunk)}")
        else:
            print(f"   🔸 No data: {s_date} -> {e_date}")
            
        # Move to next chunk
        current_start = current_end + timedelta(days=1)
        time.sleep(0.2) # Rate limit protection

    return all_candles

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    try:
        # Login
        token = login_and_get_token()
        fyers = fyersModel.FyersModel(client_id=client_id, token=token, log_path="")

        # Loop through all companies
        for company in company_list:
            raw_data = get_5_year_data(fyers, company, start_date_str, end_date_str)
            
            if raw_data:
                # Convert to DataFrame
                df = pd.DataFrame(raw_data, columns=['epoch', 'open', 'high', 'low', 'close', 'volume'])
                
                # Convert Epoch to Date
                df['date'] = pd.to_datetime(df['epoch'], unit='s').dt.tz_localize('UTC').dt.tz_convert('Asia/Kolkata')
                df.drop(columns=['epoch'], inplace=True)
                
                # Remove duplicates (overlapping chunks)
                df.drop_duplicates(subset=['date'], inplace=True)
                df.sort_values(by='date', inplace=True)
                
                # Save
                clean_name = company.split(':')[1].replace("-EQ", "")
                filename = f"{clean_name}_5year_data.csv"
                df.to_csv(filename, index=False)
                print(f"✅ SAVED: {filename} (Total Rows: {len(df)})")
            else:
                print(f"❌ Failed to get data for {company}")

        print("\n🎉 MISSION ACCOMPLISHED: All 5-year files downloaded!")

    except Exception as e:
        print(f"\n❌ Critical Error: {e}")