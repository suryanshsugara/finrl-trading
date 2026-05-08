import pandas as pd
import os
from sqlalchemy import create_engine, text

# ==========================================
# ⬇️ CONFIGURATION ⬇️
# ==========================================
folder_path = "./New Data"
db_name = "market_data.db"
table_name = "market_data"
# ==========================================

# 40 Companies (for validation if needed)
company_list = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "SBIN", "BHARTIARTL", "ITC", "KOTAKBANK", "LICI",
    "LT", "HINDUNILVR", "AXISBANK", "BAJFINANCE", "MARUTI",
    "ASIANPAINT", "TITAN", "SUNPHARMA", "TATAMOTORS", "ULTRACEMCO",
    "POWERGRID", "NTPC", "M&M", "JSWSTEEL", "TATASTEEL",
    "WIPRO", "HCLTECH", "ADANIENT", "ADANIPORTS", "COALINDIA",
    "ONGC", "BPCL", "DIVISLAB", "DRREDDY", "CIPLA",
    "EICHERMOT", "HEROMOTOCO", "INDUSINDBK", "GRASIM", "BRITANNIA"
]

def merge_to_database():

    if not os.path.exists(folder_path):
        print(f"❌ Folder '{folder_path}' does not exist.")
        return

    all_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]

    if not all_files:
        print("❌ No CSV files found.")
        return

    print(f"📂 Found {len(all_files)} files. Inserting into database...")

    # Create SQLite engine
    engine = create_engine(f"sqlite:///{db_name}")

    total_rows = 0
    inserted_companies = set()

    for filename in all_files:
        try:
            file_path = os.path.join(folder_path, filename)
            df = pd.read_csv(file_path)

            ticker_name = filename.split('_')[0]
            df['tic'] = ticker_name

            # Ensure proper date format
            df['date'] = pd.to_datetime(df['date'])

            # Sort before inserting
            df.sort_values(by=['tic', 'date'], inplace=True)

            # Append to database
            df.to_sql(table_name, engine, if_exists='append', index=False)

            total_rows += len(df)
            inserted_companies.add(ticker_name)

            print(f"   🔹 Inserted: {ticker_name} ({len(df)} rows)")

        except Exception as e:
            print(f"   ⚠️ Error processing {filename}: {e}")

    # Create indexes for performance
    with engine.connect() as conn:
        conn.execute(text(f"CREATE INDEX IF NOT EXISTS idx_tic ON {table_name}(tic);"))
        conn.execute(text(f"CREATE INDEX IF NOT EXISTS idx_date ON {table_name}(date);"))

    print("\n" + "="*50)
    print("✅ DATABASE BUILD COMPLETE")
    print(f"📊 Total Rows Inserted: {total_rows}")
    print(f"🏢 Unique Companies Inserted: {len(inserted_companies)}")
    print(f"💾 Database File: {db_name}")
    print("="*50)


if __name__ == "__main__":
    merge_to_database()
