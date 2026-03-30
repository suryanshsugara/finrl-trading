import sqlite3
import pandas as pd

DB_PATH = "market_data.db"

try:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Get table info
    print("--- Table Info ---")
    cursor.execute("PRAGMA table_info(market_data);")
    columns = cursor.fetchall()
    for col in columns:
        print(col)

    # Get indices
    print("\n--- Indices ---")
    cursor.execute("PRAGMA index_list(market_data);")
    indices = cursor.fetchall()
    for idx in indices:
        print(idx)
        # Get index info
        cursor.execute(f"PRAGMA index_info({idx[1]});")
        print(cursor.fetchall())

    # Get row count
    print("\n--- Row Count ---")
    cursor.execute("SELECT count(*) FROM market_data")
    print(f"Total rows: {cursor.fetchone()[0]}")

    # Check date range
    print("\n--- Date Range ---")
    cursor.execute("SELECT min(date), max(date) FROM market_data")
    print(f"Date range: {cursor.fetchone()}")

    conn.close()

except Exception as e:
    print(f"Error: {e}")
