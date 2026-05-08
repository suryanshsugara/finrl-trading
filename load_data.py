import pandas as pd
from sqlalchemy import create_engine
import time

DATA_PATH = "market_data.db"
TRAIN_START = "2021-02-15"
TRAIN_END   = "2021-03-01" # Short range for testing speed, adjust if needed

def test_load(use_chunks=False, use_order=True):
    print(f"\n--- Testing{' Chunks' if use_chunks else ' Full Load'} | Order By: {use_order} ---")
    engine = create_engine(f"sqlite:///{DATA_PATH}")
    
    order_clause = "ORDER BY date, tic" if use_order else ""
    query = f"""
        SELECT *
        FROM market_data
        WHERE date BETWEEN '{TRAIN_START}' AND '{TRAIN_END}'
        {order_clause}
    """
    
    start_time = time.time()
    try:
        if use_chunks:
            chunk_size = 100000
            chunks = []
            for chunk in pd.read_sql(query, engine, chunksize=chunk_size):
                chunks.append(chunk)
                print(f".", end="", flush=True)
            df = pd.concat(chunks)
        else:
            df = pd.read_sql(query, engine)
            
        duration = time.time() - start_time
        print(f"\nLoaded {len(df)} rows in {duration:.2f} seconds.")
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    # Test 1: Full load, small range
    test_load(use_chunks=False, use_order=True)
    
    # Test 2: Chunked load, small range
    test_load(use_chunks=True, use_order=True)

    # Test 3: No Order By (to see if sorting is the bottleneck)
    test_load(use_chunks=False, use_order=False)
