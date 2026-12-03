import sqlite3
import pandas as pd

con = sqlite3.connect("data/tataplay.db")
text = open("sql/queries.sql").read()
queries = [q for q in text.split(";") if q.strip()]

for i, q in enumerate(queries, 1):
    df = pd.read_sql_query(q, con)
    print(f"--- Q{i}: {len(df)} rows ---")
    print(df.head(10))
con.close()


