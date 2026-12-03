import sqlite3
import pandas as pd

con = sqlite3.connect("data/tataplay.db")
q2 = pd.read_sql_query(open("sql/queries.sql").read().split(";")[1], con)
print(len(q2), (q2["tenure_months"] == 0).sum())