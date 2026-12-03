import sqlite3
import pandas as pd

con = sqlite3.connect("data/tataplay.db")
q3 = pd.read_sql_query(open("sql/queries.sql").read().split(";")[2], con)
print(q3[q3["rnk"] == 1].groupby("city").size())
print(q3[q3["city"] == "Kolkata"].head(4))