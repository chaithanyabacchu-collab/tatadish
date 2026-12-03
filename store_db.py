import sqlite3
import pandas as pd

con = sqlite3.connect("data/tataplay.db")

for name in ["subscribers", "recharges", "plans"]:
    df = pd.read_csv(f"data/clean/{name}.csv")
    df.to_sql(name, con, if_exists="replace", index=False)
    print(name, df.shape)

con.close()