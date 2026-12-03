import sqlite3

con = sqlite3.connect("data/tataplay.db")

print("Recharge statuses:")
print(con.execute(
    "SELECT DISTINCT status FROM recharges"
).fetchall())

print("\nSubscriber TP00010:")
print(con.execute(
    "SELECT subscriber_id, COUNT(*) FROM recharges "
    "WHERE subscriber_id = 'TP00010' GROUP BY subscriber_id"
).fetchall())

print("\nSubscriber IDs containing 00010:")
print(con.execute(
    "SELECT DISTINCT subscriber_id FROM recharges "
    "WHERE subscriber_id LIKE '%00010%'"
).fetchall())

con.close()