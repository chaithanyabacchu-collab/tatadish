
import pandas as pd

# Read the original raw subscriber dataset
df = pd.read_csv("data/raw/subscribers.csv")

print("Original rows:", len(df))

# Remove exact duplicate rows
df = df.drop_duplicates()

# Remove extra spaces from text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Standardise city names
city_map = {
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "delhi": "Delhi", "new delhi": "Delhi",
    "chennai": "Chennai", "madras": "Chennai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}
df["city"] = df["city"].str.strip().str.lower().map(city_map)
print(df["city"].isna().sum())  # must be 0

# Standardise auto_renew values
df["auto_renew"] = (
    df["auto_renew"]
    .str.lower()
    .map({"yes": "Y", "no": "N", "y": "Y", "n": "N"})
)

# Convert age to numeric
df["age"] = pd.to_numeric(df["age"], errors="coerce")

# Ages outside 18–100 become missing
df.loc[~df["age"].between(10, 100), "age"] = pd.NA

# Create clean folder if it does not exist
import os
os.makedirs("data/clean", exist_ok=True)

# Save cleaned dataset separately
df.to_csv("data/clean/subscribers.csv", index=False)

print("\nCleaning completed!")
print("Clean rows:", len(df))
print("Duplicate rows remaining:", df.duplicated().sum())
print("Missing ages:", df["age"].isna().sum())
print("Cleaned file saved to data/clean/subscribers.csv")
