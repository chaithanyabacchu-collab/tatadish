import pandas as pd

files = ["data/raw/subscribers.csv",
         "data/raw/recharges.csv"
         ]


for file in files:
    print("\n" + "="*50)
    print("FILE:", file)
    print("="*50)

    df = pd.read_csv(file, dtype=str)
    df=df.replace(r'^\s*$', pd.NA,regex=True)
    
    print("Shape:", df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nMissing percentage:")
    print(df.isnull().mean() * 100)

    print("\nDuplicate rows:")
    print(df.duplicated().sum())