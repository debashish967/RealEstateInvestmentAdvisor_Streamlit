import pandas as pd

print("Reading India_housing_Prices.csv ... please wait ...")
df = pd.read_csv("India_housing_Prices.csv")

print("Compressing to India_housing_Prices.csv.gz ...")
df.to_csv("India_housing_Prices.csv.gz", index=False, compression="gzip")

print("✔ Compression completed successfully!")
