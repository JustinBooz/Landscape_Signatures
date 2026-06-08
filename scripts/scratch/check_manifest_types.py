import pandas as pd

MANIFEST_PATH = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/manifest.parquet"
df = pd.read_parquet(MANIFEST_PATH)
shard_df = df[df['embedding_file'] == "dataset-unified-004354.pt"]

print(f"Total rows for shard 4354: {len(shard_df)}")
print("DataFrame columns and dtypes:")
print(shard_df.dtypes)

print("\nSample rows where source is bing:")
bing_df = shard_df[shard_df['source'].str.contains('bing', na=False)]
print(f"Found {len(bing_df)} bing rows.")
if not bing_df.empty:
    sample_row = bing_df.iloc[0]
    print("\nFirst Bing Row Details:")
    for col in shard_df.columns:
        val = sample_row[col]
        print(f"  {col}: {repr(val)} (type: {type(val)})")
else:
    print("No bing rows found!")
