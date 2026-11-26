import pandas as pd
df = pd.read_csv('Report2csv.csv')
print("Shape:", df.shape)
print("Columns:", list(df.columns))

# Keep features and target as a DataFrame (list inside brackets)
cols_to_keep = ['votes_up', 'author_playtime_forever', 'price']
df_filtered = df[cols_to_keep].dropna().copy()
#prints out
print("Filtered shape:", df_filtered.shape)
print(df_filtered.head())

