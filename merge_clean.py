import glob
import os
import pandas as pd

# 1. Merge all Premier League CSVs
all_files = glob.glob(os.path.join('data', '*.csv'))
df_list = []

for file in all_files:
	df = pd.read_csv(file, encoding='unicode_escape')
	df_list.append(df)

merged_df = pd.concat(df_list, ignore_index=True)

# 2. Clean Dates (Formats change across 20 years of data)
# dayfirst=True handles UK date formats (DD/MM/YY or DD/MM/YYYY)
merged_df['Date'] = pd.to_datetime(merged_df['Date'], dayfirst=True, format='mixed')

# 3. Clean Missing Values
# Drop rows where a match hasn't happened or critical data is entirely missing
merged_df = merged_df.dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])

# 4. Standardize Team Names (Optional but recommended)
# Example: Ensure "Man United" and "Man Utd" are treated as the same team
merged_df['HomeTeam'] = merged_df['HomeTeam'].str.strip()
merged_df['AwayTeam'] = merged_df['AwayTeam'].str.strip()

# Save the final cleaned dataset
merged_df.sort_values(by='Date', inplace=True)
merged_df.to_csv('merged_premier_league_data.csv', index=False)
print(f"Successfully merged and cleaned {len(merged_df)} matches.")
