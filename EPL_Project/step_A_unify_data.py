import pandas as pd
import glob
import os

# 1. Setup paths
input_path = 'data/raw/'
output_path = 'data/processed/'
os.makedirs(output_path, exist_ok=True)

# 2. Define the Columns requested by your instructor + standard ones
target_cols = [
    'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 
    'Referee', 'HS', 'AS', 'HST', 'AST', 
    'B365H', 'B365D', 'B365A'
]

# 3. Find all 22 CSV files
all_files = glob.glob(os.path.join(input_path, "*.csv"))
all_files.sort()
combined_list = []

print(f"Starting Unification of {len(all_files)} files...")

for file in all_files:
    season = os.path.basename(file).replace('.csv', '')
    df = pd.read_csv(file, encoding='latin1')
    
    # Check which of our target columns exist in THIS specific file
    available = [col for col in target_cols if col in df.columns]
    
    # Filter the dataframe to only those columns
    df_filtered = df[available].copy()
    
    # Add the Season label for tracking
    df_filtered['Season'] = season
    
    combined_list.append(df_filtered)
    print(f"✓ Unified: {season} (Found {len(available)} of {len(target_cols)} target columns)")

# 4. Final Merge
# This will 'stack' them and create empty cells (NaN) for missing stats in early years
master_df = pd.concat(combined_list, ignore_index=True)

# Clean up Dates
master_df['Date'] = pd.to_datetime(master_df['Date'], dayfirst=True, errors='coerce')
master_df = master_df.sort_values(by='Date').reset_index(drop=True)

# 5. Save the Comprehensive Master File
master_df.to_csv(os.path.join(output_path, 'master_data_v2.csv'), index=False)

print("\n--- STEP A (v2) COMPLETE ---")
print(f"Total Matches: {len(master_df)}")
print(f"Columns Included: {list(master_df.columns)}")
print(f"File saved to: data/processed/master_data_v2.csv")