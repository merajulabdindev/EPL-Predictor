import pandas as pd
import numpy as np

# 1. Load your unified data
df = pd.read_csv('data/processed/master_data_v2.csv')

# 2. Handle the Last 3 Columns (User Suggestion: Mean Fill)
print("Filling missing betting odds with mean values...")
df['B365H'] = df['B365H'].fillna(df['B365H'].mean())
df['B365D'] = df['B365D'].fillna(df['B365D'].mean())
df['B365A'] = df['B365A'].fillna(df['B365A'].mean())

# 3. Create Cumulative Features (HTGS, ATGS, HTP, ATP, HTGD, ATGD)
# Note: Models cannot use current match HS/HST. We must use history.
def get_cumulative_stats(df):
    df = df.copy()
    teams = {}
    
    # New columns based on your "final_dataset.csv" requirement
    new_cols = {
        'HTGS': [], 'ATGS': [], # Goals Scored
        'HTGC': [], 'ATGC': [], # Goals Conceded
        'HTP': [], 'ATP': []    # Points
    }

    for i, row in df.iterrows():
        h, a, s = row['HomeTeam'], row['AwayTeam'], row['Season']
        
        # Reset if new team or new season
        for t in [h, a]:
            if t not in teams or teams[t]['season'] != s:
                teams[t] = {'gs': 0, 'gc': 0, 'pts': 0, 'season': s}
        
        # Capture stats BEFORE the match
        new_cols['HTGS'].append(teams[h]['gs'])
        new_cols['ATGS'].append(teams[a]['gs'])
        new_cols['HTGC'].append(teams[h]['gc'])
        new_cols['ATGC'].append(teams[a]['gc'])
        new_cols['HTP'].append(teams[h]['pts'])
        new_cols['ATP'].append(teams[a]['pts'])
        
        # Update stats AFTER the match for the next game
        h_pts = 3 if row['FTR'] == 'H' else (1 if row['FTR'] == 'D' else 0)
        a_pts = 3 if row['FTR'] == 'A' else (1 if row['FTR'] == 'D' else 0)
        
        teams[h]['gs'] += row['FTHG']; teams[h]['gc'] += row['FTAG']; teams[h]['pts'] += h_pts
        teams[a]['gs'] += row['FTAG']; teams[a]['gc'] += row['FTHG']; teams[a]['pts'] += a_pts

    for k, v in new_cols.items():
        df[k] = v
    return df

df = get_cumulative_stats(df)

# 4. Final Calculations (Differentials)
df['HTGD'] = df['HTGS'] - df['HTGC']
df['ATGD'] = df['ATGS'] - df['ATGC']
df['DiffPts'] = df['HTP'] - df['ATP']

# 5. Save the final processed file
df.to_csv('data/processed/final_model_ready_data.csv', index=False)
print("\n--- DATA PROCESSING COMPLETE ---")
print("1. Betting Odds filled with Mean.")
print("2. Cumulative stats (HTP, HTGS, etc.) generated.")
print("3. File ready: data/processed/final_model_ready_data.csv")