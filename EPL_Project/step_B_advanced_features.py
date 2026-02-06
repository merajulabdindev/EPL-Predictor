import pandas as pd
import numpy as np

# 1. Load your master data
df = pd.read_csv('data/processed/master_data_v2.csv')

# 2. Fill betting odds with mean (as you suggested)
for col in ['B365H', 'B365D', 'B365A']:
    df[col] = df[col].fillna(df[col].mean())

# 3. Create the Complex Features (Form, Streaks, Points)
def get_advanced_stats(df):
    df = df.copy()
    teams = {}
    
    # Store all new feature lists
    res = {k: [] for k in ['HTGS','ATGS','HTGC','ATGC','HTP','ATP','HTGD','ATGD','DiffPts','HTFormPts','ATFormPts']}
    
    for i, row in df.iterrows():
        h, a, s = row['HomeTeam'], row['AwayTeam'], row['Season']
        
        # Initialize team if new season
        for t in [h, a]:
            if t not in teams or teams[t]['season'] != s:
                teams[t] = {'gs':0, 'gc':0, 'pts':0, 'season':s, 'results':[]}
        
        # 1. Capture Stats BEFORE Match
        res['HTGS'].append(teams[h]['gs']); res['ATGS'].append(teams[a]['gs'])
        res['HTGC'].append(teams[h]['gc']); res['ATGC'].append(teams[a]['gc'])
        res['HTP'].append(teams[h]['pts']); res['ATP'].append(teams[a]['pts'])
        res['HTGD'].append(teams[h]['gs'] - teams[h]['gc'])
        res['ATGD'].append(teams[a]['gs'] - teams[a]['gc'])
        res['DiffPts'].append(teams[h]['pts'] - teams[a]['pts'])
        
        # 2. Calculate Form Points (Last 5 games)
        res['HTFormPts'].append(sum(teams[h]['results'][-5:]))
        res['ATFormPts'].append(sum(teams[a]['results'][-5:]))
        
        # 3. Update Stats AFTER Match
        h_pts = 3 if row['FTR'] == 'H' else (1 if row['FTR'] == 'D' else 0)
        a_pts = 3 if row['FTR'] == 'A' else (1 if row['FTR'] == 'D' else 0)
        
        teams[h]['gs'] += row['FTHG']; teams[h]['gc'] += row['FTAG']; teams[h]['pts'] += h_pts; teams[h]['results'].append(h_pts)
        teams[a]['gs'] += row['FTAG']; teams[a]['gc'] += row['FTHG']; teams[a]['pts'] += a_pts; teams[a]['results'].append(a_pts)

    for k, v in res.items(): df[k] = v
    return df

df = get_advanced_stats(df)

# Create Binary Target (H vs NH) for higher accuracy as per your final_dataset
df['FTR_Binary'] = df['FTR'].apply(lambda x: 'H' if x == 'H' else 'NH')

df.to_csv('data/processed/final_model_ready_data.csv', index=False)
print("Step B Complete: Advanced features created!")