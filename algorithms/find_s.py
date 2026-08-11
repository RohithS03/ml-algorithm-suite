import os
import pandas as pd

def run():
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets', 'sky_data.csv')
    df = pd.read_csv(csv_path)
    print("\n--- FIND-S CONCEPT LEARNING ALGORITHM ---")
    print(df)
    attributes = df.columns[:-1]
    target = df.columns[-1]
    hypothesis = ['?'] * len(attributes)
    for i, row in df.iterrows():
        if row[target].lower() == 'yes':
            for j in range(len(attributes)):
                if hypothesis[j] == '?': hypothesis[j] = row[attributes[j]]
                elif hypothesis[j] != row[attributes[j]]: hypothesis[j] = '?'
    print("\nFinal Target Hypothesis:", hypothesis)
