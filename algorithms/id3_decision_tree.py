import os
import pandas as pd
from pprint import pprint
from sklearn.feature_selection import mutual_info_classif

def id3(df, target, attr_names):
    from collections import Counter
    cnt = Counter(df[target])
    if len(cnt) == 1: return next(iter(cnt))
    if df.empty or not attr_names: return None
    gainz = mutual_info_classif(df[attr_names], df[target], discrete_features=True)
    idx = gainz.tolist().index(max(gainz))
    best_attr = attr_names[idx]
    tree = {best_attr: {}}
    rem_attrs = [i for i in attr_names if i != best_attr]
    for val, subset in df.groupby(best_attr):
        tree[best_attr][val] = id3(subset, target, rem_attrs)
    return tree

def run():
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets', 'playtennis.csv')
    df = pd.read_csv(csv_path)
    print("\n--- ID3 DECISION TREE CLASSIFIER ---")
    attrs = df.columns.tolist()
    attrs.remove("PlayTennis")
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes("object"):
        df_encoded[col], _ = df_encoded[col].factorize()
    tree = id3(df_encoded, "PlayTennis", attrs)
    pprint(tree)
