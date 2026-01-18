import pandas as pd

train = pd.read_csv("data/train_preprocess_ori.tsv", sep="\t")
valid = pd.read_csv("data/valid_preprocess.tsv", sep="\t")

print("TRAIN COLUMNS:", train.columns)
print(train.head())

print("\nVALID COLUMNS:", valid.columns)
print(valid.head())
