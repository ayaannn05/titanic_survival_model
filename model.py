import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = sns.load_dataset('titanic')

# print(df.columns)
# print(df.info())
df.drop(['deck', 'embark_town', 'alive','who','class','adult_male'], axis=1, inplace=True)
df['age'] = df['age'].fillna(df['age'].mean())
df.dropna(subset=['embarked'], inplace=True)

print(df.info())

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['sex'] = le.fit_transform(df['sex'])
df['embarked'] = le.fit_transform(df['embarked'])
df = df.astype(int)
print(df.head())