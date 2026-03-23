import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('data/Sleep_health_and_lifestyle_dataset.csv')

le = LabelEncoder()
df['BMI Category'] = le.fit_transform(df['BMI Category'])
print('BMI Category Encoding:')
for i, cat in enumerate(le.classes_):
    print(f'{cat}: {i}')

le2 = LabelEncoder()
df['Occupation'] = le2.fit_transform(df['Occupation'])
print('\nOccupation Encoding (sample):')
for i, occ in enumerate(le2.classes_[:5]):
    print(f'{occ}: {i}')
