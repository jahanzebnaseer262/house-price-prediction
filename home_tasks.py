import pandas as pd

df = pd.DataFrame({
    'city': [
        'Karachi',
        'Lahore',
        'Islamabad',
        'Peshawar',
        'Karachi',
        'Lahore'
    ]
})

df1=pd.get_dummies(df)
df2=pd.get_dummies(df,drop_first=True)

# print(df1)
print(df2)
