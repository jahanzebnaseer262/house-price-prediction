import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import RobustScaler
import category_encoders as ce

# Load both datasets
# df1 = pd.read_csv("data/raw/zameen-property-data.csv")
df2 = pd.read_csv("data/raw/zameen-updated.csv")

# Inspect the first dataset
# print("FIRST DATASET")
# print(df1.head())
# print(df1.shape)
# print(df1.info())
# print(df1.columns)

# Inspect the second dataset
# print("\nSECOND DATASET")
# print(df2.head())
# print(df2.shape)
# print(df2.info())
# print(df2.columns)

# Check property purposes
# print(df2['purpose'].value_counts())

# # Check property types
# print(df2['property_type'].value_counts())

# # Check numerical columns
# print(df2[['price', 'Area Size', 'bedrooms', 'baths']].describe())

# # Check missing values
# print(df2.isnull().sum())

# # Check duplicate rows
# print("Duplicate rows:", df2.duplicated().sum())

# Count properties with zero prices
# print("Zero prices:", (df2['price'] == 0).sum())

# # Check area measurement units
# print("\nArea Types:")
# print(df2['Area Type'].value_counts())

# # Check properties in each city
# print("\nCities:")
# print(df2['city'].value_counts())

# # Check properties with unusually high bedrooms
# print("\nBedrooms above 10:")
# print((df2['bedrooms'] > 10).sum())

# # Check properties with unusually high bathrooms
# print("\nBathrooms above 10:")
# print((df2['baths'] > 10).sum())

# # Check properties with zero area
# print("\nZero area:", (df2['Area Size'] == 0).sum())

# Select useful columns for investigation
# columns = [
#     'property_type', 'city', 'price',
#     'Area Type', 'Area Size',
#     'bedrooms', 'baths', 'purpose'
# ]

# # Properties with zero price
# print("\nPROPERTIES WITH ZERO PRICE")
# print(df2[df2['price'] == 0][columns])

# # Properties with zero area
# print("\nPROPERTIES WITH ZERO AREA")
# print(df2[df2['Area Size'] == 0][columns])

# # Properties with more than 10 bedrooms
# print("\nPROPERTIES WITH MORE THAN 10 BEDROOMS")
# print(
#     df2[df2['bedrooms'] > 10][columns]
#     .head(15)
# )

# # Properties with more than 10 bathrooms
# print("\nPROPERTIES WITH MORE THAN 10 BATHROOMS")
# print(df2[df2['baths'] > 10][columns])


# 1. Select only properties for sale
sale_df = df2[df2['purpose'] == 'For Sale'].copy()

# # 2. Check the new dataset size
# print("Sale dataset shape:", sale_df.shape)

# # 3. Examine selling price statistics
# print("\nSelling price statistics:")
# print(sale_df['price'].describe())

# # 4. Check the dates
# print("\nDate range:")
# print(sale_df['date_added'].min())
# print(sale_df['date_added'].max())

# # 5. Investigate properties with the highest bathroom counts
# print("\nHighest bathroom counts:")
# print(
#     sale_df.nlargest(10, 'baths')[
#         ['property_type', 'city', 'price',
#          'Area Type', 'Area Size', 'bedrooms', 'baths']
#     ]
# )
# Karachi_houses=sale_df[sale_df['city']=='Karachi']
# print(Karachi_houses[Karachi_houses['price']>1000000])

# plt.figure(figsize=(10, 5))

# plt.hist(sale_df['price'], bins=50)

# plt.xlabel('Price')
# plt.ylabel('Number of Properties')
# plt.title('Distribution of House Prices')

# plt.show()

# Calculate the 99th percentile
upper_limit = sale_df['price'].quantile(0.99)

# Keep prices below the upper limit for visualization
# filtered_prices = sale_df[
#     (sale_df['price'] > 0) &
#     (sale_df['price'] <= upper_limit)
# ]['price']

# plt.figure(figsize=(10, 5))

# plt.hist(filtered_prices, bins=50)

# plt.xlabel('Price (PKR)')
# plt.ylabel('Number of Properties')
# plt.title('House Price Distribution (Without Extreme Values)')

# plt.show()

# plt.figure(figsize=(10, 5))

# plt.scatter(
#     sale_df['Area Size'],
#     sale_df['price'],
#     alpha=0.3
# )

# plt.xlabel('Area Size')
# plt.ylabel('Price (PKR)')
# plt.title('Property Area vs Price')

# plt.show()

upper_limit = sale_df['price'].quantile(0.99)

visual_df = sale_df[
    (sale_df['price'] > 0) &
    (sale_df['price'] <= upper_limit)
]

# plt.figure(figsize=(10, 5))

# sns.scatterplot(
#     data=visual_df,
#     x='Area Size',
#     y='price',
#     alpha=0.3
# )

# plt.title('Area vs Price (Excluding Highest 1% of Prices)')
# plt.show()

# plt.figure(figsize=(10, 5))

# sns.scatterplot(
#     data=visual_df,
#     x='Area Size',
#     y='price',
#     alpha=1
# )

# plt.yscale('log')

# plt.xlabel('Area Size')
# plt.ylabel('Price (PKR) - Log Scale')
# plt.title('Area vs Price (Logarithmic Scale)')

# plt.show()

# plt.figure(figsize=(10, 5))

# sns.histplot(data=sale_df, x='price', bins=50)

# plt.title('Distribution of Property Prices')
# plt.show()

# top_locations = sale_df['location'].value_counts().head(15)

# plt.figure(figsize=(12, 6))

# sns.barplot(
#     x=top_locations.index,
#     y=top_locations.values
# )

# plt.xticks(rotation=45, ha='right')
# plt.title('Top 15 Locations by Number of Properties')
# plt.xlabel('Location')
# plt.ylabel('Number of Properties')

# plt.show()

dha = sale_df[sale_df['location'] == 'DHA Defence']

# print("Total listings:", len(dha))

# print("\nProperty types:")
# print(dha['property_type'].value_counts())

# print("\nAverage price:")
# print(dha['price'].mean())

# print("\nMedian price:")
# print(dha['price'].median())

# print(dha['city'].value_counts())

# print(dha.groupby('city')['price'].median())

# dha_city_type = dha.groupby(
#     ['city', 'property_type']
# )['price'].median()

# print(dha_city_type)


# low_price = dha[
#     (dha['city'] == 'Lahore') &
#     (dha['price'] < 1000000)
# ]

# print(
#     low_price[
#         ['property_type', 'price', 'Area Type', 'Area Size', 'bedrooms']
#     ]
# )
# print(sale_df['Area Type'].value_counts())

# area_stats = sale_df.groupby('Area Type')['Area Size'].describe()

# print(area_stats)

# area_size = sale_df[sale_df['Area Size']==0]

# print(area_size.groupby('Area Type')['Area Size'].count())

# area_size = sale_df[sale_df['Area Type']=='Marla']

# area_size_largest= area_size.nlargest(n=10,columns=['Area Size'])
# print(area_size_largest[['property_type','city','price','Area Size']])

# area_size = sale_df[sale_df['Area Type']=='Kanal']

# area_size_largest= area_size.nlargest(n=10,columns=['Area Size'])
# print(area_size_largest[['property_type','city','price','Area Size']])

# area_size = area_size[area_size['Area Size']>50]

# suspicious = area_size[
#     (
#         (area_size['property_type'] == 'Flat') |
#         (area_size['property_type'] == 'Lower Portion')
#     )
# ]

# print(suspicious[['property_type', 'city', 'price', 'Area Size']])

# area_size = area_size[
#     (
#         (area_size['Area Size']>10) &
#         (area_size['Area Size']<50)
#     )
# ]
# print(area_size)
# area_size = sale_df[sale_df['Area Type']=='Kanal']
# sns.histplot(data=area_size, x='Area Size', bins=10)
# plt.title('Distribution of Area Sizes for Kanal Properties')
# plt.xlabel('Area Size (Kanal)')
# plt.ylabel('Number of Properties')
# plt.show()

# plt.figure(figsize=(9, 5))

# sns.histplot(
#     data=area_size,
#     x='Area Size',
#     binwidth=0.5
# )

# plt.xlim(0, 10)
# plt.title('Kanal Property Area Distribution (0–10 Kanal)')
# plt.xlabel('Area Size (Kanal)')
# plt.ylabel('Number of Properties')

# plt.show()

# plt.figure(figsize=(9, 5))

# sns.histplot(
#     data=sale_df,
#     x='baths',
#     binwidth=0.5
# )

# plt.xlim(0, 10)
# plt.title('bedroom distribution')
# plt.xlabel('bedrooms')
# plt.ylabel('Number of Properties')

# plt.show()

# bedrooms = sale_df[sale_df['bedrooms']>10]
# print(bedrooms.shape[0])

# print(bedrooms['property_type'].value_counts())


# print("Properties with 0-1 bathrooms")
# print(sale_df[sale_df['baths']>10][['price', 'bedrooms', 'baths', 'Area Type', 'Area Size']])

# plt.figure(figsize=(10, 6))

# sns.scatterplot(
#     data=sale_df,
#     x='bedrooms',
#     y='price'
# )

# plt.title('Bedrooms vs Property Price')
# plt.xlabel('Number of Bedrooms')
# plt.ylabel('Price (PKR)')

# plt.show()
# total_properties= sale_df.shape[0]
# bedroom = sale_df[sale_df['bedrooms']==0]
# zero_bedroom=bedroom.shape[0]
# print((zero_bedroom/total_properties)*100)

# Create a new column
sale_df['area_in_marla'] = sale_df['Area Size']

# Convert Kanal into Marla
sale_df.loc[sale_df['Area Type'] == 'Kanal', 'area_in_marla'] *= 20

# print(sale_df[['Area Type', 'Area Size', 'area_in_marla']].head(10))

# print(sale_df['area_in_marla'].corr(sale_df['price']))
# plt.figure(figsize=(10, 6))

# sns.scatterplot(
#     data=sale_df,
#     x='area_in_marla',
#     y='price'
# )

# plt.title('Area in Marla vs Property Price')
# plt.xlabel('Area in Marla')
# plt.ylabel('Price (PKR)')
# plt.ylabel('Price (PKR)')

# plt.show()

# city_median = sale_df.groupby('city')['price'].median().reset_index()
# plt.figure(figsize=(10, 6))

# sns.barplot(
#     data=city_median,
#     x='city',
#     y='price'
# )

# plt.title('Median Property Price by City')
# plt.xlabel('City')
# plt.ylabel('Median Price (PKR)')

# plt.show()
# print(sale_df.groupby('city').apply(
#     lambda city_data: city_data['bedrooms'].corr(city_data['price'])
# ))

# print(sale_df.groupby('city').apply(
#     lambda city_data: city_data['area_in_marla'].corr(city_data['price']
# )))

islamabad = sale_df[sale_df['city']=='Islamabad']
Faisalabad = sale_df[sale_df['city']=='Faisalabad']
Karachi = sale_df[sale_df['city']=='Karachi']
Lahore = sale_df[sale_df['city']=='Lahore']
Rawalpindi = sale_df[sale_df['city']=='Rawalpindi']
# plt.figure(figsize=(10, 6))
# sns.barplot(
#     data=islamabad,
#     x= 'city',
#     y= 'price',
#     hue='location'
# )
# plt.show()

# city_count=islamabad['location'].value_counts()
# print(islamabad[city_count>10])

# print(sale_df.groupby('city')['location'].nunique())
lahore = sale_df[sale_df['city'] == 'Lahore']

lahore = sale_df[sale_df['city'] == 'Lahore']

lahore_locations = (
    lahore.groupby('location')['price']
    .agg(['median', 'count'])
    .sort_values(by='median', ascending=False)
    .head(10)
)

# print(lahore_locations)


lahore_locations = (

        lahore.groupby('location')['price']
        .agg(['median', 'count'])
        .sort_values(by='median', ascending=False)
    )
Faisalabad_locations = (
    
            Faisalabad.groupby('location')['price']
            .agg(['median', 'count'])
            .sort_values(by='median', ascending=False)
    )
Rawalpindi_locations = (
    
            Rawalpindi.groupby('location')['price']
            .agg(['median', 'count'])
            .sort_values(by='median', ascending=False)
    )
karachi_locations = (
    
            Karachi.groupby('location')['price']
            .agg(['median', 'count'])
            .sort_values(by='median', ascending=False)
    )
islamabad_locations = (
    
            islamabad.groupby('location')['price']
            .agg(['median', 'count'])
            .sort_values(by='median', ascending=False)
    )
highest_locations_lahore = lahore_locations[lahore_locations['count']>30]
highest_location_Karachi = karachi_locations[karachi_locations['count']>30]
highest_location_Faisalabad = Faisalabad_locations[Faisalabad_locations['count']>30]
highest_location_Rawalpindi = Rawalpindi_locations[Rawalpindi_locations['count']>30]
highest_location_islamabad = islamabad_locations[islamabad_locations['count']>30]

# print('Highest location in lahore')
# print(highest_locations_lahore.head(20))
# print('Highest location in Karachi')
# print(highest_location_Karachi.head(20))
# print('Highest location in Faisalabad')     
# print(highest_location_Faisalabad.head(20))
# print('Highest location in Rawalpindi')
# print(highest_location_Rawalpindi.head(20)) 
# print('Highest location in Islamabad')
# print(highest_location_islamabad.head(20))


# highest_locations = lahore_locations[lahore_locations['count']>30]

# print(highest_locations)

# plt.figure(figsize=(12, 6))

# sns.barplot(
#     data=highest_location_islamabad.head(10),
#     x='location',
#     y='median'
# )

# plt.title('Top 10 Locations in Islamabad by Median Price')
# plt.xlabel('Location')
# plt.ylabel('Median Price (PKR)')
# plt.xticks(rotation=45)
# plt.show()

# plt.figure(figsize=(12, 6))

# sns.boxplot(
#     data=sale_df,
#     x='city',
#     y='price'
# )

# plt.title('Property Price Distribution Across Cities')
# plt.xlabel('City')
# plt.ylabel('Property Price (PKR)')
# plt.ylim(0, 200000000)

# plt.show()

# print(sale_df.corr(numeric_only=True))
# plt.figure(figsize=(10, 7))

# correlation = sale_df[
#     ['price', 'bedrooms', 'baths', 'area_in_marla']
# ].corr()

# sns.heatmap(
#     correlation,
#     annot=True,
#     cmap='coolwarm',
#     fmt='.2f'
# )

# plt.title('Correlation Heatmap')
# plt.show()

# sns.pairplot(
#     sale_df[['price', 'bedrooms', 'baths', 'area_in_marla']]
# )

# plt.suptitle('Pairplot of House Price Features', y=1.02)

# plt.show()

# sample_df = sale_df[
#     ['price', 'bedrooms', 'baths', 'area_in_marla']
# ].sample(2000, random_state=42)

# sns.pairplot(sample_df)

# plt.show()

# plt.figure(figsize=(10, 6))

# sns.regplot(
#     data=sale_df.sample(2000, random_state=42),
#     x='area_in_marla',
#     y='price',
#     # lowess=True,
#     scatter_kws={'alpha': 0.3}
# )

# plt.title('Area vs Price — Nonlinear Trend')
# plt.xlabel('Area (Marla)')
# plt.ylabel('Price (PKR)')
# plt.show()

# print(sale_df['area_in_marla'].describe())
# 

# large_properties = sale_df[
#     sale_df['area_in_marla'] > 100
# ]

# print(large_properties[large_properties['area_in_marla']==6000][['property_type','area_in_marla','price','city','location']]) 
# print(sale_df[
#     (sale_df['property_type']=='Flat')
#               &
#     (sale_df['city']=='Rawalpindi')
#               ][['city','price']])
# print(
#     sale_df[
#     (sale_df['property_type']=='Flat')
#               &
#     (sale_df['city']=='Lahore')
#               ][['city','price','location','area_in_marla']].nlargest(20,'area_in_marla')
# )
# sns.scatterplot(
#     data = sale_df[
#     (sale_df['property_type']=='Flat')
#               &
#     (sale_df['city']=='Lahore')
#               ][['city','price','location','area_in_marla']],
#     x='area_in_marla',
#     y='price',
#     hue='location'
    
# )

# plt.title('Area in Marla vs Property Price')
# plt.xlabel('Area in Marla')
# plt.ylabel('Price (PKR)')
# plt.ylabel('Price (PKR)')

# plt.show()

# print(
#     sale_df[
#     (sale_df['property_type']=='Flat')
#               &
#     (sale_df['city']=='Rawalpindi')
#               ][['city','price','location','area_in_marla']].nlargest(50,'area_in_marla')
# )

# sns.scatterplot(
#     data = sale_df[
#         (sale_df['property_type']=='Flat')
#                   &
#         (sale_df['city']=='Rawalpindi')
#                   ][['city','price','location','area_in_marla']].nlargest(50,'area_in_marla'),
#     x='area_in_marla',
#     y='price',
#     hue='location'
    
# )

# plt.title('Area in Marla vs Property Price')
# plt.xlabel('Area in Marla')
# plt.ylabel('Price (PKR)')
# plt.ylabel('Price (PKR)')

# plt.show()
# data=sale_df[
#     (sale_df['city']=='Rawalpindi')
#               ][['city','price','location','area_in_marla','property_type']].nlargest(50,'area_in_marla')


# sns.scatterplot(
#     data = sale_df[
#         (sale_df['property_type']=='Flat')
#                   &
#         (sale_df['city']=='Faisalabad')
#                   ][['city','price','location','area_in_marla']].nlargest(50,'area_in_marla'),
#     x='area_in_marla',
#     y='price',
#     hue='location'
   
    
# )

# plt.title('Area in Marla vs Property Price')
# plt.xlabel('Area in Marla')
# plt.ylabel('Price (PKR)')
# plt.ylabel('Price (PKR)')
# plt.show()

# print(sale_df.shape)

# for property_type, group_data in sale_df.groupby('property_type'):
#     print(property_type)
#     print(group_data.head())

# print(sale_df.groupby('property_type').apply(
#     lambda property_data: property_data['area_in_marla'].corr(
#         property_data['price']
#     )
# ))
    
# print(sale_df['property_type'].value_counts())  

# house_data = sale_df[
#     sale_df['property_type'] == 'House'
# ]

# plt.figure(figsize=(10, 6))

# sns.scatterplot(
#     data=house_data.sample(2000, random_state=42),
#     x='area_in_marla',
#     y='price',
#     alpha=0.4
# )

# plt.xlim(0, 40)
# plt.ylim(0, 200000000)

# plt.title('House Area vs Price (Zoomed)')
# plt.xlabel('Area (Marla)')
# plt.ylabel('Price (PKR)')
# plt.show()

# flat_data = sale_df[
#     sale_df['property_type'] == 'Flat'
# ]

# plt.figure(figsize=(10, 6))

# sns.scatterplot(
#     data=flat_data.sample(2000, random_state=42),
#     x='area_in_marla',
#     y='price',
#     alpha=0.4
# )
# plt.xlim(0, 30)
# plt.ylim(0, 200000000)


# plt.title('Flat Area vs Price')
# plt.xlabel('Area (Marla)')
# plt.ylabel('Price (PKR)')
# plt.show()

farm_data = sale_df[
    sale_df['property_type'] == 'Farm House'
]

# plt.figure(figsize=(10, 6))

# sns.scatterplot(
#     data=farm_data.sample(609, random_state=42),
#     x='area_in_marla',
#     y='price',
#     alpha=0.4
# )
# plt.xlim(0, 30)
# plt.ylim(0, 200000000)

# plt.title('Farm House Area vs Price')
# plt.xlabel('Area (Marla)')
# plt.ylabel('Price (PKR)')
# plt.show()
# print(
#     farm_data.nsmallest(10, 'price')[
#         ['area_in_marla', 'price', 'city', 'location']
#     ]
# )
# print(
#     farm_data[farm_data['price']<1000000][['area_in_marla', 'price', 'city', 'location']]
# )
# print(
#     farm_data[farm_data['price']<100000].count()
# )


# print(
#     farm_data.loc[
#         [84126, 145183, 147153],
#         ['page_url', 'area_in_marla', 'price', 'location']
#     ]
# )

# for url in farm_data.loc[
#     [84126, 145183, 147153], 'page_url'
# ]:
#     print(url)
#     print()

# print(sale_df['price'].describe())

# plt.figure(figsize=(10, 6))

# sns.boxplot(
#     data=sale_df,
#     y='price'
# )
# plt.ylim(0, 100000000)

# plt.title('Boxplot of Property Prices')
# plt.ylabel('Price (PKR)')

# plt.show()

# plt.figure(figsize=(10, 6))

# sns.boxplot(
#     data=sale_df,
#     y='price',
#     showfliers=True
# )

# plt.ylim(0, 100000000)

# plt.title('Property Price Outliers')
# plt.ylabel('Price (PKR)')

# plt.show()

Q1 = sale_df['price'].quantile(0.25)
Q3 = sale_df['price'].quantile(0.75)

IQR = Q3 - Q1

upper_limit = Q3 + (1.5 * IQR)

# print("Q1:", Q1)
# print("Q3:", Q3)
# print("IQR:", IQR)
# print("Upper Limit:", upper_limit)

outliers = sale_df[
    sale_df['price'] > upper_limit
]

# print("Number of high-price outliers:", len(outliers))
# print(outliers['property_type'].value_counts())

# print(
#     outliers.nlargest(10, 'price')[
#         ['property_type', 'price', 'area_in_marla',
#          'bedrooms', 'baths', 'city', 'location']
#     ]
# )

# zero_bedroom_houses=sale_df[(sale_df['property_type']=='House')
#               &
#               (sale_df['bedrooms']==0)
              
#               ][['property_type','bedrooms','price','city','location']]

# print("Zero-bedroom houses median price:")
# print(zero_bedroom_houses['price'].median())

# print("\nHouses with bedrooms median price:")
# print(
#     sale_df[
#         (sale_df['property_type'] == 'House') &
#         (sale_df['bedrooms'] > 0)
#     ]['price'].median()
# )

house_data = sale_df[sale_df['property_type'] == 'House']

# print(
#     house_data['bedrooms']
#     .value_counts()
#     .sort_index()
# )
# print(
#     house_data[house_data['bedrooms']>15][['price','bedrooms','baths','area_in_marla','city','location']]
    
#     .sort_index()
# )

# print(
#     house_data[house_data['baths']==0].shape[0]
# )

# zero_bath_houses = house_data[house_data['baths'] == 0]

# print(
#     zero_bath_houses['bedrooms']
#     .value_counts()
#     .sort_index()
# )

# print(house_data[house_data['baths'] == 0]['price'].median())
# print(house_data[house_data['baths'] > 0]['price'].median())
# print(
#     house_data[
#         house_data['baths'] > 15
#     ][
#         ['price', 'bedrooms', 'baths', 'area_in_marla', 'city', 'location']
#     ].sort_values('baths', ascending=False)
# )
flat_data = sale_df[sale_df['property_type'] == 'Flat']
# print(
#     flat_data['bedrooms']
#     .value_counts()
#     .sort_index()
# )
# print(
#     flat_data[
#         flat_data['bedrooms'] > 8
#     ][
#         ['price', 'bedrooms', 'baths', 'area_in_marla', 'city', 'location']
#     ].sort_values('bedrooms', ascending=False)
# )
zero_bedroom_flats = flat_data[flat_data['bedrooms'] == 0]

# print("Total zero-bedroom flats:", zero_bedroom_flats.shape[0])

# print("Median price:", zero_bedroom_flats['price'].median())
# print("Zero-bedroom flats:")
# print(zero_bedroom_flats['price'].median())

# print("\nFlats with bedrooms:")
# print(
#     flat_data[
#         flat_data['bedrooms'] > 0
#     ]['price'].median()
# )

zero_bath_flats = flat_data[flat_data['baths'] == 0]

# print("Total flats with zero bathrooms:", zero_bath_flats.shape[0])

# print("\nBedroom distribution:")
# print(
#     zero_bath_flats['bedrooms']
#     .value_counts()
#     .sort_index()
# )

# print("Zero-bathroom flats median price:")
# print(zero_bath_flats['price'].median())

# print("\nFlats with bathrooms median price:")
# print(
#     flat_data[
#         flat_data['baths'] > 0
#     ]['price'].median()
# )

# farm_data = sale_df[sale_df['property_type'] == 'Farm House']

# print(
#     farm_data['bedrooms']
#     .value_counts()
#     .sort_index()
# )

# zero_bedroom_farms = farm_data[farm_data['bedrooms'] == 0]

# print("Zero-bedroom farmhouse median price:")
# print(zero_bedroom_farms['price'].median())

# print("\nFarmhouses with bedrooms median price:")
# print(
#     farm_data[farm_data['bedrooms'] > 0]['price'].median()
# )

# zero_bath_farms = farm_data[farm_data['baths'] == 0]

# print("Total farmhouses with zero bathrooms:",
#       zero_bath_farms.shape[0])

# print("\nBedroom distribution:")
# print(
#     zero_bath_farms['bedrooms']
#     .value_counts()
#     .sort_index()
# )

upper_data = sale_df[
    sale_df['property_type'] == 'Upper Portion'
]

# print(
#     upper_data['bedrooms']
#     .value_counts()
#     .sort_index()
# )

# zero_bedroom_upper = upper_data[
#     upper_data['bedrooms'] == 0
# ]

# print("Zero-bedroom median price:")
# print(zero_bedroom_upper['price'].median())

# print("\nUpper Portions with bedrooms:")
# print(
#     upper_data[
#         upper_data['bedrooms'] > 0
#     ]['price'].median()
# )

lower_data = sale_df[
    sale_df['property_type'] == 'Lower Portion'
]

# print(
#     lower_data['bedrooms']
#     .value_counts()
#     .sort_index()
# )

zero_bedroom_lower = lower_data[
    lower_data['bedrooms'] == 0
]

# print("Zero-bedroom median price:")
# print(zero_bedroom_lower['price'].median())

# print("\nLower Portions with bedrooms:")
# print(
#     lower_data[
#         lower_data['bedrooms'] > 0
#     ]['price'].median()
# )

# zero_bedroom_lower = lower_data[
#     lower_data['bedrooms'] == 0
# ]

# print("Zero-bedroom median price:")
# print(zero_bedroom_lower['price'].median())

# print("\nLower Portions with bedrooms:")
# print(
#     lower_data[
#         lower_data['bedrooms'] > 0
#     ]['price'].median()
# )

penthouse_data = sale_df[
    sale_df['property_type'] == 'Penthouse'
]

# print(penthouse_data['bedrooms'].value_counts().sort_index())

# print(
#     penthouse_data[
#         penthouse_data['bedrooms'] > 6
#     ][['price', 'bedrooms', 'baths', 'area_in_marla', 'city', 'location']]
# )

room_data = sale_df[
    sale_df['property_type'] == 'Room'
]

# print(room_data['bedrooms'].value_counts().sort_index())
# print(
#     room_data[
#         room_data['bedrooms'] > 6
#     ][['price', 'bedrooms', 'baths', 'area_in_marla', 'city', 'location']]
# )

# print(sale_df['price'].describe())
# print(
#     sale_df['price'].quantile(
#         [0.01, 0.05, 0.95, 0.99]
#     )
# )

# import matplotlib.pyplot as plt
# import seaborn as sns

# plt.figure(figsize=(10, 5))

# sns.histplot(
#     sale_df['price'],
#     bins=100,
#     kde=True
# )

# plt.title('Distribution of Property Prices')
# plt.xlabel('Price (PKR)')
# plt.ylabel('Number of Properties')

# plt.show()

# upper_limit = sale_df['price'].quantile(0.99)

# plt.figure(figsize=(10, 5))

# sns.histplot(
#     sale_df[sale_df['price'] <= upper_limit]['price'],
#     bins=100,
#     kde=True
# )

# plt.title('Property Price Distribution (Below 99th Percentile)')
# plt.xlabel('Price (PKR)')
# plt.ylabel('Number of Properties')

# plt.show()

# Step 1: Calculate Q1 and Q3
Q1 = sale_df['price'].quantile(0.25)
Q3 = sale_df['price'].quantile(0.75)

# Step 2: Calculate IQR
IQR = Q3 - Q1

# Step 3: Calculate lower and upper boundaries
lower_limit = Q1 - (1.5 * IQR)
upper_limit = Q3 + (1.5 * IQR)

# Step 4: Print results
# print("Q1:", Q1)
# print("Q3:", Q3)
# print("IQR:", IQR)
# print("Lower Limit:", lower_limit)
# print("Upper Limit:", upper_limit)

# # Lower outliers
# lower_outliers = sale_df[
#     sale_df['price'] < lower_limit
# ]

# # Upper outliers
# upper_outliers = sale_df[
#     sale_df['price'] > upper_limit
# ]

# print("Lower outliers:", len(lower_outliers))
# print("Upper outliers:", len(upper_outliers))

# print(
#     "Percentage of upper outliers:",
#     (len(upper_outliers) / len(sale_df)) * 100
# )

expensive_properties = sale_df.nlargest(
    10, 'price'
)

# print(
#     expensive_properties[
#         ['property_type', 'price', 'bedrooms',
#          'baths', 'area_in_marla', 'city', 'location']
#     ]
# )

# print(
#     expensive_properties[
#         (expensive_properties['bedrooms'] == 0) &
#         (expensive_properties['baths'] == 0)
#     ][
#         ['property_id', 'price', 'area_in_marla',
#          'city', 'location', 'page_url']
#     ]
# )

# cheapest_properties = sale_df.nsmallest(20, 'price')

# print(
#     cheapest_properties[
#         ['property_type', 'price', 'bedrooms',
#          'baths', 'area_in_marla', 'city', 'location']
#     ]
# )

low_price_properties = sale_df[
    sale_df['price'] < 100000
]

# print("Number of properties:", len(low_price_properties))

# print(
#     low_price_properties['price']
#     .value_counts()
#     .sort_index()
# )

# print(
#     low_price_properties['property_type']
#     .value_counts()
# )
# print(
#     low_price_properties.groupby('property_type')['price']
#     .agg(['count', 'min', 'median', 'max'])
# )
# print(
#     low_price_properties[
#         ['property_type', 'price', 'city', 'location', 'area_in_marla']
#     ].sort_values('price').to_string(index=False)
# )

very_low_price = sale_df[sale_df['price'] < 10]

# print(
#     very_low_price[
#         ['property_type', 'price', 'bedrooms', 'baths',
#          'area_in_marla', 'city', 'location']
#     ].to_string(index=False)
# )

farmhouse_df = sale_df[
    sale_df['property_type'] == 'Farm House'
]

# print(
#     farmhouse_df.groupby('city')['price']
#     .agg(['count', 'median', 'mean'])
#     .sort_values('count', ascending=False)
# )

rawalpindi_farmhouses = farmhouse_df[
    farmhouse_df['city'] == 'Rawalpindi'
]

# print(
#     rawalpindi_farmhouses['price'].describe(
#         percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
#     )
# )

# print(
#     rawalpindi_farmhouses['area_in_marla'].describe(
#         percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
#     )
# )

# print(
#     rawalpindi_farmhouses[
#         ['price', 'area_in_marla', 'bedrooms',
#          'baths', 'location']
#     ]
#     .sort_values('area_in_marla', ascending=False)
#     .head(5)
#     .to_string(index=False)
# )

karachi_farmhouses = farmhouse_df[
    farmhouse_df['city'] == 'Karachi'
]

# print(
#     karachi_farmhouses[
#         ['price', 'area_in_marla', 'bedrooms',
#          'baths', 'location']
#     ]
#     .sort_values('area_in_marla', ascending=False)
#     .head(5)
#     .to_string(index=False)
# )

# print(sale_df[sale_df['price'] < 10].groupby('property_type')['price'].agg(
#     ['count', 'median', 'min', 'max']
# ))

# print(
#     sale_df[
#         (sale_df['price'] >= 10) &
#         (sale_df['price'] < 20000)
#     ][
#         ['property_type', 'price', 'bedrooms',
#          'baths', 'area_in_marla', 'city', 'location']
#     ].to_string(index=False)
# )

# low_price_properties = sale_df[
#     (sale_df['price'] >= 10) &
#     (sale_df['price'] < 20000)
# ]

# print("Low-price properties:")
# print(
#     low_price_properties[
#         ['property_type', 'price', 'bedrooms',
#          'baths', 'area_in_marla', 'city', 'location']
#     ].to_string(index=False)
# )

# print("\nMedian price by property type and city:")

# print(
#     low_price_properties.groupby(
#         ['property_type', 'city']
#     )['price'].agg(
#         ['count', 'median', 'min', 'max']
#     )
# )

# print(
#     low_price_properties[
#         ['property_id', 'price', 'area_in_marla',
#          'property_type', 'city', 'location', 'page_url']
#     ].to_string(index=False)
# )

rent_url_properties = sale_df[
    sale_df['page_url'].str.contains(
        'rent|rental',
        case=False,
        na=False
    )
]

# print("Number of possible rental listings:", len(rent_url_properties))

# print(
#     rent_url_properties[
#         ['property_id', 'price', 'property_type',
#          'city', 'location', 'page_url']
#     ].to_string(index=False)
# )

# possible_rent_only = rent_url_properties[
#     rent_url_properties['page_url'].str.contains(
#         'for-rent|available-for-rent',
#         case=False,
#         na=False
#     )
# ]



# rent_pattern = r'(?:for[-_ ]rent|available[-_ ]for[-_ ]rent)'

# possible_rent_only = rent_url_properties[
#     rent_url_properties['page_url'].str.contains(
#         rent_pattern,
#         case=False,
#         na=False,
#         regex=True
#     )
# ]

# print("Possible rental listings:", len(possible_rent_only))

# print(
#     possible_rent_only[
#         ['property_id', 'price', 'property_type',
#          'city', 'location', 'page_url']
#     ].to_string(index=False)
# )

rent_pattern = r'for[-_ ]rent\b'

possible_rent_only = rent_url_properties[
    rent_url_properties['page_url'].str.contains(
        rent_pattern,
        case=False,
        na=False,
        regex=True
    )
]

# print("Possible rental listings:", len(possible_rent_only))

# print(
#     possible_rent_only[
#         ['property_id', 'price', 'property_type',
#          'city', 'location', 'page_url']
#     ].to_string(index=False)
# )

# print(possible_rent_only['price'].describe())

# print("\nListings with prices above 1 million:")

# print(
#     possible_rent_only[
#         possible_rent_only['price'] > 1000000
#     ][
#         ['property_id', 'price', 'property_type',
#          'city', 'location', 'page_url']
#     ].to_string(index=False)
# )

# high_price_rent_urls = possible_rent_only[
#     possible_rent_only['price'] > 1000000
# ]

# print(
#     high_price_rent_urls[
#         ['property_id', 'price', 'property_type',
#          'bedrooms', 'baths', 'area_in_marla',
#          'city', 'location', 'date_added', 'page_url']
#     ].to_string(index=False)
# )

# low_price_rent_urls = possible_rent_only[
#     possible_rent_only['price'] <= 1000000
# ]

# print(
#     low_price_rent_urls[
#         ['property_id', 'price', 'property_type',
#          'bedrooms', 'baths', 'area_in_marla',
#          'city', 'location', 'page_url']
#     ].to_string(index=False)
# )

rental_candidates = possible_rent_only.copy()

# print("Rental candidates:", len(rental_candidates))
# print(
#     rental_candidates['date_added']
#     .value_counts()
#     .sort_index()
# )

# print(sale_df.duplicated(subset=['page_url']).sum())
# print(sale_df.groupby(['city', 'property_type'])['price'].median())

# house_df=sale_df[sale_df['property_type'] == 'House']
# top_10_locations = (
#     house_df.groupby(['city', 'location'])['price']
#     .median()
#     .groupby(level=0, group_keys=False)
#     .nlargest(10).value_counts()
# )

# print(top_10_locations)   

# house_df = sale_df[sale_df['property_type'] == 'House']

# location_summary = (
#     house_df.groupby(['city', 'location'])
#     .agg(
#         median_price=('price', 'median'),
#         listing_count=('price', 'count')
#     )
# )

# # Keep locations with at least 10 listings
# filtered_locations = location_summary[
#     location_summary['listing_count'] >= 10
# ]

# # Find top 10 locations in each city
# top_10_locations = (
#     filtered_locations
#     .groupby(level=0, group_keys=False)
#     .apply(lambda x: x.nlargest(10, 'median_price'))
# )

# print(top_10_locations)

# flat_df = sale_df[sale_df['property_type'] == 'Flat']

# location_summary = (
#     flat_df.groupby(['city', 'location'])
#     .agg(
#         median_price=('price', 'median'),
#         listing_count=('price', 'count')
#     )
# )

# # Keep locations with at least 10 listings
# filtered_locations = location_summary[
#     location_summary['listing_count'] >= 10
# ]

# # Find top 10 locations in each city
# top_10_locations = (
#     filtered_locations
#     .groupby(level=0, group_keys=False)
#     .apply(lambda x: x.nlargest(5, 'median_price'))
# )

# print(top_10_locations)

# print(sale_df.columns.tolist())
# print(sale_df[['area', 'Area Type', 'Area Size',
#                'Area Category', 'area_in_marla']].head(15))

# print(sale_df['Area Category'].value_counts(dropna=False))
# print(sale_df.isnull().sum().sort_values(ascending=False))
# missing_percentage = (
#     sale_df.isnull().mean() * 100
# )

# print(
#     missing_percentage[
#         missing_percentage > 0
#     ].sort_values(ascending=False)
# )

# columns = [
#     'price',
#     'bedrooms',
#     'baths',
#     'area_in_marla',
#     'latitude',
#     'longitude'
# ]

# for col in columns:
#     print(col, ':', (sale_df[col] == 0).sum())

# print(sale_df['date_added'].head(10))

# print(sale_df['date_added'].value_counts().head(10))

# print(sale_df['date_added'].dtype)

sale_df['date_added'] = pd.to_datetime(
    sale_df['date_added']
)

# print(sale_df['date_added'].dtype)
# print(sale_df['date_added'].head())

listing_year=sale_df['date_added'].dt.year.value_counts()
listing_month=sale_df['date_added'].dt.month.value_counts()

monthly_listings = sale_df.groupby([
    sale_df['date_added'].dt.year,
    sale_df['date_added'].dt.month
]).size()

# print(monthly_listings)

# print(sale_df[['city', 'location', 'latitude', 'longitude']].head(15))

# print("Unique cities:", sale_df['city'].nunique())
# print("Unique locations:", sale_df['location'].nunique())
# print(sale_df['location'].value_counts().head(15))
location_counts = sale_df['location'].value_counts()
# print(location_counts[location_counts < 10].sum())
# print((location_counts < 10).sum())
rare_locations = (location_counts < 10).sum()
total_locations = location_counts.nunique()

percentage = (rare_locations / len(location_counts)) * 100

# print("Percentage of rare locations:", percentage)

# rare_listings = location_counts[location_counts < 10].sum()

# total_listings = len(sale_df)

# percentage = (rare_listings / total_listings) * 100

# print("Percentage of rare-location listings:", percentage)

# print(sale_df.groupby('location')['location_id'].nunique().sort_values(ascending=False).head(15))
# print(
#     sale_df.groupby('location_id')['location']
#     .nunique()
#     .sort_values(ascending=False)
#     .head(15)
# )

# print(
#     sale_df[sale_df['location_id'].isin([6642, 8539, 9070, 10064])]
#     [['location_id', 'location', 'city']]
#     .drop_duplicates()
#     .sort_values('location_id')
# )

# print(
#     sale_df.groupby('city')['province_name'].nunique()
# )

sale_df['listing_year'] = sale_df['date_added'].dt.year
sale_df['listing_month']= sale_df['date_added'].dt.month

# print(sale_df[['listing_year', 'listing_month']].head(10))
# print(sale_df[['listing_year', 'listing_month']].isnull().sum())

# print(sale_df['listing_year'].value_counts().sort_index())
# print(sale_df['listing_month'].value_counts().sort_index())

# print(sale_df['property_type'].value_counts())

# print(
#     sale_df.groupby('property_type')[['bedrooms', 'baths']]
#     .agg(['min', 'median', 'max'])
# )

# print(sale_df['Area Category'].value_counts(dropna=False))
location_counts = sale_df['location'].value_counts()

rare_locations = location_counts[location_counts < 10]

sale_df['location_grouped'] = sale_df['location'].apply(
    lambda x: 'Other' if x in rare_locations else x
)

# print(sale_df[sale_df['location_grouped']=='Other'].value_counts('location_grouped'))
# print(sale_df['city'].unique())
# print(sale_df['property_type'].unique())

# print(sale_df[['price', 'bedrooms', 'baths',
#                'area_in_marla', 'latitude', 'longitude']].dtypes)

# print(
#     sale_df[['bedrooms', 'baths', 'area_in_marla',
#              'latitude', 'longitude']].describe()
# )

# print(sale_df[(sale_df['latitude'] > 40) | (sale_df['longitude'] < 60)].shape[0])

# print(
#     sale_df.loc[
#         (sale_df['latitude'] > 40) |
#         (sale_df['longitude'] < 60),
#         ['city', 'location', 'latitude', 'longitude']
#     ]
# )

# print(
#     sale_df.loc[
#         (sale_df['latitude'] > 40) |
#         (sale_df['longitude'] < 60),
#         ['property_type', 'price', 'bedrooms',
#          'baths', 'area_in_marla']
#     ]
# )

# invalid_coords = sale_df[
#     (sale_df['latitude'] < 23) |
#     (sale_df['latitude'] > 38) |
#     (sale_df['longitude'] < 60) |
#     (sale_df['longitude'] > 78)
# ]

# print("Invalid coordinate records:", invalid_coords.shape[0])

import numpy as np

invalid_mask = (
    (sale_df['latitude'] < 23) |
    (sale_df['latitude'] > 38) |
    (sale_df['longitude'] < 60) |
    (sale_df['longitude'] > 78)
)

sale_df.loc[invalid_mask, ['latitude', 'longitude']] = np.nan

# print(sale_df[['latitude', 'longitude']].isna().sum())

missing_values = sale_df.isnull().sum()

# print(missing_values[missing_values > 0])

missing_percentage = (sale_df.isnull().sum() / sale_df.shape[0]) * 100

# print(missing_percentage[missing_percentage > 0].sort_values(ascending=False))

# Create a separate working copy
clean_df = sale_df.copy()

# # Verify both datasets
# print("Original dataset shape:", sale_df.shape)
# print("Working dataset shape:", clean_df.shape)

# # Check whether they are separate objects
# print("Separate copies:", clean_df is not sale_df)

# print(clean_df[clean_df['baths']==403][['property_type','price','bedrooms','baths','area_in_marla','city','location']])


clean_df.loc[clean_df['baths'] == 403, 'baths'] = np.nan
# print("Missing bath values:", clean_df['baths'].isnull().sum())
# print("Remaining 403 values:", (clean_df['baths'] == 403).sum())

# print("Zero bath values:", (clean_df['baths'] == 0).sum())
# print("Zero area values:",(clean_df['area_in_marla']==0).sum())
# print(clean_df[clean_df['area_in_marla']==0][['property_type','price','city','location']])

# for col in clean_df.columns:
#     if col=='date_added':
#         print('date_time')
#         continue
#     print(f'{col}-->',(clean_df[col]==0).sum())

zero_area = clean_df[clean_df['area_in_marla'] == 0]

# print("Zero area records:", zero_area.shape[0])

# print(
#     zero_area[
#         ['property_type', 'price', 'bedrooms',
#          'baths', 'city', 'location', 'area_in_marla']
#     ]
# )

clean_df.loc[clean_df['area_in_marla']==0, 'area_in_marla'] = np.nan
# zero_area1 = clean_df[clean_df['area_in_marla'] == 0]
# print("Zero area records:", zero_area1.shape[0])

# print("Missing area values:", clean_df['area_in_marla'].isna().sum())

# missing_report = pd.DataFrame({
#     'Missing_Count': clean_df.isna().sum(),
#     'Missing_Percentage': (clean_df.isna().mean() * 100).round(2)
# })

# missing_report = missing_report[
#     missing_report['Missing_Count'] > 0
# ].sort_values(by='Missing_Percentage', ascending=False)

# print(missing_report)
# print("Property types:")
# print(clean_df['property_type'].value_counts())

# print("\nCities:")
# print(clean_df['city'].value_counts())

encoded_df = pd.get_dummies(
    clean_df,
    columns=['property_type', 'city'],
    drop_first=True,
    dtype=int
)

# print("Original shape:", clean_df.shape)
# print("Encoded shape:", encoded_df.shape)

# print(encoded_df.head())

# print(encoded_df.columns.tolist())

# print(encoded_df[encoded_df['location_grouped']=='Other'][['location','location_grouped']].head(20))
location_group_counts = clean_df['location_grouped'].value_counts()

# print("Unique grouped locations:", clean_df['location_grouped'].nunique())

# print("\nTop 20 locations:")
# print(location_group_counts.head(20))

# print("\nBottom 20 locations:")
# print(location_group_counts.tail(20))

# encoded_df['location_frequency'] = encoded_df['location_grouped'].apply(
#     lambda x: x.value_counts().get(x, 0)
# )

# print(encoded_df[['location_grouped', 'location_frequency']].head(20))
encoded_df['location_frequency'] = encoded_df['location_grouped'].map(location_group_counts)

# print(
#     encoded_df[
#         ['location_grouped', 'location_frequency']
#     ].head(10)
# )

# print("\nMissing frequency values:",
#       encoded_df['location_frequency'].isna().sum())

features = [
    'property_type',
    'city',
    'location_grouped',
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla'
]

X = clean_df[features]
y = clean_df['price']

# print("Features shape:", X.shape)
# print("Target shape:", y.shape)

# print("\nFeatures:")
# print(X.head())

# print("\nTarget:")
# print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# print("X_train:", X_train.shape)
# print("X_test:", X_test.shape)
# print("y_train:", y_train.shape)
# print("y_test:", y_test.shape)

price_categories = pd.qcut(y, q=5)

# city_price_table = pd.crosstab(
#     clean_df['city'],
#     price_categories
# )

# print(city_price_table)

combined_strata = (
    clean_df['city'].astype(str)
    + "_"
    + price_categories.astype(str)
)

# Count properties in each combined group
# print(combined_strata.value_counts())

# print("Number of combined groups:", combined_strata.nunique())
# print("Smallest group:", combined_strata.value_counts().min())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=combined_strata
)

# print("X_train:", X_train.shape)
# print("X_test:", X_test.shape)
# print("y_train:", y_train.shape)
# print("y_test:", y_test.shape)

original_proportions = combined_strata.value_counts(normalize=True)

train_proportions = combined_strata.loc[X_train.index].value_counts(
    normalize=True
)

test_proportions = combined_strata.loc[X_test.index].value_counts(
    normalize=True
)

comparison = pd.DataFrame({
    'Original': original_proportions,
    'Training': train_proportions,
    'Testing': test_proportions
})

# print(comparison.round(4))

# numeric_features = [
#     'latitude',
#     'longitude',
#     'bedrooms',
#     'baths',
#     'area_in_marla'
# ]

# print("Training zero counts:")
# print((X_train[numeric_features] == 0).sum())

# print("\nTesting zero counts:")
# print((X_test[numeric_features] == 0).sum())

# zero_bedrooms = X_train[X_train['bedrooms'] == 0]

# print(zero_bedrooms['property_type'].value_counts())

# print("Training missing values:")
# print(X_train.isna().sum())

# print("\nTesting missing values:")
# print(X_test.isna().sum())

numeric_features = [
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla'
]

# print(X_train[numeric_features].median())


numeric_features = [
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla'
]

imputer = SimpleImputer(strategy='median')

imputer.fit(X_train[numeric_features])
X_train[numeric_features] = imputer.transform(
    X_train[numeric_features]
)

X_test[numeric_features] = imputer.transform(
    X_test[numeric_features]
)

# print(X_train[numeric_features].isna().sum())
# print(X_test[numeric_features].isna().sum())

# print("X_train shape:", X_train.shape)
# print("X_test shape:", X_test.shape)

encoder = OneHotEncoder(
    handle_unknown='ignore',
    sparse_output=False
)

categorical_features = [
    'property_type',
    'city',
    'location_grouped'
]

encoder.fit(X_train[categorical_features])

# for feature, categories in zip(
#     categorical_features,
#     encoder.categories_
# ):
#     print(feature, ":", len(categories))

X_train_encoded = encoder.transform(
    X_train[categorical_features]
)

X_test_encoded = encoder.transform(
    X_test[categorical_features]
)

# print("Training encoded shape:", X_train_encoded.shape)
# print("Testing encoded shape:", X_test_encoded.shape)

encoded_columns = encoder.get_feature_names_out(
    categorical_features
)

# print("Total encoded columns:", len(encoded_columns))
# print(encoded_columns[:20])

X_train_cat = pd.DataFrame(
    X_train_encoded,
    columns=encoded_columns,
    index=X_train.index
)

X_test_cat = pd.DataFrame(
    X_test_encoded,
    columns=encoded_columns,
    index=X_test.index
)

# print("Training categorical shape:", X_train_cat.shape)
# print("Testing categorical shape:", X_test_cat.shape)

X_train_num = X_train[numeric_features]
X_test_num = X_test[numeric_features]

X_train_final = pd.concat(
    [X_train_num, X_train_cat],
    axis=1
)

X_test_final = pd.concat(
    [X_test_num, X_test_cat],
    axis=1
)

# print("Final training shape:", X_train_final.shape)
# print("Final testing shape:", X_test_final.shape)

# print("Training missing values:", X_train_final.isna().sum().sum())
# print("Testing missing values:", X_test_final.isna().sum().sum())

# print(
#     "Same columns:",
#     X_train_final.columns.equals(X_test_final.columns)
# )

# print(
#     "Encoded values:",
#     X_train_cat.isin([0, 1]).all().all()
# )

scaler = StandardScaler()
scaler.fit(X_train_final[numeric_features])
X_train_scaled = X_train_final.copy()
X_test_scaled = X_test_final.copy()

X_train_scaled[numeric_features] = scaler.transform(
    X_train_final[numeric_features]
)

X_test_scaled[numeric_features] = scaler.transform(
    X_test_final[numeric_features]
)

# print("Scaled training means:")
# print(X_train_scaled[numeric_features].mean().round(4))

# print("\nScaled training standard deviations:")
# print(X_train_scaled[numeric_features].std().round(4))

# print("Training shape:", X_train_scaled.shape)
# print("Testing shape:", X_test_scaled.shape)

# print("\nTraining missing values:",
#       X_train_scaled.isna().sum().sum())

# print("Testing missing values:",
#       X_test_scaled.isna().sum().sum())

# print("\nSame columns:",
#       X_train_scaled.columns.equals(X_test_scaled.columns))

numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        
    ))
])

preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])

X_train_prepared = preprocessor.fit_transform(X_train)

X_test_prepared = preprocessor.transform(X_test)

# print("Training shape:", X_train_prepared.shape)
# print("Testing shape:", X_test_prepared.shape)

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])

model_pipeline.fit(X_train, y_train)

y_pred = model_pipeline.predict(X_test)

# print("First 10 actual prices:")
# print(y_test.head(10).values)

# print("\nFirst 10 predicted prices:")
# print(y_pred[:10])

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

# print("MAE:", mae)
# print("RMSE:", rmse)
# print("R2 Score:", r2)

dummy_model = DummyRegressor(strategy='median')

dummy_model.fit(X_train, y_train)

dummy_pred = dummy_model.predict(X_test)

dummy_mae = mean_absolute_error(y_test, dummy_pred)
dummy_rmse = np.sqrt(mean_squared_error(y_test, dummy_pred))
dummy_r2 = r2_score(y_test, dummy_pred)

# print("Dummy MAE:", dummy_mae)
# print("Dummy RMSE:", dummy_rmse)
# print("Dummy R2:", dummy_r2)

residuals = y_test - y_pred

# print("First 10 residuals:")
# print(residuals.head(10))

# import matplotlib.pyplot as plt

# plt.figure(figsize=(10, 6))

# plt.scatter(y_pred, residuals, alpha=0.3)

# plt.axhline(y=0, color='red', linestyle='--')

# plt.xlabel("Predicted Prices")
# plt.ylabel("Residuals")
# plt.title("Residual Plot - Linear Regression")

# plt.show()

error_analysis = pd.DataFrame({
    'actual_price': y_test,
    'predicted_price': y_pred,
    'residual': residuals
})

error_analysis['absolute_error'] = (
    error_analysis['residual'].abs()
)

worst_predictions = error_analysis.sort_values(
    by='absolute_error',
    ascending=False
).head(30)

# print(worst_predictions)
property_details = clean_df.loc[
    worst_predictions.index,
    [
        'property_type',
        'city',
        'location_grouped',
        'bedrooms',
        'baths',
        'area_in_marla',
        'price'
    ]
]

# print(property_details)

error_analysis['bedrooms'] = X_test['bedrooms']

error_analysis['bedroom_group'] = np.where(
    error_analysis['bedrooms'] == 0,
    'Zero bedrooms',
    'Non-zero bedrooms'
)

# print(
#     error_analysis.groupby('bedroom_group')['absolute_error']
#     .agg(['count', 'mean', 'median'])
# )

price_analysis = X_test.copy()

price_analysis['actual_price'] = y_test

price_analysis['bedroom_group'] = np.where(
    price_analysis['bedrooms'] == 0,
    'Zero bedrooms',
    'Non-zero bedrooms'
)

# print(
#     price_analysis.groupby('bedroom_group')['actual_price']
#     .agg(['count', 'mean', 'median'])
# )

bedroom_property_analysis = X_test.copy()

bedroom_property_analysis['bedroom_group'] = np.where(
    bedroom_property_analysis['bedrooms'] == 0,
    'Zero bedrooms',
    'Non-zero bedrooms'
)

# print(
#     pd.crosstab(
#         bedroom_property_analysis['property_type'],
#         bedroom_property_analysis['bedroom_group']
#     )
# )

error_analysis['property_type'] = X_test['property_type']

# print(
#     error_analysis.groupby(
#         ['property_type', 'bedroom_group']
#     )['absolute_error']
#     .agg(['count', 'mean', 'median'])
#     .round(2)
# )

bedroom_area_analysis = X_test.copy()

bedroom_area_analysis['bedroom_group'] = np.where(
    bedroom_area_analysis['bedrooms'] == 0,
    'Zero bedrooms',
    'Non-zero bedrooms'
)

# print(
#     bedroom_area_analysis.groupby(
#         ['property_type', 'bedroom_group']
#     )['area_in_marla']
#     .agg(['count', 'mean', 'median'])
#     .round(2)
# )

zero_bedroom_examples = clean_df[
    (clean_df['bedrooms'] == 0) &
    (clean_df['property_type'].isin(['House', 'Flat']))
]

# print(
#     zero_bedroom_examples[
#         [
#             'property_type',
#             'city',
#             'location_grouped',
#             'bedrooms',
#             'baths',
#             'area_in_marla',
#             'price'
#         ]
#     ].sample(20, random_state=42)
# )

zero_bedroom_bath_analysis = clean_df[
    clean_df['bedrooms'] == 0
]

# print(
#     zero_bedroom_bath_analysis['baths']
#     .value_counts(dropna=False)
# )

# print(
#     pd.crosstab(
#         clean_df['bedrooms'] == 0,
#         clean_df['baths'] == 0,
#         normalize='index'
#     ).round(4) * 100
# )

# print("Price skewness:", clean_df['price'].skew())

# plt.figure(figsize=(10, 6))

# plt.hist(clean_df['price'], bins=50)

# plt.xlabel("Property Price (PKR)")
# plt.ylabel("Frequency")
# plt.title("Distribution of Property Prices")

# plt.show()

# Apply log transformation to target variable
y_log = np.log1p(clean_df['price'])

# # Compare skewness
# print("Original skewness:", clean_df['price'].skew())
# print("Log transformed skewness:", y_log.skew())

# # Visualize transformed distribution
# plt.figure(figsize=(10, 6))

# plt.hist(y_log, bins=50)

# plt.xlabel("Log Transformed Price")
# plt.ylabel("Frequency")
# plt.title("Distribution of Log Transformed Property Prices")

# plt.show()

# Transform training target
y_train_log = np.log1p(y_train)

# Create a fresh model pipeline
log_model_pipeline = clone(model_pipeline)

# Train model on log-transformed prices
log_model_pipeline.fit(X_train, y_train_log)

# Predict log-transformed prices
y_pred_log = log_model_pipeline.predict(X_test)

# Convert predictions back to original PKR scale
y_pred_log_original = np.expm1(y_pred_log)

# Display first 10 predictions
# print("Actual prices:")
# print(y_test.head(10).values)

# print("\nPredicted prices (log model):")
# print(y_pred_log_original[:10])

# Calculate metrics
log_mae = mean_absolute_error(y_test, y_pred_log_original)

log_rmse = np.sqrt(mean_squared_error(y_test, y_pred_log_original))

log_r2 = r2_score(y_test, y_pred_log_original)

# print("Log Model MAE:", log_mae)
# print("Log Model RMSE:", log_rmse)
# print("Log Model R2:", log_r2)

# Divide actual prices into 5 quantile-based groups
error_analysis['price_group'] = pd.qcut(
    error_analysis['actual_price'],
    q=5,
    duplicates='drop'
)

# Calculate error statistics for each price group
price_error_analysis = error_analysis.groupby(
    'price_group',
    observed=True
)['absolute_error'].agg(
    ['count', 'mean', 'median']
)

# print(price_error_analysis)

# Calculate absolute percentage error
error_analysis['percentage_error'] = (
    error_analysis['absolute_error'] /
    error_analysis['actual_price']
) * 100

# Group percentage errors by actual price
percentage_error_analysis = error_analysis.groupby(
    'price_group',
    observed=True
)['percentage_error'].agg(
    ['count', 'mean', 'median']
)

# print(percentage_error_analysis)

# Count properties with zero actual price
zero_price_count = (error_analysis['actual_price'] == 0).sum()

# print("Properties with zero actual price:", zero_price_count)

# Exclude zero-price records for percentage-error analysis
percentage_df = error_analysis[
    error_analysis['actual_price'] > 0
].copy()

# Calculate absolute percentage error
percentage_df['percentage_error'] = (
    percentage_df['absolute_error'] /
    percentage_df['actual_price']
) * 100

# Group by actual price ranges
percentage_error_analysis = percentage_df.groupby(
    'price_group',
    observed=True
)['percentage_error'].agg(
    ['count', 'mean', 'median']
)

# print(percentage_error_analysis)
numeric_features = [
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla'
]

# print(X_train[numeric_features].describe().loc[['mean', 'std']])

X_train_scaled = model_pipeline.named_steps['preprocessor'].named_transformers_['num'].transform(
    X_train[numeric_features]
)

scaled_df = pd.DataFrame(
    X_train_scaled,
    columns=numeric_features,
    index=X_train.index
)

# print(scaled_df.describe().loc[['mean', 'std']])

# print(scaled_df.describe())

# print(X_train['area_in_marla'].describe(
#     percentiles=[0.5, 0.9, 0.95, 0.99]
# ))
# print(X_train['area_in_marla'].nlargest(10)[['property_type', 'city', 'location',
#      'area_in_marla', 'bedrooms', 'baths', 'price']])

largest_indices = X_train['area_in_marla'].nlargest(10).index

# print(clean_df.loc[
#     largest_indices,
#     ['property_type', 'city', 'location',
#      'area_in_marla', 'bedrooms', 'baths', 'price']
# ])

Q1 = X_train['area_in_marla'].quantile(0.25)
Q3 = X_train['area_in_marla'].quantile(0.75)

IQR = Q3 - Q1

upper_bound = Q3 + 1.5 * IQR

# print("Q1:", Q1)
# print("Q3:", Q3)
# print("IQR:", IQR)
# print("Upper Bound:", upper_bound)

# print(
#     "Number of high-area outliers:",
#     (X_train['area_in_marla'] > upper_bound).sum()
# )

high_area_outliers = X_train[
    X_train['area_in_marla'] > upper_bound
]

# print(high_area_outliers['property_type'].value_counts())

property_outlier_analysis = pd.crosstab(
    clean_df.loc[X_train.index, 'property_type'],
    X_train['area_in_marla'] > upper_bound,
    normalize='index'
) * 100

# print(property_outlier_analysis.round(2))

# print(X_train['property_type'].value_counts())

area_by_type = X_train.groupby('property_type')['area_in_marla']

Q1 = area_by_type.quantile(0.25)
Q3 = area_by_type.quantile(0.75)
print(Q1)
print(Q3)
IQR = Q3 - Q1

upper_bounds = Q3 + (1.5 * IQR)

outlier_bounds = pd.DataFrame({
    'Q1': Q1,
    'Q3': Q3,
    'IQR': IQR,
    'Upper_Bound': upper_bounds
})

# print(outlier_bounds.round(2))
group_upper_bound = X_train['property_type'].map(upper_bounds)

group_outliers = (
    X_train['area_in_marla'] > group_upper_bound
)
# print(group_outliers)
# print("Global IQR outliers:",
#       (X_train['area_in_marla'] > 17.8).sum())

# print("Group-wise IQR outliers:",
#       group_outliers.sum())

# print("\nGroup-wise outliers by property type:")
# print(X_train.loc[group_outliers, 'property_type'].value_counts())

group_outlier_records = X_train.loc[group_outliers].copy()

group_outlier_records = group_outlier_records.join(
    clean_df[['price', 'location']]
)

# print(
#     group_outlier_records
#     .nlargest(20, 'area_in_marla')
# )

suspicious_indices = [68989, 149501]

# print(
#     clean_df.loc[
#         suspicious_indices,
#         [
#             'property_type',
#             'city',
#             'location',
#             'area_in_marla',
#             'price',
#             'bedrooms',
#             'baths'
#         ]
#     ].to_string()
# )

# print(
#     clean_df.loc[
#         suspicious_indices,
#         [
#             'property_type',
#             'area',
#             'Area Size',
#             'Area Type',
#             'area_in_marla'
#         ]
#     ].to_string()
# )

# print(
#     clean_df.groupby('property_type')['area_in_marla']
#     .agg(['count', 'min', 'median', 'max'])
#     .sort_values('max', ascending=False)
# )

area_summary = clean_df.groupby('property_type')['area_in_marla'].agg(
    ['median', 'max']
)

area_summary['max_to_median_ratio'] = (
    area_summary['max'] / area_summary['median']
)

# print(area_summary.sort_values(
#     'max_to_median_ratio',
#     ascending=False
# ).round(2))

# import matplotlib.pyplot as plt
# import seaborn as sns

# plt.figure(figsize=(12, 6))

# sns.boxplot(
#     data=X_train,
#     x='property_type',
#     y='area_in_marla'
# )

# plt.yscale('log')
# plt.xticks(rotation=45)
# plt.title('Area Distribution by Property Type')
# plt.xlabel('Property Type')
# plt.ylabel('Area in Marla (Log Scale)')

# plt.tight_layout()
# plt.show()

# print(
#     scaled_df['area_in_marla'].describe(
#         percentiles=[0.50, 0.90, 0.95, 0.99]
#     )
# )

robust_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

X_train_robust = robust_pipeline.fit_transform(
    X_train[numeric_features]
)

robust_scaled_df = pd.DataFrame(
    X_train_robust,
    columns=numeric_features,
    index=X_train.index
)

# print(
#     robust_scaled_df['area_in_marla'].describe(
#         percentiles=[0.50, 0.90, 0.95, 0.99]
#     )
# )

comparison_df = pd.DataFrame({
    'Original': X_train['area_in_marla'],
    'MinMaxScaler': scaled_df['area_in_marla'],
    'RobustScaler': robust_scaled_df['area_in_marla']
})

# print(comparison_df.describe().round(4))

# print("Median:",
#       robust_scaled_df['area_in_marla'].median())

# print("IQR:",
#       robust_scaled_df['area_in_marla'].quantile(0.75)
#       - robust_scaled_df['area_in_marla'].quantile(0.25))

# Total training records
total_records = len(X_train)

# Number of outlier records
outlier_count = group_outliers.sum()

# Percentage of outliers
outlier_percentage = (outlier_count / total_records) * 100

# print("Total records:", total_records)
# print("Outlier records:", outlier_count)
# print("Percentage affected:", outlier_percentage)

# Original maximum area by property type
# print("Before capping:")
# print(X_train.groupby('property_type')['area_in_marla'].max())

# Calculate hypothetical capped values
capped_area = X_train['area_in_marla'].clip(
    upper=group_upper_bound
)

# Maximum area after capping
# print("\nAfter capping:")
# print(capped_area.groupby(X_train['property_type']).max())

# Experiment A: Original data
X_train_original = X_train.copy()
X_test_original = X_test.copy()

# Experiment B: Data for capping experiment
X_train_capped = X_train.copy()
X_test_capped = X_test.copy()

# Cap training data
train_upper_bound = X_train_capped['property_type'].map(upper_bounds)

X_train_capped['area_in_marla'] = (
    X_train_capped['area_in_marla'].clip(upper=train_upper_bound)
)

# Cap testing data using the SAME training thresholds
test_upper_bound = X_test_capped['property_type'].map(upper_bounds)

X_test_capped['area_in_marla'] = (
    X_test_capped['area_in_marla'].clip(upper=test_upper_bound)
)

# print("Original maximum area:")
# print(
#     X_train_original.groupby('property_type')['area_in_marla'].max()
# )

# print("\nCapped maximum area:")
# print(
#     X_train_capped.groupby('property_type')['area_in_marla'].max()
# )

# print("\nOriginal training outliers:", group_outliers.sum())

# print(
#     "Capped training outliers:",
#     (
#         X_train_capped['area_in_marla'] >
#         X_train_capped['property_type'].map(upper_bounds)
#     ).sum()
# )

# Create an independent copy of the original pipeline
original_pipeline = clone(model_pipeline)

# Train on original data
original_pipeline.fit(X_train_original, y_train)

# Make predictions
y_pred_original = original_pipeline.predict(X_test_original)

# Create a fresh copy of the pipeline
capped_pipeline = clone(model_pipeline)

# Train using capped training data
capped_pipeline.fit(X_train_capped, y_train)

# Predict using capped testing data
y_pred_capped = capped_pipeline.predict(X_test_capped)

# Model A: Original data
mae_original = mean_absolute_error(y_test, y_pred_original)

rmse_original = np.sqrt(
    mean_squared_error(y_test, y_pred_original)
)

r2_original = r2_score(y_test, y_pred_original)


# Model B: Capped data
mae_capped = mean_absolute_error(y_test, y_pred_capped)

rmse_capped = np.sqrt(
    mean_squared_error(y_test, y_pred_capped)
)

r2_capped = r2_score(y_test, y_pred_capped)


# Comparison
results = pd.DataFrame({
    'Original': [mae_original, rmse_original, r2_original],
    'Capped': [mae_capped, rmse_capped, r2_capped]
}, index=['MAE', 'RMSE', 'R2'])

# print(results)

comparison_df = pd.DataFrame({
    'property_type': X_test_original['property_type'],
    'actual_price': y_test,
    'original_prediction': y_pred_original,
    'capped_prediction': y_pred_capped
}, index=y_test.index)

# print(comparison_df.head(20))

results_by_type = comparison_df.groupby('property_type').apply(
    lambda group: pd.Series({
        
        'Original_MAE': mean_absolute_error(
            group['actual_price'],
            group['original_prediction']
        ),
        'Capped_MAE': mean_absolute_error(
            group['actual_price'],
            group['capped_prediction']
        )
    })
)

# print(results_by_type)

# print(
#     comparison_df['property_type'].value_counts()
# )

farm_mask = X_train_original['property_type'] == 'Farm House'

farm_comparison = pd.DataFrame({
    'Original_Area': X_train_original.loc[farm_mask, 'area_in_marla'],
    'Capped_Area': X_train_capped.loc[farm_mask, 'area_in_marla']
})

# print(farm_comparison.describe())
# print("Capped records:",
#       (farm_comparison['Original_Area'] > 442.5).sum())

farm_outliers = X_train_original.loc[
    farm_mask & (X_train_original['area_in_marla'] > 442.5)
].copy()

farm_outliers['actual_price'] = y_train.loc[farm_outliers.index]
# print(farm_outliers.head(5))

# print(
#     farm_outliers.nlargest(10, 'area_in_marla')[
#         ['city', 'area_in_marla', 'bedrooms',
#          'baths', 'actual_price']
#     ]
# )

farm_df = X_train_original[
    X_train_original['property_type'] == 'Farm House'
].copy()

farm_df['actual_price'] = y_train.loc[farm_df.index]

# print(farm_df[['area_in_marla', 'actual_price']].corr())

farm_capped = X_train_capped[
    X_train_capped['property_type'] == 'Farm House'
].copy()

farm_capped['actual_price'] = y_train.loc[farm_capped.index]

# print(
#     farm_capped[['area_in_marla', 'actual_price']].corr()
# )

farm_comparison['actual_price'] = y_train.loc[farm_comparison.index]

# print(
#     farm_comparison.groupby(
#         farm_comparison['Original_Area'] > 442.5
#     )['actual_price'].agg(['count', 'mean', 'median', 'min', 'max'])
# )

# print(
#     farm_comparison.nsmallest(5, 'actual_price')[
#         ['Original_Area', 'actual_price']
#     ]
# )

suspicious_farm_indices = [165482, 121262, 112595, 84126, 125331]

# print(
#     clean_df.loc[
#         suspicious_farm_indices,
#         [
#             'property_type',
#             'city',
#             'location',
#             'area_in_marla',
#             'price',
#             'bedrooms',
#             'baths',
#             'date_added'
#         ]
#     ]
# )

suspicious_farm_indices = [165482, 121262, 112595, 84126, 125331]

# print(
#     df2.loc[
#         suspicious_farm_indices,
#         ['property_type', 'price', 'page_url']
#     ].to_string(index=False)
# )

# print(
#     df2.loc[
#         suspicious_farm_indices,
#         [
#             'property_type',
#             'purpose',
#             'price',
#             'area',
#             'Area Size',
#             'Area Type',
            
#             'page_url'
#         ]
#     ].to_string(index=False)
# )

clean_df.loc[165482, ['property_type', 'area_in_marla', 'price']]
clean_df.loc[165482, 'price'] = 30_000_000
# print(clean_df.loc[165482, ['property_type', 'area_in_marla', 'price']])
clean_df = clean_df.drop(index=121262)
# print(121262 in clean_df.index)

suspicious_farm_indices = [112595, 84126, 125331]

# print(clean_df.loc[
#     suspicious_farm_indices,
#     ['property_type', 'city', 'location',
#      'area_in_marla', 'price', 'bedrooms', 'baths','page_url']
# ])

X = clean_df[features]
y = clean_df['price']

price_categories = pd.qcut(y, q=5)

combined_strata = (
    clean_df['city'].astype(str) + "_" +
    price_categories.astype(str)
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=combined_strata
)
# print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

group_stats = X_train.groupby('property_type')['area_in_marla'].agg(
    Q1=lambda x: x.quantile(0.25),
    Q3=lambda x: x.quantile(0.75)
)

group_stats['IQR'] = group_stats['Q3'] - group_stats['Q1']

group_stats['Upper_Bound'] = (
    group_stats['Q3'] + 1.5 * group_stats['IQR']
)

# print(group_stats)

upper_bounds = group_stats['Upper_Bound']

group_upper_bound = X_train['property_type'].map(upper_bounds)

group_outliers = X_train['area_in_marla'] > group_upper_bound

# print("Outliers:", group_outliers.sum())
# print("Percentage:", group_outliers.mean() * 100)
X_train_original = X_train.copy()
X_test_original = X_test.copy()

X_train_capped = X_train.copy()
X_test_capped = X_test.copy()

train_upper_bound = X_train_capped['property_type'].map(upper_bounds)

X_train_capped['area_in_marla'] = (
    X_train_capped['area_in_marla'].clip(upper=train_upper_bound)
)
test_upper_bound = X_test_capped['property_type'].map(upper_bounds)

X_test_capped['area_in_marla'] = (
    X_test_capped['area_in_marla'].clip(upper=test_upper_bound)
)
capped_upper_bound = X_train_capped['property_type'].map(upper_bounds)

capped_outliers = (
    X_train_capped['area_in_marla'] > capped_upper_bound
)

# print("Original outliers:", group_outliers.sum())
# print("Capped outliers:", capped_outliers.sum())

# print(
#     X_train_capped.groupby('property_type')['area_in_marla'].max()
# )

from sklearn.base import clone

original_pipeline = clone(model_pipeline)
capped_pipeline = clone(model_pipeline)

original_pipeline.fit(X_train_original, y_train)
capped_pipeline.fit(X_train_capped, y_train)

y_pred_original = original_pipeline.predict(X_test_original)
y_pred_capped = capped_pipeline.predict(X_test_capped)

results = pd.DataFrame({
    'Original': [
        mean_absolute_error(y_test, y_pred_original),
        np.sqrt(mean_squared_error(y_test, y_pred_original)),
        r2_score(y_test, y_pred_original)
    ],
    'Capped': [
        mean_absolute_error(y_test, y_pred_capped),
        np.sqrt(mean_squared_error(y_test, y_pred_capped)),
        r2_score(y_test, y_pred_capped)
    ]
}, index=['MAE', 'RMSE', 'R2'])

# print(results)

comparison_df = pd.DataFrame({
    'property_type': X_test_original['property_type'],
    'actual_price': y_test,
    'original_prediction': y_pred_original,
    'capped_prediction': y_pred_capped
}, index=y_test.index)

comparison_df['original_error'] = abs(
    comparison_df['actual_price'] -
    comparison_df['original_prediction']
)

comparison_df['capped_error'] = abs(
    comparison_df['actual_price'] -
    comparison_df['capped_prediction']
)

mae_by_type = comparison_df.groupby('property_type').agg(
    Original_MAE=('original_error', 'mean'),
    Capped_MAE=('capped_error', 'mean')
)

# print(mae_by_type)

X_train_selective = X_train_original.copy()
X_test_selective = X_test_original.copy()

# Training data
train_mask = X_train_selective['property_type'] != 'Farm House'

train_bounds = X_train_selective['property_type'].map(upper_bounds)

X_train_selective.loc[train_mask, 'area_in_marla'] = (
    X_train_selective.loc[train_mask, 'area_in_marla']
    .clip(upper=train_bounds.loc[train_mask])
)


# Test data
test_mask = X_test_selective['property_type'] != 'Farm House'

test_bounds = X_test_selective['property_type'].map(upper_bounds)

X_test_selective.loc[test_mask, 'area_in_marla'] = (
    X_test_selective.loc[test_mask, 'area_in_marla']
    .clip(upper=test_bounds.loc[test_mask])
)

X_train_selective.groupby('property_type')['area_in_marla'].max()
X_train_original.groupby('property_type')['area_in_marla'].max()

selective_pipeline = clone(model_pipeline)

selective_pipeline.fit(X_train_selective, y_train)

y_pred_selective = selective_pipeline.predict(X_test_selective)

selective_metrics = {
    'MAE': mean_absolute_error(y_test, y_pred_selective),
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_selective)),
    'R2': r2_score(y_test, y_pred_selective)
}

# print(selective_metrics)
selective_comparison = pd.DataFrame({
    'property_type': X_test_original['property_type'],
    'actual_price': y_test,
    'original_prediction': y_pred_original,
    'capped_prediction': y_pred_capped,
    'selective_prediction': y_pred_selective
}, index=y_test.index)

mae_comparison = selective_comparison.groupby('property_type').apply(
    lambda group: pd.Series({
        'Original_MAE': mean_absolute_error(
            group['actual_price'], group['original_prediction']
        ),
        'Capped_MAE': mean_absolute_error(
            group['actual_price'], group['capped_prediction']
        ),
        'Selective_MAE': mean_absolute_error(
            group['actual_price'], group['selective_prediction']
        )
    })
)

# print(mae_comparison)
# clean_df[['property_type', 'area_in_marla', 'price']].isnull().sum()

missing_values = pd.DataFrame({
    'Missing_Count': clean_df.isnull().sum(),
    'Missing_Percentage': (clean_df.isnull().mean() * 100)
})

missing_values = missing_values.sort_values(
    by='Missing_Percentage',
    ascending=False
)

# print(missing_values)
# print(clean_df[
#     (clean_df['bedrooms'] == 0) |
#     (clean_df['baths'] == 0)
# ].shape[0])

# print(clean_df[
#     (clean_df['bedrooms'] == 0) &
#     (clean_df['baths'] == 0)
# ].shape[0])

# print(clean_df[clean_df['bedrooms'] == 0].shape[0])

# print(
#     clean_df.groupby('property_type')[['bedrooms', 'baths']].apply(
#     lambda group: ((group == 0).sum()/len(group) * 100).round(2)
# )
# )

# print(clean_df.groupby('property_type').apply(
#     lambda group: (
#         (group['bedrooms'] == 0) &
#         (group['baths'] == 0)
#     ).sum()
# ))

x_train_copy = X_train.copy()
x_test_copy = X_test.copy()

# Step 2: Replace zeros with NaN in bedrooms and baths
columns_to_replace = ['bedrooms', 'baths']

x_train_copy[columns_to_replace] = (
    x_train_copy[columns_to_replace].replace(0, np.nan)
)

x_test_copy[columns_to_replace] = (
    x_test_copy[columns_to_replace].replace(0, np.nan)
)

# Step 3: Check missing values in training data
# print("Training missing values:")
# print(x_train_copy[columns_to_replace].isnull().sum())

# # Step 4: Check missing values in testing data
# print("\nTesting missing values:")
# print(x_test_copy[columns_to_replace].isnull().sum())

# # Step 5: Verify original data remains unchanged
# print("\nOriginal training zeros:")
# print((X_train[columns_to_replace] == 0).sum())

# print("\nOriginal testing zeros:")
# print((X_test[columns_to_replace] == 0).sum())

# Step 1: Create a fresh copy of our existing pipeline
zero_imputed_pipeline = clone(model_pipeline)

# Step 2: Train the pipeline
zero_imputed_pipeline.fit(x_train_copy, y_train)

# Step 3: Make predictions
y_pred_zero_imputed = zero_imputed_pipeline.predict(x_test_copy)

# Step 4: Calculate evaluation metrics
zero_imputed_metrics = {
    'MAE': mean_absolute_error(y_test, y_pred_zero_imputed),
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_zero_imputed)),
    'R2': r2_score(y_test, y_pred_zero_imputed)
}

# print("Zero Treated as Missing:")
# print(zero_imputed_metrics)

def evaluate_model(y_true, y_pred):
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred)
    }

comparison = pd.DataFrame({
    'Original': evaluate_model(y_test, y_pred_original),
    'All_Capped': evaluate_model(y_test, y_pred_capped),
    'Selective_Capped': evaluate_model(y_test, y_pred_selective),
    'Zero_Imputed': evaluate_model(y_test, y_pred_zero_imputed)
})

# print(comparison)

# Step 1: Create a DataFrame containing actual prices and predictions

results = pd.DataFrame({
    'property_type': X_test['property_type'],
    'Actual_Price': y_test,
    'Original_Prediction': y_pred_original,
    'Zero_Imputed_Prediction': y_pred_zero_imputed
})

# Step 2: Calculate absolute errors

results['Original_Error'] = abs(
    results['Actual_Price'] - results['Original_Prediction']
)

results['Zero_Imputed_Error'] = abs(
    results['Actual_Price'] - results['Zero_Imputed_Prediction']
)

# Step 3: Calculate MAE for each property type

property_type_comparison = results.groupby('property_type').agg(
    Original_MAE=('Original_Error', 'mean'),
    Zero_Imputed_MAE=('Zero_Imputed_Error', 'mean'),
    Test_Records=('Actual_Price', 'count')
)

# Step 4: Calculate percentage improvement

property_type_comparison['Improvement_Percentage'] = (
    (property_type_comparison['Original_MAE'] -
     property_type_comparison['Zero_Imputed_MAE'])
    / property_type_comparison['Original_MAE']
) * 100

# print(property_type_comparison.sort_values(
#     by='Improvement_Percentage',
#     ascending=False
# ))


import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression

# --------------------------------
# STEP 1: Create copies of original data
# --------------------------------

X_train_indicator = X_train.copy()
X_test_indicator = X_test.copy()


# --------------------------------
# STEP 2: Create zero indicator features
# --------------------------------

X_train_indicator['bedrooms_was_zero'] = (
    (X_train['bedrooms'] == 0).astype(int)
)

X_train_indicator['baths_was_zero'] = (
    (X_train['baths'] == 0).astype(int)
)


X_test_indicator['bedrooms_was_zero'] = (
    (X_test['bedrooms'] == 0).astype(int)
)

X_test_indicator['baths_was_zero'] = (
    (X_test['baths'] == 0).astype(int)
)


# --------------------------------
# STEP 3: Define numerical features
# --------------------------------

numerical_features_with_indicators = numeric_features + [
    'bedrooms_was_zero',
    'baths_was_zero'
]


# --------------------------------
# STEP 4: Numerical preprocessing
# --------------------------------

numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())
])


# --------------------------------
# STEP 5: Categorical preprocessing
# --------------------------------

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    ))
])


# --------------------------------
# STEP 6: Combine preprocessing
# --------------------------------

preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numerical_features_with_indicators),
    ('cat', categorical_pipeline, categorical_features)
])


# --------------------------------
# STEP 7: Complete ML pipeline
# --------------------------------

indicator_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])

# STEP 8: Train the model
# ==========================================

indicator_pipeline.fit(X_train_indicator, y_train)


# ==========================================
# STEP 9: Make predictions
# ==========================================

y_pred_indicator = indicator_pipeline.predict(X_test_indicator)


# ==========================================
# STEP 10: Calculate evaluation metrics
# ==========================================

indicator_metrics = {
    'MAE': mean_absolute_error(y_test, y_pred_indicator),
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_indicator)),
    'R2': r2_score(y_test, y_pred_indicator)
}

# print("Zero Indicator Model Metrics:")
# print(indicator_metrics)


# ==========================================
# STEP 11: Compare all experiments
# ==========================================

def evaluate_model(y_true, y_pred):
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred)
    }


comparison = pd.DataFrame({
    'Original': evaluate_model(y_test, y_pred_original),
    'All_Capped': evaluate_model(y_test, y_pred_capped),
    'Selective_Capped': evaluate_model(y_test, y_pred_selective),
    'Zero_Imputed': evaluate_model(y_test, y_pred_zero_imputed),
    'Zero_Indicators': evaluate_model(y_test, y_pred_indicator)
})

# print("\nComplete Model Comparison:")
# print(comparison)


# Step 1: Create results DataFrame

results = pd.DataFrame({
    'property_type': X_test['property_type'],
    'Actual_Price': y_test,
    'Original_Prediction': y_pred_original,
    'Zero_Imputed_Prediction': y_pred_zero_imputed,
    'Zero_Indicators_Prediction': y_pred_indicator
})


# Step 2: Calculate absolute errors

results['Original_Error'] = (
    results['Actual_Price'] - results['Original_Prediction']
).abs()

results['Zero_Imputed_Error'] = (
    results['Actual_Price'] - results['Zero_Imputed_Prediction']
).abs()

results['Zero_Indicators_Error'] = (
    results['Actual_Price'] - results['Zero_Indicators_Prediction']
).abs()


# Step 3: Calculate group-wise MAE

property_type_comparison = results.groupby('property_type').agg(
    Original_MAE=('Original_Error', 'mean'),
    Zero_Imputed_MAE=('Zero_Imputed_Error', 'mean'),
    Zero_Indicators_MAE=('Zero_Indicators_Error', 'mean'),
    Test_Records=('Actual_Price', 'count')
)


# Step 4: Calculate percentage improvement

property_type_comparison['Indicator_Improvement_%'] = (
    (property_type_comparison['Original_MAE'] -
     property_type_comparison['Zero_Indicators_MAE'])
    / property_type_comparison['Original_MAE']
) * 100


property_type_comparison['Imputed_Improvement_%'] = (
    (property_type_comparison['Original_MAE'] -
     property_type_comparison['Zero_Imputed_MAE'])
    / property_type_comparison['Original_MAE']
) * 100


# Step 5: Display results

# print(property_type_comparison.sort_values(
#     by='Indicator_Improvement_%',
#     ascending=False
# ))

# print(X_train.head())

location_freq=X_train['location_grouped'].value_counts()
# print(location_freq.head(20))

x_train_copy1 = X_train.copy()
x_train_copy1['location_grouped']=x_train_copy1['location_grouped'].map(location_freq)

# print(x_train_copy1.head(20))

x_test_copy1 = X_test.copy()
x_test_copy1['location_grouped']=x_test_copy1['location_grouped'].map(location_freq)
# print(x_test_copy1.head(20))

# print(x_test_copy1['location_grouped'].isna().sum())

# 4. Separate numerical and categorical features
numerical_features_freq = [
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla',
    'location_grouped'
]

categorical_features_freq = [
    'property_type',
    'city'
]

# 5. Create numerical preprocessing pipeline
numeric_pipeline_freq = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())
])

# 6. Create categorical preprocessing pipeline
categorical_pipeline_freq = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    ))
])

# 7. Combine both pipelines
preprocessor_freq = ColumnTransformer([
    ('num', numeric_pipeline_freq, numerical_features_freq),
    ('cat', categorical_pipeline_freq, categorical_features_freq)
])

# 8. Create complete model pipeline
frequency_model_pipeline = Pipeline([
    ('preprocessor', preprocessor_freq),
    ('model', LinearRegression())
])

# 9. Train the model
frequency_model_pipeline.fit(x_train_copy1, y_train)

# 10. Make predictions
y_pred_frequency = frequency_model_pipeline.predict(x_test_copy1)

# 11. Evaluate the model

frequency_metrics = {
    'MAE': mean_absolute_error(y_test, y_pred_frequency),
    'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_frequency)),
    'R2': r2_score(y_test, y_pred_frequency)
}

# print("Frequency Encoding Model Metrics:")
# print(frequency_metrics)

numerical_features = [
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla'
]

categorical_features = [
    'property_type',
    'city',
    'location_grouped'
]

target_features = ['location_grouped']

numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', MinMaxScaler())
])


categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    ))
])

target_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', ce.TargetEncoder(
        smoothing=10,
        handle_unknown='value',
        handle_missing='value'
    ))
])

preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numerical_features),
    ('cat', categorical_pipeline, categorical_features),
    # ('target', target_pipeline, target_features)
])

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])

model_pipeline.fit(X_train, y_train)

y_pred = model_pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

# print({
#     'MAE': mae,
#     'RMSE': rmse,
#     'R2': r2
# })

model_pipeline.fit(X_train, y_train)

feature_names = (
    model_pipeline
    .named_steps['preprocessor']
    .get_feature_names_out()
)

print("Total transformed features:", len(feature_names))

print("\nFirst 30 feature names:")
print(feature_names[:30])