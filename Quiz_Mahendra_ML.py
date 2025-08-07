#!/usr/bin/env python
# coding: utf-8

# # Bagian 1 – Pengenalan dan Pemuatan Data

# In[846]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from scipy.stats import skew
from sklearn.preprocessing import StandardScaler


# In[847]:


import os
print(os.getcwd())


# ### 1.1. Muat file train.csv ke dalam sebuah DataFrame pandas.

# In[848]:


df = pd.read_csv('D:/Semester 5/Machine Learning/train.csv')


# ### 1.2. Tampilkan 5 baris pertama dan terakhir dari dataset. 

# In[849]:


df.head()


# In[850]:


df.tail()


# ### 1.3. Gunakan .info() untuk melihat struktur data. 

# In[851]:


df.info()


# ### 1.4. Pisahkan nama kolom ke dalam dua list:

# In[852]:


numerical_cols = []
categorical_cols = []

for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        numerical_cols.append(col)
    else:
        categorical_cols.append(col)

print("Kolom Numerik:")
print(numerical_cols)
print("\nKolom Kategorikal:")
print(categorical_cols)


# # Bagian 2 – Penanganan Missing Values Secara Sistematis

# ### 2.1. Buat sebuah DataFrame yang menampilkan:

# In[853]:


missing_count = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100

missing_df = pd.DataFrame({
    'Jumlah Missing' : missing_count,
    'Persentase Missing (%)' : missing_percent
})

missing_df = missing_df[missing_df['Jumlah Missing'] > 0]
missing_df = missing_df.sort_values(by='Jumlah Missing', ascending=False)

print(missing_df)


#  Imputasi Logis

# ### 2.2. Imputasi Logis

# In[854]:


# Kolom kategorikal yang akan diisi dengan 'None'
none_fill_cols = [
    'Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
    'BsmtFinType2', 'FireplaceQu', 'GarageType', 'GarageFinish',
    'GarageQual', 'GarageCond', 'PoolQC', 'Fence', 'MiscFeature', 'MasVnrType'
]

# Kolom numerik yang akan diisi dengan 0
zero_fill_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars', 'MasVnrArea']

# Imputasi nilai NaN dengan 'None'
df[none_fill_cols] = df[none_fill_cols].fillna('None')

# Imputasi nilai NaN dengan 0
df[zero_fill_cols] = df[zero_fill_cols].fillna(0)

# Periksa ulang apakah masih ada missing values di kolom yang telah diimputasi
df[none_fill_cols + zero_fill_cols].isnull().sum()


#  Imputasi Statistik 

# ### 2.3. Imputasi Statistik 

# In[855]:


# Imputasi LotFrontage dengan median berdasarkan Neighborhood
df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median())
)

# Imputasi MasVnrType dengan mode (kategori paling sering)
df['MasVnrType'] = df['MasVnrType'].fillna(df['MasVnrType'].mode()[0])

# Imputasi Electrical dengan mode
df['Electrical'] = df['Electrical'].fillna(df['Electrical'].mode()[0])

# MasVnrArea adalah numerik dan berkaitan dengan MasVnrType
# Jika MasVnrType = None maka area = 0 masuk akal
df['MasVnrArea'] = df['MasVnrArea'].fillna(0)


# ### 2.4. Pastikan bahwa tidak ada missing values yang tersisa di dataset.

# In[856]:


# Cek ulang apakah masih ada missing values
df.isnull().sum().sum()


# # Bagian 3 – Analisis Data Eksploratif (EDA) Lanjutan

# ### 3.1. Analisis Variabel Target (SalePrice)

# In[857]:


# Statistik deskriptif SalePrice
df['SalePrice'].describe()


# In[858]:


# Histogram SalePrice
plt.figure(figsize=(10, 5))
sns.histplot(df['SalePrice'], kde=True)
plt.title('Distribusi Awal SalePrice')
plt.xlabel('SalePrice')
plt.ylabel('Frequency')
plt.show()


# In[859]:


# QQ-Plot SalePrice
plt.figure(figsize=(6, 6))
stats.probplot(df['SalePrice'], dist="norm", plot=plt)
plt.title("QQ-Plot SalePrice")
plt.show()


# In[860]:


# Hitung skewness dan kurtosis
print("Skewness:", df['SalePrice'].skew())
print("Kurtosis:", df['SalePrice'].kurt())


# In[861]:


# Buat kolom baru dengan log-transform
df['SalePrice_log'] = np.log1p(df['SalePrice'])


# In[862]:


# Histogram SalePrice setelah transformasi
plt.figure(figsize=(10, 5))
sns.histplot(df['SalePrice_log'], kde=True)
plt.title('Distribusi SalePrice_log Setelah Transformasi Log')
plt.xlabel('SalePrice_log')
plt.ylabel('Frequency')
plt.show()


# In[863]:


# QQ-Plot SalePrice_log
plt.figure(figsize=(6, 6))
stats.probplot(df['SalePrice_log'], dist="norm", plot=plt)
plt.title("QQ-Plot SalePrice_log")
plt.show()


# In[864]:


# Hitung skewness dan kurtosis
print("Skewness:", df['SalePrice_log'].skew())
print("Kurtosis:", df['SalePrice_log'].kurt())


# Transformasi log berhasil:
# - Mengurangi skewness (ketimpangan)
# - Mengurangi dampak outlier
# - Membuat distribusi SalePrice lebih mendekati normal

# ### 3.2. Identifikasi Outlier Secara Visual

# In[865]:


# Scatter plot
plt.figure(figsize=(10, 6))
sns.scatterplot(x='GrLivArea', y='SalePrice_log', data=df)
plt.title('Scatter Plot: GrLivArea vs SalePrice_log')
plt.xlabel('GrLivArea (Above Ground Living Area)')
plt.ylabel('SalePrice (log-transformed)')
plt.show()


# In[866]:


# Cari outlier ekstrem
outliers = df[(df['GrLivArea'] > 4000) & (df['SalePrice_log'] < np.log1p(300000))]

# Tampilkan data outlier
outliers[['Id', 'GrLivArea', 'SalePrice', 'SalePrice_log']]


# ### 3.3. Analisis Hubungan antar Fitur 

# In[867]:


# Korelasi numerik terhadap SalePrice
correlation_matrix = df.corr(numeric_only=True)
top_corr_features = correlation_matrix['SalePrice'].sort_values(ascending=False)[1:11]  # Kecuali SalePrice itu sendiri

# Bar chart korelasi
plt.figure(figsize=(10, 6))
sns.barplot(x=top_corr_features.values, y=top_corr_features.index)
plt.title('Top 10 Korelasi Terhadap SalePrice')
plt.xlabel('Korelasi')
plt.ylabel('Fitur')
plt.tight_layout()
plt.show()


# In[868]:


# Violin plot distribusi SalePrice_log berdasarkan OverallQual
plt.figure(figsize=(10, 6))
sns.violinplot(x='OverallQual', y='SalePrice_log', data=df)
plt.title('Distribusi SalePrice_log berdasarkan OverallQual')
plt.xlabel('OverallQual')
plt.ylabel('SalePrice_log')
plt.tight_layout()
plt.show()


# In[869]:


# Regplot YearBuilt vs SalePrice
plt.figure(figsize=(10, 6))
sns.regplot(x='YearBuilt', y='SalePrice', data=df, scatter_kws={'alpha':0.5})
plt.title('Hubungan antara YearBuilt dan SalePrice')
plt.xlabel('YearBuilt')
plt.ylabel('SalePrice')
plt.tight_layout()
plt.show()


# Kesimpulan
# - Tahun pembangunan (YearBuilt) adalah fitur penting yang memiliki korelasi positif dengan harga.
# - Namun, hubungan ini tidak sepenuhnya linear, dan terdapat faktor lain (seperti kualitas, lokasi, renovasi) yang memengaruhi harga rumah.
# - Untuk model prediksi, YearBuilt sangat relevan, tetapi sebaiknya digabungkan dengan fitur-fitur lain.

# # Bagian 4 – Pembersihan dan Koreksi Inkonsistensi

# ### 4.1. Penghapusan Outlier Bertarget 

# In[870]:


# Jumlah awal
print("Jumlah baris awal:", len(df))

# Hapus outlier: GrLivArea > 4000 dan SalePrice < 300000
df = df[~((df['GrLivArea'] > 4000) & (df['SalePrice'] < 300000))]

# Jumlah setelah penghapusan
print("Jumlah baris setelah penghapusan:", len(df))


# ### 4.2. Pemeriksaan dan Perbaikan Konsistensi Data 

# In[871]:


# Temukan baris yang bermasalah
mask_garage_error = df['GarageYrBlt'] > df['YrSold']
print("Jumlah baris dengan GarageYrBlt > YrSold:", mask_garage_error.sum())

# Koreksi: ganti nilai GarageYrBlt menjadi YrSold
df.loc[mask_garage_error, 'GarageYrBlt'] = df.loc[mask_garage_error, 'YrSold']


# In[872]:


# Cek jumlah duplikat
duplicate_rows = df.duplicated()
print("Jumlah baris duplikat:", duplicate_rows.sum())

# Hapus duplikat
df = df.drop_duplicates()

# Final jumlah baris
print("Jumlah baris setelah pembersihan:", len(df))


# ### 4.3. Standarisasi Nama Kolom 

# In[873]:


# Standarisasi nama kolom:
df.columns = df.columns.str.lower().str.replace(' ', '_')

# Tampilkan 5 nama kolom pertama untuk verifikasi
print("Nama kolom setelah distandarkan:")
print(df.columns[:5].tolist())


# In[874]:


df.head()


# # Bagian 5 – Feature Engineering dan Preprocessing Tingkat Lanjut

# ### 5.1. Transformasi Fitur Miring

# In[875]:


# Ambil semua kolom numerik (kecuali id)
numeric_feats = df.select_dtypes(include=[np.number]).drop(columns=['id'])

# Hitung skewness
skewed_feats = numeric_feats.apply(lambda x: skew(x.dropna()))
skewed_feats = skewed_feats[skewed_feats > 0.75].sort_values(ascending=False)

# Cetak nama-nama kolom yang miring
print("Fitur miring (skewness > 0.75):")
print(skewed_feats)

# Terapkan transformasi log1p untuk fitur miring
df[skewed_feats.index] = df[skewed_feats.index].apply(lambda x: np.log1p(x))


# ### 5.2. Feature Engineering (Pembuatan Fitur Baru) 

# In[876]:


# Membuat fitur TotalSF (Total Square Footage)
df['totalsf'] = df['totalbsmtsf'] + df['1stflrsf'] + df['2ndflrsf']
# Membuat fitur TotalBath (Total Bathrooms)
df['totalbath'] = df['bsmtfullbath'] + df['fullbath'] + 0.5 * (df['bsmthalfbath'] + df['halfbath'])
# Membuat fitur IsRemodeled
df['isremodeled'] = (df['yearremodadd'] != df['yearbuilt']).astype(int)

# Tampilkan hasil untuk verifikasi
df[['totalbsmtsf', '1stflrsf', '2ndflrsf', 'bsmtfullbath', 'fullbath', 'bsmthalfbath', 'halfbath', 'yearremodadd', 'yearbuilt']].head()


# In[877]:


# Opsional: Hapus kolom-kolom yang digabung
df.drop([
    'totalbsmtsf', '1stflrsf', '2ndflrsf',
    'bsmtfullbath', 'fullbath', 'bsmthalfbath', 'halfbath',
    'yearremodadd', 'yearbuilt'
], axis=1, inplace=True)
# Tampilkan hasil untuk verifikasi
df[['totalsf', 'totalbath', 'isremodeled']].head()


# ### 5.3. Encoding Variabel Kategorikal 

# In[878]:


# 1. Ordinal Encoding
quality_cols = ['exterqual', 'bsmtqual', 'kitchenqual', 'heatingqc', 'garagequal', 'garagecond', 'bmstcond']
quality_mapping = {'Po':1, 'Fa':2, 'TA':3, 'Gd':4, 'Ex':5}

for col in quality_cols:
    if col in df.columns:
        df[col] = df[col].map(quality_mapping)


# In[879]:


# 2. Gabungkan kategori langka (frekuensi < 1%) menjadi 'Other'
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    freq = df[col].value_counts(normalize=True)
    rare_labels = freq[freq < 0.01].index
    df[col] = df[col].replace(rare_labels, 'Other')


# In[880]:


# 3. One-Hot Encoding (drop_first=True)
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Cek hasil akhir
print("Jumlah kolom setelah encoding:", df.shape[1])
print(df.head())


# ### 5.4. Finalisasi dan Standardisasi

# In[881]:


# 1. Pisahkan target
X = df.drop(columns=['saleprice', 'saleprice_log'])  # Fitur
y = df['saleprice_log']                              # Target log-transform

# 2. Standardisasi fitur numerik
numeric_cols = X.select_dtypes(include=[np.number]).columns
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# 3. Gabungkan kembali jika ingin melihat DataFrame final dengan target
final_df = pd.concat([X, y], axis=1)

# 4. Tampilkan beberapa baris
print("Ukuran DataFrame final:", final_df.shape)
final_df.head()


# In[882]:


df.info()


# # Struktur Akhir Dataset

# In[ ]:


Struktur akhir dataset yang telah diproses sepenuhnya dan siap digunakan untuk pemodelan memiliki karakteristik yang rapi, lengkap, dan sesuai dengan standar input algoritma machine learning. Seluruh kolom kategorik telah diubah menjadi bentuk numerik. Untuk kolom dengan urutan kualitas seperti ExterQual, BsmtQual, KitchenQual, dan sebagainya, telah diterapkan teknik ordinal encoding dengan skala dari 1 (terburuk) hingga 5 (terbaik). Sementara itu, kolom kategorik lainnya telah diubah menggunakan one-hot encoding, sehingga menghasilkan fitur-fitur dummy yang merepresentasikan kategori dalam bentuk biner.
Selanjutnya, seluruh missing value (NaN) yang ada pada dataset telah ditangani. Kolom numerik diisi menggunakan median untuk menjaga kestabilan data terhadap outlier, sedangkan kolom kategorik diisi dengan nilai paling sering (modus) atau label khusus seperti 'None'. Proses ini memastikan bahwa tidak ada lagi nilai kosong yang dapat mengganggu proses pelatihan model.
Untuk meningkatkan performa algoritma yang sensitif terhadap skala data seperti regresi atau SVM, seluruh fitur numerik telah dilakukan standarisasi menggunakan StandardScaler, sehingga setiap kolom memiliki nilai rata-rata 0 dan standar deviasi 1. Selain itu, kolom-kolom numerik yang memiliki distribusi miring (skewed) telah ditransformasikan menggunakan fungsi log (np.log1p) untuk mendekati distribusi normal.
Terakhir, variabel target SalePrice telah dipisahkan dari fitur prediktor, dan jika diperlukan, dapat juga ditransformasi ke bentuk log untuk meningkatkan normalitas distribusi target. Hasil akhir dari semua proses ini adalah dataset yang sepenuhnya numerik, bebas missing value, terstandarisasi, dan siap digunakan untuk proses pemodelan menggunakan berbagai algoritma machine learning.


# In[886]:


# Export ke file CSV
final_df.to_csv('DatasetFinal_HousePrices.csv', index=False)

