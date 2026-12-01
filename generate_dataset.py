
import numpy as np
import pandas as pd
from pathlib import Path

# Agar data dapat dihasilkan kembali secara konsisten
np.random.seed(42)

# Jumlah data
jumlah_data = 500

# Membuat variabel input
berat_badan = np.random.uniform(45, 90, jumlah_data)
suhu = np.random.uniform(20, 35, jumlah_data)
aktivitas_fisik = np.random.uniform(0, 4, jumlah_data)
durasi_tidur = np.random.uniform(5, 9, jumlah_data)

# Variasi acak
noise = np.random.normal(0, 0.15, jumlah_data)

# Menghasilkan target berdasarkan rumus simulasi
kebutuhan_air = (
    berat_badan * 0.03
    + (suhu - 25) * 0.05
    + aktivitas_fisik * 0.2
    + durasi_tidur * 0.01
    + noise
)

# Membentuk dataset
df = pd.DataFrame({
    "berat_badan": berat_badan.round(2),
    "suhu": suhu.round(2),
    "aktivitas_fisik": aktivitas_fisik.round(2),
    "durasi_tidur": durasi_tidur.round(2),
    "kebutuhan_air": kebutuhan_air.round(2)
})

# Membuat folder dataset
Path("dataset").mkdir(exist_ok=True)

# Menyimpan dataset
df.to_csv("dataset/dataset.csv", index=False)

# Menampilkan hasil
print("Dataset berhasil dibuat!")
print("Jumlah data:", len(df))
print("\nLima data pertama:")
print(df.head())

print("\nJumlah missing values:")
print(df.isnull().sum())
