
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Membaca dataset
df = pd.read_csv("dataset/dataset.csv")

# 2. Menentukan fitur dan target
X = df[[
    "berat_badan",
    "suhu",
    "aktivitas_fisik",
    "durasi_tidur"
]]

y = df["kebutuhan_air"]

# 3. Membagi dataset 80:20
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 4. Membuat model Linear Regression
model = LinearRegression()

# 5. Melakukan training
model.fit(X_train, y_train)

# 6. Prediksi data testing
y_pred = model.predict(X_test)

# 7. Evaluasi model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("=== HASIL TRAINING MODEL ===")
print("Total dataset :", len(df))
print("Data training :", len(X_train))
print("Data testing  :", len(X_test))

print("\n=== EVALUASI MODEL ===")
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# 8. Menampilkan koefisien
print("\n=== KOEFISIEN MODEL ===")

for fitur, koefisien in zip(X.columns, model.coef_):
    print(f"{fitur}: {koefisien:.4f}")

print(f"Intercept: {model.intercept_:.4f}")

# 9. Menyimpan model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel berhasil disimpan sebagai model.pkl")

# 10. Menguji prediksi data baru
data_baru = pd.DataFrame({
    "berat_badan": [60],
    "suhu": [28],
    "aktivitas_fisik": [2],
    "durasi_tidur": [7]
})

hasil = model.predict(data_baru)

print("\n=== UJI PREDIKSI DATA BARU ===")
print("Berat badan    : 60 kg")
print("Suhu           : 28 C")
print("Aktivitas fisik: 2 jam")
print("Durasi tidur   : 7 jam")
print(f"Prediksi       : {hasil[0]:.2f} liter/hari")
