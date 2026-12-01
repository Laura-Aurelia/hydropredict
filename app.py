
from flask import Flask, render_template, request
import pandas as pd
import pickle
import math
from pathlib import Path

app = Flask(__name__)

# Lokasi folder project
BASE_DIR = Path(__file__).resolve().parent

# Memuat model hasil training
with open(BASE_DIR / "model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    values = {
        "berat_badan": 60,
        "suhu": 28,
        "aktivitas_fisik": 2,
        "durasi_tidur": 7
    }

    if request.method == "POST":
        try:
            # Mengambil input dari form
            batas = {
                "berat_badan": (45, 90),
                "suhu": (20, 35),
                "aktivitas_fisik": (0, 4),
                "durasi_tidur": (5, 9)
            }

            for nama, (minimum, maksimum) in batas.items():
                nilai = float(request.form[nama])

                if not math.isfinite(nilai) or not minimum <= nilai <= maksimum:
                    raise ValueError("Input berada di luar rentang dataset.")

                values[nama] = nilai

            # Membentuk data sesuai fitur training
            data_input = pd.DataFrame({
                "berat_badan": [values["berat_badan"]],
                "suhu": [values["suhu"]],
                "aktivitas_fisik": [values["aktivitas_fisik"]],
                "durasi_tidur": [values["durasi_tidur"]]
            })

            # Melakukan prediksi menggunakan model.pkl
            hasil = model.predict(data_input)

            prediction = round(float(hasil[0]), 2)

        except (ValueError, KeyError):
            error = "Masukkan angka sesuai rentang yang tersedia."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        values=values
    )


if __name__ == "__main__":
    app.run(debug=False)
