from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__, template_folder="templates")

# Load model and scaler
loaded_model = joblib.load("xgb_house_price_model.pkl")
scaler = joblib.load("scaler.pkl")

# Get training feature names
train_columns = scaler.feature_names_in_

@app.route("/", methods=["GET", "POST"])
def home():
    predicted_price = None
    if request.method == "POST":
        try:
            # Get form values
            input_dict = {
                "room_bed": [float(request.form.get("room_bed", 3))],
                "room_bath": [float(request.form.get("room_bath", 2))],
                "living_measure": [float(request.form.get("living_measure", 1500))],
                "lot_measure": [float(request.form.get("lot_measure", 5000))],
                "quality": [float(request.form.get("quality", 7))],
                "basement": [float(request.form.get("basement", 0))],
                "yr_built": [float(request.form.get("yr_built", 2000))],
                "yr_renovated": [float(request.form.get("yr_renovated", 0))],
                "furnished": [int(request.form.get("furnished", 0))],
                "ceil_1": [int(request.form.get("ceil_1", 0))],
                "coast_1": [int(request.form.get("coast_1", 0))],
                "condition_2": [int(request.form.get("condition_2", 0))]
            }

            # Convert to DataFrame
            input_df = pd.DataFrame(input_dict)

            # Add missing columns with 0
            for col in train_columns:
                if col not in input_df.columns:
                    input_df[col] = 0

            # Align columns
            input_df = input_df[train_columns]

            # Scale input
            input_scaled = scaler.transform(input_df)

            # Predict price
            predicted_price = loaded_model.predict(input_scaled)[0]
            predicted_price = round(predicted_price, 2)

        except Exception as e:
            return f"Error: {e}"

    return render_template("index.html", predicted_price=predicted_price)

if __name__ == "__main__":
    app.run(debug=True)
