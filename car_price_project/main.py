# ================================
# Used Car Price Prediction Project
# ================================

# 1. Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load dataset
data = pd.read_csv("data.csv")

# --- Normalize column names (lowercase, replace spaces with underscores) ---
data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")

# 3. Clean dataset
# Remove rows with missing target (price)
data = data.dropna(subset=["price"])

# Fill missing values in categorical columns
categorical_cols = ["brand", "model", "fuel_type", "transmission", "owner"]
for col in categorical_cols:
    if col in data.columns:
        data[col] = data[col].fillna("Unknown")

# Fill missing values in numeric columns
numeric_cols = ["year", "mileage", "km_driven"]
for col in numeric_cols:
    if col in data.columns:
        data[col] = data[col].fillna(data[col].median())

# Convert price column to numeric (remove $, commas if present)
data["price"] = data["price"].replace(r'[\$,]', '', regex=True).astype(float)

# 4. Preprocess categorical data
label_encoders = {}
for col in categorical_cols:
    if col in data.columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

# 5. Define features and target
feature_cols = [col for col in ["brand", "model", "year", "mileage", "km_driven", "fuel_type", "transmission", "owner"] if col in data.columns]
X = data[feature_cols]
y = data["price"]

# 6. Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Train models
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(X_train, y_train)

# 8. Evaluate models
def evaluate_model(model, X_test, y_test, name="Model"):
    y_pred = model.predict(X_test)
    print(f"\n{name} Evaluation:")
    print("Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
    print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))
    return y_pred

lr_preds = evaluate_model(lr_model, X_test, y_test, "Linear Regression")
rf_preds = evaluate_model(rf_model, X_test, y_test, "Random Forest Regressor")

# 9. Plot Actual vs Predicted (optional)
plt.figure(figsize=(8,6))
plt.scatter(y_test, lr_preds, color="blue", label="Linear Regression")
plt.scatter(y_test, rf_preds, color="green", label="Random Forest", alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.legend()
plt.show()

# 10. User Input Prediction System
def predict_price(brand, model, year, mileage, fuel_type, transmission, owner, model_choice="rf"):
    # Encode categorical inputs safely
    def safe_encode(col, value):
        if col in label_encoders:
            le = label_encoders[col]
            if value in le.classes_:
                return le.transform([value])[0]
            else:
                return 0  # fallback for unseen values
        return 0

    brand_encoded = safe_encode("brand", brand)
    model_encoded = safe_encode("model", model)
    fuel_encoded = safe_encode("fuel_type", fuel_type)
    trans_encoded = safe_encode("transmission", transmission)
    owner_encoded = safe_encode("owner", owner)

    # Handle mileage/km_driven
    mileage_val = mileage
    km_val = mileage  # same input used for both if dataset has km_driven

    input_data = []
    for col in feature_cols:
        if col == "brand": input_data.append(brand_encoded)
        elif col == "model": input_data.append(model_encoded)
        elif col == "year": input_data.append(year)
        elif col == "mileage": input_data.append(mileage_val)
        elif col == "km_driven": input_data.append(km_val)
        elif col == "fuel_type": input_data.append(fuel_encoded)
        elif col == "transmission": input_data.append(trans_encoded)
        elif col == "owner": input_data.append(owner_encoded)

    input_data = np.array([input_data])

    if model_choice == "lr":
        prediction = lr_model.predict(input_data)[0]
    else:
        prediction = rf_model.predict(input_data)[0]

    print(f"\nPredicted Car Price: ${prediction:,.2f}")

# Example usage:
# predict_price("Toyota", "Corolla", 2018, 40000, "Petrol", "Manual", "First Owner", model_choice="rf")
