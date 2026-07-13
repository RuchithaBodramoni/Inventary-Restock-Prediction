import tkinter as tk
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("retail_store_inventory.csv")

# Encode categorical columns
categorical_cols = df.select_dtypes(include='object').columns

for col in categorical_cols:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])

# Remove unnecessary columns
df.drop(['Store ID', 'Product ID'], axis=1, inplace=True)

# Features and Target
X = df.drop('Units Sold', axis=1)
y = df['Units Sold']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# TRAIN MODEL
# ==========================

model = RandomForestRegressor(
    n_estimators=20,
    random_state=42,
    n_jobs=-1
)

print("Training Model...")
model.fit(X_train, y_train)
print("Model Training Completed")

# ==========================
# PREDICTION FUNCTION
# ==========================

def predict():

    # Select random record from test data
    sample = X_test.sample(1)

    inventory = int(sample['Inventory Level'].values[0])

    predicted_units = int(model.predict(sample)[0])

    if predicted_units > inventory:

        restock = predicted_units - inventory

        result = (
            f"Predicted Units Sold: {predicted_units}\n\n"
            f"⚠ Restock Needed\n"
            f"Suggested Quantity: {restock}"
        )

    else:

        result = (
            f"Predicted Units Sold: {predicted_units}\n\n"
            f"✅ Stock Sufficient"
        )

    # ==========================
    # RESULT WINDOW
    # ==========================

    result_window = tk.Toplevel(root)
    result_window.title("Prediction Result")
    result_window.geometry("400x300")
    result_window.configure(bg="#e8f5e9")

    result_label = tk.Label(
        result_window,
        text=result,
        font=("Arial", 14, "bold"),
        bg="#e8f5e9",
        fg="darkgreen",
        justify="center"
    )

    result_label.pack(pady=50)

    # ==========================
    # GRAPH
    # ==========================

    plt.figure(figsize=(6,5))

    values = [inventory, predicted_units]

    labels = [
        "Current Inventory",
        "Predicted Demand"
    ]

    plt.bar(labels, values)

    plt.title("Inventory vs Predicted Demand")

    plt.ylabel("Units")

    plt.show()

# ==========================
# GUI
# ==========================

root = tk.Tk()

root.title("Inventory Restock Prediction System")

root.geometry("500x350")

root.configure(bg="#dff6ff")

title = tk.Label(
    root,
    text="Inventory Restock Prediction System",
    font=("Arial", 18, "bold"),
    bg="#dff6ff",
    fg="#003366"
)

title.pack(pady=50)

info = tk.Label(
    root,
    text="Click the button below to predict demand",
    font=("Arial", 11),
    bg="#dff6ff"
)

info.pack()

predict_button = tk.Button(
    root,
    text="Predict Demand",
    font=("Arial", 14, "bold"),
    bg="#007acc",
    fg="white",
    width=18,
    command=predict
)

predict_button.pack(pady=40)

root.mainloop()