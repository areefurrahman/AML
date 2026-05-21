import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import joblib

# Load dataset
df = pd.read_csv("data.csv")

# Remove missing values
df = df.dropna()

# Drop unnecessary column
df = df.drop("user_id", axis=1)

# Encode categorical columns
le_gender = LabelEncoder()
le_device = LabelEncoder()

df["gender"] = le_gender.fit_transform(df["gender"])
df["device_type"] = le_device.fit_transform(df["device_type"])

# ✅ Selected important features only
selected_features = [
    "age", "gender", "device_type",
    "time_on_site", "pages_viewed",
    "previous_purchases", "cart_items",
    "discount_seen"
]

X = df[selected_features]
y = df["purchase"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4)

# Train model
model = GaussianNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Plot
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j], ha='center')

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("static/plot.png")
plt.close()

# Save model + encoders
joblib.dump(model, "model.joblib")
joblib.dump(le_gender, "gender_encoder.joblib")
joblib.dump(le_device, "device_encoder.joblib")

print("Model saved successfully!")