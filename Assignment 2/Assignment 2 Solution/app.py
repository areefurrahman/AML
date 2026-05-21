from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model and encoders
model = joblib.load("model.joblib")
le_gender = joblib.load("gender_encoder.joblib")
le_device = joblib.load("device_encoder.joblib")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    age = float(request.form['age'])
    gender = request.form['gender']
    device = request.form['device']
    time_on_site = float(request.form['time_on_site'])
    pages_viewed = int(request.form['pages_viewed'])
    previous_purchases = int(request.form['previous_purchases'])
    cart_items = int(request.form['cart_items'])
    discount_seen = int(request.form['discount_seen'])

    # Encode categorical
    gender = le_gender.transform([gender])[0]
    device = le_device.transform([device])[0]

    # Order MUST match model
    input_data = [[
        age, gender, device,
        time_on_site, pages_viewed,
        previous_purchases, cart_items,
        discount_seen
    ]]

    prediction = model.predict(input_data)[0]

    result = "Purchase" if prediction == 1 else "No Purchase"

    return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)