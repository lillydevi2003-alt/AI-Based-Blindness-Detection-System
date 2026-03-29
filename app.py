from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

# Folder to store uploaded images
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ✅ Create uploads folder if not exists (IMPORTANT)
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load trained model
try:
    model = tf.keras.models.load_model("glaucoma_model.h5")
    print("Model loaded successfully")
except:
    print("Error loading model. Make sure glaucoma_model.h5 exists")

IMG_SIZE = 224

# Prediction function
def predict_image(img_path):
    try:
        img = cv2.imread(img_path)

        if img is None:
            return "Invalid Image", 0

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

        prediction = model.predict(img)[0][0]

        if prediction > 0.5:
            result = "Normal eye"
        else:
            result = "Glaucoma  Detected"

        confidence = round(float(prediction) * 100, 2)

        return result, confidence

    except Exception as e:
        return f"Error: {str(e)}", 0


# Home page
@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        if "file" not in request.files:
            return "No file uploaded"

        file = request.files["file"]

        if file.filename == "":
            return "No selected file"

        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            result, confidence = predict_image(filepath)

            return render_template(
                "result.html",
                result=result,
                confidence=confidence,
                image=filepath
            )

    return render_template("index.html")


# Run app
if __name__ == "__main__":
    app.run(debug=True)