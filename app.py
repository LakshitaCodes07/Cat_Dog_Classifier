from flask import Flask, render_template, request, jsonify
from tensorflow import keras
from PIL import Image
import numpy as np

app = Flask(__name__)

# Load the trained model
model = keras.models.load_model("cat_dog_cnn.keras")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    image = Image.open(file).convert("RGB")
    image = image.resize((32, 32))

    image = np.array(image).astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)

    probability = float(prediction[0][0])

    if probability >= 0.5:
        animal = "Dog"
        emoji = "🐶"
        confidence = probability * 100
    else:
        animal = "Cat"
        emoji = "🐱"
        confidence = (1 - probability) * 100

    return jsonify({
        "animal": animal,
        "emoji": emoji,
        "confidence": round(confidence, 2)
    })


if __name__ == "__main__":
    app.run()
