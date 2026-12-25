
from flask import Flask, request, jsonify
import joblib
from pathlib import Path

# Initialize Flask application
app = Flask(__name__)

# Define model location
MODEL_PATH = Path(__file__).parent / "artifacts" / "model.pkl"


# Load model, train if it doesn't exist
def load_model():
    if not MODEL_PATH.exists():
        print("Model not found. Training a new model...")

        import train
        train.main()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not created: {MODEL_PATH}"
        )

    print("Loading trained model...")
    return joblib.load(MODEL_PATH)


# Load model when application starts
model = load_model()


# Homepage
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Welcome to my ML Prediction API",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "predict": "/predict"
        }
    })


# Health check endpoint
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None
    })


# Prediction endpoint
@app.route("/predict", methods=["POST"])
def predict():

    # Check that request contains valid JSON
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Request must contain valid JSON"
        }), 400

    # Check that features exist
    if "features" not in data:
        return jsonify({
            "error": "Missing required field: features"
        }), 400

    features = data["features"]

    # Validate feature format
    if not isinstance(features, list) or not features:
        return jsonify({
            "error": "Features must be a non-empty list"
        }), 400

    try:
        # Generate prediction
        prediction = model.predict([features])

        return jsonify({
            "prediction": int(prediction[0])
        }), 200

    except (ValueError, TypeError) as e:
        return jsonify({
            "error": str(e)
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "An internal prediction error occurred"
        }), 500


# Start Flask application
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False
    )
