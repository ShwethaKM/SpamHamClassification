from pathlib import Path
import pandas as pd
import joblib
from src.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]

config = load_config()
model_path = PROJECT_ROOT / Path(config['paths']['model_path'])
threshold = config['prediction']['threshold']
#MODEL_PATH = PROJECT_ROOT / "models" / "spam_ham_classifier_pipeline.joblib"

def load_model():

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run python -m src.train first."
        )

    return joblib.load(model_path)


def predict_message(message, threshold=threshold):

    model = load_model()

    input_data_frame = pd.DataFrame({'text':[message]})

    probabilities = model.predict_proba(input_data_frame)

    spam_probability = probabilities[0, 1]

    prediction = int(spam_probability >= threshold)

    return {
        "message": message,
        "spam_probability": spam_probability,
        "prediction": prediction,
        "label": "Spam" if prediction == 1 else "Ham",
        "threshold": threshold
    }

# if __name__ == "__main__":

#     #message = "Congratulations! You won a free prize. Call now!"
#     message = "Earn ₹50,000 per month working from home. Register today!"
#     result_05 = predict_message(message, threshold=0.5)
# #    result_06 = predict_message(message, threshold=0.6)
#     #result = predict_message(message)

#     print(result_05)
    #print(result_06)