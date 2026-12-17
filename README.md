# Spam-Ham Classification using Supervisied Machine Learning Algorithms

## 1. Project Overview

This project implements a Machine Learning-based Spam-Ham Classification system that identifies whether a given text message is Spam or Ham (Legitimate message).

The project uses Natural Language Processing (NLP) techniques for text preprocessing and TF-IDF for feature extraction.Supervised Machine learning algorithms such as LogisticRegression,MultinomialNB and SVC are evaluated, and the best-performing model based on f1 score is selected for prediction.

A FastAPI application provides a REST API endpoint for real-time message classification.

## 2. Project Objectives

- Clean and preprocess text messages using NLP.
- Convert text into numerical features using TF-IDF.
- Train and compare LogisticRegression,MultinomialNB and SVC models.
- Handle class imbalance using appropriate evaluation techniques.
- Evaluate model performance using classification metrics.
- Deploy the trained model using FastAPI.
- Predict whether a new message is Spam or Ham.

 Entire procsses before fitting the model is embedded in pipeline

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| spaCy | Text preprocessing and lemmatization |
| TF-IDF | Text feature extraction |
| PyYAML | Configuration management |
| Joblib | Model serialization |
| FastAPI | REST API development |
| Uvicorn | API server |

## 4. Project Structure

```text
spam-ham-classifier/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── tests/
│
├── requirements.txt
└── README.md
```

## 5. Installation and Setup

### Step 1: Clone the repository

```bash
git clone <your-github-repository-url>
cd spam-ham-classifier
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Download spaCy language model

```bash
python -m spacy download en_core_web_sm
```

## 6. Model Training

Data set is split into 80% train_data and 20% test data

Run the training module from the project root:

```bash
python -m src.train
```

The training process includes:

1. Loading the dataset.
2. Splitting data into training and testing sets.
3. Text preprocessing.
4. TF-IDF feature extraction.
5. Model training and comparison.
6. Cross-validation.
7. Selecting the best-performing model.
8. Saving the trained pipeline using Joblib.

## 7. Model Evaluation

<!-- Run:

```bash
python -m src.evaluate
``` -->

The model is evaluated using 20% test data:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix

## 8. Prediction

The trained model can classify new messages as Spam or Ham.

Example:

```python
message = "Congratulations! You have won a free prize. Claim now!"

prediction = model.predict([message])
probability = model.predict_proba([message])

print(prediction)
print(probability)
```

Class labels:

- 0 = Ham
- 1 = Spam

## 9. FastAPI Deployment

Start the API server from the project root:

```bash
python -m uvicorn api.main:app --reload
```

Open the Swagger documentation:

http://127.0.0.1:8000/docs

### Prediction Endpoint

**Method:** POST

**Endpoint:** `/predict`

Example request:

```json
{
    "message": "Congratulations! You have won a free ticket. Call now!"
}
```

Example response:

```json
{
    "message": "Congratulations! You have won a free ticket. Call now!",
    "spam_probability": 0.7474,
    "prediction": 1,
    "label": "Spam",
    "threshold": 0.5
}
```

The probability shown is illustrative; actual values depend on the trained model.

## 10. Configuration Management

The project uses `configs/config.yaml` to manage:

- Dataset path
- Test size
- Random state
- Text preprocessing settings
- TF-IDF parameters
- Model selection
- Cross-validation settings
- Prediction threshold
- Model output path

This makes it easier to modify project settings without changing the Python source code.

## 11. Future Improvements

- Experiment with Word2Vec and transformer-based embeddings.
- Add more machine learning algorithms.
- Perform hyperparameter tuning.
- Improve spam detection using additional training data.
- Add Docker support.
- Integrate MLflow for experiment tracking.
- Deploy the API to a cloud platform.

## 12. Author

Shwetha K M

Machine Learning | Natural Language Processing | Python | FastAPI