from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from src.validation import validate_dataset
from src.models import get_pipelines
from src.evaluate import evaluate_model
from src.config import load_config
import yaml

#Project root 
PROJECT_ROOT = Path(__file__).resolve().parents[1]

config = load_config()

random_state = config['data']['random_state']
data_path = config['data']['file_path']
test_size = config['data']['test_size']
stratify =  config['data']['stratify']         
shuffle =  config['data']['shuffle']
cv_folds = config['training']['cv_folds']
f1 = config['evaluation']['metrics_f1']

#DATA_PATH = PROJECT_ROOT / "data" / "raw" / "spamhamdata.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "spam_ham_classifier_pipeline.joblib"

def train():

    #Load dataset
    data  = pd.read_csv(data_path, sep="\t", names=["label", "text"])

    #Validate data
    data = validate_dataset(data)

    X = data[["text"]]
    y = data["label"].map({'spam':1,'ham':0})

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=y)

    #Get the pipelines
    pipelines = get_pipelines()

    #Perform cross validation
    cv = StratifiedKFold(n_splits=cv_folds,shuffle=shuffle,random_state=random_state)

    selected_score,selected_model_name,selected_pipeline = -1,None,None

    results=[]

    for model_name,pipeline in pipelines.items():

        print(f'Training the model:{model_name}')

        scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=f1,
        n_jobs=1,
        error_score='raise'
        )
        
        mean_score = scores.mean()

        print("Mean F1 Score:", mean_score)

        results.append({"model": model_name,"cv_f1": mean_score})

        if mean_score > selected_score:

            selected_score = mean_score
            selected_model_name = model_name
            selected_pipeline = pipeline

    # Fit selected model on all training data
    selected_pipeline.fit(X_train, y_train)

    # Evaluate on untouched test data
    evaluate_model(selected_pipeline,X_test,y_test)

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(selected_pipeline, MODEL_PATH)

    print("\nModel comparison:")
    print(pd.DataFrame(results).sort_values( "cv_f1",ascending=False))

    print("\nBest model:", selected_model_name)
    
    print("Saved model:", MODEL_PATH)


if __name__ == "__main__":
    train()