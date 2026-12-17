from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from src.preprocessing import TextPreprocessor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from src.config import load_config

config = load_config()
max_features = config['preprocessing']['max_features']
ngram_range = tuple(config['preprocessing']['ngram_range'])
max_iter = config['preprocessing']['max_iter']
random_state = config['data']['random_state']
kernel =  config['training']['kernel']
class_weight = config['training']['class_weight']
calibration_method = config['training']['calibration_method']
cv_folds = config['training']['cv_folds']
ensemble = config['training']['ensemble']

def get_pipelines():

    naive_bayes = MultinomialNB()
    logistic_regression = LogisticRegression(max_iter=max_iter,random_state=random_state)
    svc = CalibratedClassifierCV(
    estimator=SVC(kernel=kernel, random_state=random_state,class_weight=class_weight),
    method=calibration_method,
    cv=cv_folds,
    ensemble=ensemble
)

    model_pipelineMap = {}

    modelName_ClassifierMap = {"naive_bayes": naive_bayes,
                               "logistic_regression":logistic_regression,
                               "svc":svc}

    for model_name,model_instance in modelName_ClassifierMap.items():

        pipeline = Pipeline([("preprocessor",TextPreprocessor()),
                            ("tfidf",TfidfVectorizer(max_features=max_features,ngram_range=ngram_range)),
                            ("model",model_instance)
                            ])
        
        model_pipelineMap[model_name] = pipeline

    return model_pipelineMap