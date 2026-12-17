
from sklearn.base import BaseEstimator,TransformerMixin
import spacy
from src.config import load_config

config = load_config()

spacy_model = config['preprocessing']['spacy_model']

class TextPreprocessor(BaseEstimator,TransformerMixin):
    def __init__(self,model_name=spacy_model):
        self.model_name = model_name
        self.nlp = spacy.load(self.model_name)

    def fit(self,X,y=None):
        return self

    def transform(self,X): 

        X = X.copy()

        # Lower case all the text
        X['text'] = X['text'].str.lower()

        # replace punctuations and digits
        X['text'] = X['text'].str.replace(r'[^a-z\s]',' ',regex=True)

        # lemmetize and remove stop words
        X['text'] =  X['text'].apply(lambda sen : ' '.join([token.lemma_ for token in self.nlp(sen) if not token.is_stop and not token.is_punct]))

        # Remove all the words with length 1 or 2
        X['text'] = X['text'].str.replace(r'\b\w{1,2}\b','',regex=True)

        # Remove unnecessary white space from sentence - from end and from middile
        X['text'] = X['text'].str.replace(r'\s+', ' ', regex=True).str.strip()
        
        return X['text']