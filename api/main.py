from fastapi import FastAPI, HTTPException
from api.schemas import SpamHamRequest,SpamHamResponse
from src.predict import predict_message


app = FastAPI(title="Spam Ham Classification API")


@app.get("/")
def home():

    return {"message": "Welcome to Spam Ham Classification API"}


@app.post("/predict",response_model=SpamHamResponse)
def predict(request: SpamHamRequest):

    try:

        result = predict_message(request.message,threshold=0.5)

        return result

    except FileNotFoundError as error:

        raise HTTPException(status_code=500,detail=str(error))

    except Exception as error:

        raise HTTPException(status_code=500,detail=str(error))