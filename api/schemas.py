from pydantic import BaseModel, ConfigDict


class SpamHamRequest(BaseModel):
    message: str


class SpamHamResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')

    message: str
    spam_probability: float
    prediction: int
    label: str
    threshold: float