# Dependencies
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle


app = FastAPI()

class ScoringItem(BaseModel):
    image: bytes
    name: str
    content_type: str

@app.get("/")
async def scoringEndpoint():
    return {"Hello": "World"}

@app.post("/score")
async def scoreEndpoint(item: ScoringItem):
    df = pd.DataFrame([item.dict().values()], colums=item.dict().keys())
    yhat = model.predict(df)
    return {'prediction':int(yhat)}
    



