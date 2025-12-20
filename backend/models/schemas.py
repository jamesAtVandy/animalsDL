from pydantic import BaseModel
from typing import Optional

class ScoringItem(BaseModel):
    image: str  # Base64 encoded image data
    name: str
    content_type: str

class PredictionResponse(BaseModel):
    prediction: str
    confidence: Optional[float] = None
    message: str
