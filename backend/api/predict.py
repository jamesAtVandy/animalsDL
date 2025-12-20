from fastapi import APIRouter, HTTPException
from backend.models.schemas import ScoringItem, PredictionResponse
import os
import sys

router = APIRouter()

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Try to load the ML model
_model_loaded = False
_load_error = None

try:
    from ml.inference import predict_from_base64, load_model, MODEL_PATH
    print(f"Looking for model at: {MODEL_PATH}")
    if os.path.exists(MODEL_PATH):
        load_model()
        _model_loaded = True
        print("✅ ML model loaded successfully!")
    else:
        _load_error = f"Model file not found at {MODEL_PATH}"
        print(f"❌ {_load_error}")
except Exception as e:
    _load_error = str(e)
    print(f"❌ Could not load ML model: {e}")


@router.post("/score", response_model=PredictionResponse)
async def score_endpoint(item: ScoringItem):
    """
    Predict whether an uploaded image is Tory (the dog) or not.
    """
    if _model_loaded:
        try:
            result = predict_from_base64(item.image)
            msg = "That's Tory!!" if result['is_tory'] else "That is not Tory :("
            return PredictionResponse(
                prediction=result['prediction'],
                confidence=result['confidence'],
                message=msg
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    else:
        # Model not loaded - show helpful error
        error_msg = _load_error if _load_error else "Model not loaded"
        return PredictionResponse(
            prediction="Model Not Ready",
            confidence=0.0,
            message=f"Error: {error_msg}"
        )
