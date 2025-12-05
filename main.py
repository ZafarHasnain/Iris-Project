from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist
import joblib
import numpy as np
import uvicorn

# 1. Initialize the App
app = FastAPI(title="Iris ML API", version="1.0")

# 2. Load Model
try:
    model = joblib.load('iris_model.joblib')
    CLASS_NAMES = ['setosa', 'versicolor', 'virginica']
    print(" Model loaded successfully.")
except Exception as e:
    model = None
    print(f" Error loading model: {e}")

# 3. Define Input Schema (Validates exactly 4 numbers)
class IrisInput(BaseModel):
    features: conlist(float, min_length=4, max_length=4)

# 4. Define Prediction Logic
@app.post("/predict")
async def predict(data: IrisInput):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Reshape list to 2D array
        features_array = np.array(data.features).reshape(1, -1)
        
        # Predict
        prediction = model.predict(features_array)
        class_id = int(prediction[0])
        class_name = CLASS_NAMES[class_id]
        
        return {
            "prediction": class_name,
            "class_id": class_id,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 5. Run Server
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)