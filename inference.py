import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
from contextlib import asynccontextmanager


MODEL_PATH = 'iris_model.joblib'
TARGET_NAMES = ['setosa', 'versicolor', 'virginica']
FEATURE_NAMES = ['sepal length (cm)','sepal width (cm)','petal length (cm)',
'petal width (cm)']

class InputSchema(BaseModel):
    sepal_length: float = Field(le=7.9)
    sepal_width: float = Field(le=4.4)
    petal_length: float= Field(le=6.9)
    petal_width: float= Field(le=2.5)


class PredictionSchema(BaseModel):
    prediction: str


def transform_X(feature: InputSchema):
    x_feature = np.array([
        feature.sepal_length,
        feature.sepal_width,
        feature.petal_length,
        feature.petal_width
    ]).reshape(1, -1)
    x_zeros = np.zeros((len(FEATURE_NAMES))).reshape(1, -1)
    x_in = np.vstack([x_feature, x_zeros])

    return pd.DataFrame(data=x_in, columns=FEATURE_NAMES)


def make_predictions(input_feature: InputSchema):
    input = transform_X(feature=input_feature)
    prediction = joblib.load(MODEL_PATH).predict(input)
    return TARGET_NAMES[prediction[0]]


# model serving 
classifier = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    classifier['iris_classifier'] = make_predictions
    yield
    classifier.clear()


# Create an object of fast API
app = FastAPI(lifespan=lifespan)

@app.get('/')
def purpose():
    return {
        'purpose': 'This an iris prediction pipeline'
    }

@app.post('/predict', response_model=PredictionSchema)
def predict(feature: InputSchema):
    pred = classifier['iris_classifier'](feature)
    return {
        'prediction': pred
    }

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)




