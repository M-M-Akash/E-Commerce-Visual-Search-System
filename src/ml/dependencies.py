from typing import Annotated

from fastapi import Depends, Request

from src.ml.runner import InferenceRunner
from src.ml.service import VisualSearchModels


async def get_models(request: Request) -> VisualSearchModels:
    return request.app.state.models


async def get_inference_runner(request: Request) -> InferenceRunner:
    return request.app.state.inference_runner


ModelsDep = Annotated[VisualSearchModels, Depends(get_models)]
InferenceRunnerDep = Annotated[InferenceRunner, Depends(get_inference_runner)]
