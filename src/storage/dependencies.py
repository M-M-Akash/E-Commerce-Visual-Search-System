from typing import Annotated

from fastapi import Depends, Request

from src.storage.service import ObjectStorage


async def get_storage(request: Request) -> ObjectStorage:
    return request.app.state.storage


StorageDep = Annotated[ObjectStorage, Depends(get_storage)]
