"""Remove a vendor with all their products, vectors and stored photos. Can't be undone.

python -m src.vendors.remove shop@example.com
"""

import argparse
import asyncio

from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service as catalog_service
from src.database import SessionFactory, engine
from src.storage.config import storage_settings
from src.storage.service import ObjectStorage
from src.vector_store.client import create_client
from src.vector_store.config import qdrant_settings
from src.vendors import service
from src.vendors.models import Vendor


async def remove_vendor(
    session: AsyncSession, storage: ObjectStorage, qdrant: AsyncQdrantClient, vendor: Vendor
) -> int:
    """Returns how many products went with it. Everything is committed at the end, so if a
    step fails the rows are still there and the command can be run again."""
    await session.refresh(vendor, with_for_update=True)  # no new products from here on
    products = await catalog_service.list_all_products(session, vendor.id)
    for product in products:
        await catalog_service.remove_product(session, storage, qdrant, product)
    await session.delete(vendor)
    await session.commit()
    return len(products)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Remove a vendor and everything they added.")
    parser.add_argument("email")
    email = parser.parse_args().email

    qdrant = create_client(qdrant_settings)
    try:
        async with SessionFactory() as session, ObjectStorage.connect(storage_settings) as storage:
            vendor = await service.get_by_email(session, email)
            if vendor is None:
                raise SystemExit(f"No vendor has the email {email}")
            products = await catalog_service.list_all_products(session, vendor.id)
            print(f"{vendor.name} ({vendor.email}), {len(products)} products:")
            for product in products:
                print(f"  {product.id}  {product.name}")
            await session.rollback()  # hold nothing while waiting for the answer
            question = "Delete all of this for good? Type yes: "
            if (await asyncio.to_thread(input, question)).strip() != "yes":
                raise SystemExit("Nothing was deleted.")
            count = await remove_vendor(session, storage, qdrant, vendor)
            print(f"Removed {email} and {count} products.")
    finally:
        await qdrant.close()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
