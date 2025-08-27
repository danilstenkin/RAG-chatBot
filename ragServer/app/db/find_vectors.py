from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.models import Embedding
import numpy as np

async def get_similar_chunks_cosine(vector: np.ndarray, session: AsyncSession, top_k: int = 5) -> list[int]:
  
    stmt = (
        select(Embedding.chunk_id)
        .order_by(Embedding.vector.cosine_distance(vector))
        .limit(top_k)
    )
    result = await session.execute(stmt)
    chunk_ids = [row[0] for row in result.fetchall()]
    return chunk_ids
