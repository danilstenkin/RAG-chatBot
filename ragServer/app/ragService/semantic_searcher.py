import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.models import Chunk
from app.db.find_vectors import get_similar_chunks_cosine  # <- твоя функция


class SemanticSearcher:
    def __init__(self):
        self.model_name = "ai-forever/ru-en-RoSBERTa"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.top_k = 8

        print(f"🔍 Устройство: {self.device.upper()}")
        self.model = SentenceTransformer(self.model_name, device=self.device)

    def embed(self, text: str) -> np.ndarray:
        emb = self.model.encode(text, normalize_embeddings=True)
        return emb.astype(np.float32)  # pgvector требует float32

    async def search(self, query: str, session: AsyncSession):
        vector = self.embed(query)

        # Получаем chunk_id через cosine distance в pgvector
        chunk_ids = await get_similar_chunks_cosine(vector, session, top_k=self.top_k)

        # Загружаем тексты чанков
        result = await session.execute(
            Chunk.__table__.select().where(Chunk.id.in_(chunk_ids))
        )
        chunks = result.fetchall()

        # Сохраняем оригинальный порядок
        chunks_sorted = sorted(chunks, key=lambda c: chunk_ids.index(c.id))

        for c in chunks_sorted:
            print(f"Chunk ID: {c.id} | Text: {c.text[:100]}...\n---")

        return [{"chunk_id": c.id, "text": c.text} for c in chunks_sorted]
