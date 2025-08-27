from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
from app.ragService.semantic_searcher import SemanticSearcher
from app.aiService.ai_service import answer_with_context
from app.utils.timer import timed
from app.db.database import async_session

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()
searcher = SemanticSearcher()

class SearchRequest(BaseModel):
    question: str

@app.on_event("startup")
async def startup_event():
    logger.info("Сервис семантического поиска запущен")

@app.post("/search")
@timed("Полный запрос /search")
async def search(request: SearchRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Пустой вопрос")

    logger.info(f"Запрос: {question[:50]}...")

    try:
        async with async_session() as session:
            # Асинхронный поиск по pgvector
            context = await timed("Поиск по pgvector")(searcher.search)(question, session)
            # Генерация ответа от LLM с найденным контекстом
            result = await timed("Генерация ответа от LLM")(answer_with_context)(question, context)

        return {
            "status": "success",
            "results": result,
            "count": len(result)
        }

    except Exception as e:
        logger.exception("Ошибка при обработке запроса")
        raise HTTPException(status_code=500, detail=str(e))
