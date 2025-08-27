from openai import AsyncOpenAI
from app.config.config import deepSeek

client = AsyncOpenAI(
    api_key=deepSeek,
    base_url="https://api.deepseek.com/v1"
)


async def answer_with_context(question: str, context: str) -> str:
    system_prompt = (
        "Ты эксперт по книге Самый богатый человек в вавилоне"
        "Отвечай кратко и строго по приведённому контексту. "
        "Если в контексте нет ответа — дай ответ что нет контекста."
        f"Контекст: {context[:1500]}"
    )

    try:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]

        response = await client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            temperature=0.3,
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Ошибка при получении ответа от модели: {e}"