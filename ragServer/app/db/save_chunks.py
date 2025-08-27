from app.db.models import Chunk, Embedding
from app.db.database import SessionLocal

def save_chunks_to_db(chunks, embeddings, model_name):
    db = SessionLocal()
    try:
        for chunk_text, vector in zip(chunks, embeddings):
            chunk = Chunk(text=chunk_text)
            db.add(chunk)
            db.flush() 

            embedding = Embedding(
                chunk_id=chunk.id,
                vector=vector.tolist()  
            )
            db.add(embedding)

        db.commit()
        print("📥 Чанки и вектора сохранены в PostgreSQL")
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()
