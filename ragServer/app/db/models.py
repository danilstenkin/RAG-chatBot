from sqlalchemy import Column, Integer, String, ForeignKey, JSON, LargeBinary
from sqlalchemy.orm import relationship
from app.db.database import Base
from pgvector.sqlalchemy import Vector

class Chunk(Base):
    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, index=True)
    text = Column(String, nullable=False)
    chunk_metadata = Column(JSON, nullable=True)  # Переименовали

    embeddings = relationship("Embedding", back_populates="chunk", cascade="all, delete-orphan")

class Embedding(Base):
    __tablename__ = "embeddings"

    id = Column(Integer, primary_key=True)
    chunk_id = Column(Integer, ForeignKey("chunks.id"))
    vector = Column(Vector(1024))

    chunk = relationship("Chunk", back_populates="embeddings")