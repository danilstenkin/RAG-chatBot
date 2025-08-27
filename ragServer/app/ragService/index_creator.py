import os
import sys
import faiss
import torch
import fitz
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer

# Добавляем корень проекта в sys.path для корректного импортаdb
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from app.db.save_chunks import save_chunks_to_db  # Импорт функции сохранения в БД


class IndexCreator:
    def __init__(self):
        self.model_name = "ai-forever/ru-en-RoSBERTa"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.chunk_size = 120
        self.overlap = 25

        # Пути
        self.base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.data_dir = os.path.join(self.base_dir, "data")
        self.index_dir = os.path.join(self.base_dir, "index")
        self.index_path = os.path.join(self.index_dir, "faiss.index")
        self.chunks_path = os.path.join(self.index_dir, "chunks.txt")

        print(f"📂 Папка с PDF: {self.data_dir}")
        print(f"🗄 Путь к индексу: {self.index_path}")
        print(f"💻 Устройство: {self.device.upper()}")

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        return [
            " ".join(words[i:i + self.chunk_size])
            for i in range(0, len(words), self.chunk_size - self.overlap)
        ]

    def _read_all_pdfs(self) -> str:
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Папка не найдена: {self.data_dir}")

        texts = []
        for file in os.listdir(self.data_dir):
            if file.endswith(".pdf"):
                path = os.path.join(self.data_dir, file)
                print(f"📖 Чтение: {file}")
                try:
                    doc = fitz.open(path)
                    texts.append("\n".join(page.get_text() for page in doc))
                except Exception as e:
                    print(f"⚠️ Ошибка при чтении {file}: {str(e)}")

        return "\n".join(texts)

    def build_index(self):
        try:
            text = self._read_all_pdfs()
            if not text.strip():
                raise ValueError("PDF-файлы пустые или не содержат текста")

            chunks = self._chunk_text(text)
            print(f"🔨 Создано чанков: {len(chunks)}")

            # Создаём эмбеддинги
            model = SentenceTransformer(self.model_name, device=self.device)
            embeddings = model.encode(
                chunks,
                convert_to_numpy=True,
                device=self.device,
                batch_size=32,
                show_progress_bar=True
            )

            save_chunks_to_db(chunks, embeddings, self.model_name)

            # FAISS
            faiss.normalize_L2(embeddings)
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)

            os.makedirs(self.index_dir, exist_ok=True)
            faiss.write_index(index, self.index_path)

            # Сохраняем текстовые чанки для справки
            with open(self.chunks_path, "w", encoding="utf-8") as f:
                f.write("\n".join(chunks))

            print(f"✅ Индекс и чанки успешно сохранены")

        except Exception as e:
            print(f"❌ Ошибка при создании индекса: {str(e)}")
            raise


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    creator = IndexCreator()
    creator.build_index()
