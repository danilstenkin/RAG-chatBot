from app.db.database import engine, Base
from app.db import models  # импортируем модели, чтобы они зарегистрировались

def create_all_tables():
    Base.metadata.create_all(bind=engine)
    print("✅ Таблицы успешно созданы")

if __name__ == "__main__":
    create_all_tables()
