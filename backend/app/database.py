from sqlalchemy import create_engine, Column, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
from .config import config


engine = create_engine(config.DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class Document(Base):
    __tablename__ = "documents"
    
    id = Column(String, primary_key=True)
    filename = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)



def init_db():
    """Initialize database with vector extension and create tables"""
    from sqlalchemy import text
    import time
    
    max_retries = 5
    for i in range(max_retries):
        try:
            with engine.connect() as conn:
                
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()
            
            
            Base.metadata.create_all(bind=engine)
            
           
            
            print("Database initialized successfully!")
            break
        except Exception as e:
            if i < max_retries - 1:
                print(f"Database not ready, retrying in 2 seconds...")
                time.sleep(2)
            else:
                print("Could not connect to database after retries!")
                raise e

def get_db():
    """Dependency for FastAPI to get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def delete_document(db, document_id: str):
    """Deletes a document from the database"""
    from sqlalchemy import text
    
  
    db.execute(
        text("DELETE FROM documents WHERE id = :doc_id"),
        {"doc_id": document_id}
    )
    
    db.commit()
    print(f"Document {document_id} deleted from tracking")