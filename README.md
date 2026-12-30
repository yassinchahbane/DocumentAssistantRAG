# Complete Step-by-Step Implementation Guide & Engineering Mastery

I'll break this down into **manageable steps** with clear explanations. Follow each step in order, and you'll have a working RAG system.

---

## UML Diagrams

These diagrams provide an overview of the system architecture, main workflows, classes, and user interactions.

### System Architecture

Shows the frontend, RAG and authentication backends, Ollama LLM service, and PostgreSQL databases.

![Macro architecture and system components](uml/Micro.png)

### Document Upload Sequence

Shows how a PDF is authenticated, processed into chunks, embedded, and stored for retrieval.

![Document upload sequence](uml/diagramme%20de%20sequence.png)

### Question-and-Answer Sequence

Shows question embedding, vector similarity search, context retrieval, and answer generation.

![Question and answer sequence](uml/diagramme%20de%20sequence%20question%20reponse.png)

### Class Diagram

Illustrates the main RAG pipeline, document and chunk models, configuration, and authentication classes.

![RAG system class diagram](uml/Diagramme%20de%20classes.png)

### Use-Case Diagram

Summarizes user actions such as signing in, uploading documents, asking questions, and viewing sources.

![RAG system use-case diagram](uml/Diagramme%20de%20Cas%20d%27Utilisation.png)

### Activity Diagram

Details the end-to-end RAG flow, from PDF ingestion and vector storage through retrieval and response generation.

![Complete RAG pipeline activity diagram](uml/Diagramme%20d%27Activit%C3%A9s.png)

---

## **STEP 1: Install Prerequisites**

### **1.1 Install Python**
```bash
# Check if Python is installed
python --version

# If not, download from python.org (3.10 or higher)
# Make sure to check "Add Python to PATH" during installation
```

### **1.2 Install Docker Desktop**
- Download from: https://www.docker.com/products/docker-desktop
- Install and start Docker
- Verify: `docker --version`

### **1.3 Install Ollama**
```bash
# Windows/Mac: Download from https://ollama.ai/download
# Linux:
curl -fsSL https://ollama.ai/install.sh | sh

# Verify and pull a model
ollama --version
ollama pull llama2  # This downloads ~3.8GB
```

### **1.4 Install uv (Modern Python Package Manager)**
```bash
# Windows PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Mac/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Verify
uv --version
```

---

## **STEP 2: Start Required Services**

### **2.1 Start PostgreSQL with PGVector (Port 5433)**
*Note: We use port 5433 to avoid conflicts with any native Windows PostgreSQL installations.*
```bash
# In a terminal, run:
docker run -d \
  --name postgres-rag \
  -e POSTGRES_USER=rag_user \
  -e POSTGRES_PASSWORD=rag_password \
  -e POSTGRES_DB=rag_db \
  -p 5433:5432 \
  -v pgdata:/var/lib/postgresql/data \
  ankane/pgvector:latest

# Verify it's running:
docker ps | findstr postgres-rag
```

### **2.2 Start Ollama**
```bash
# Start Ollama in background
ollama serve

# Verify model is downloaded
ollama list
# Should show llama2
```

---

## **STEP 3: Create Project Structure**

```bash
# Create main project folder
mkdir rag_project
cd rag_project

# Initialize with uv
uv init

# Create all necessary folders
mkdir -p backend/app frontend
mkdir -p backend/app/__init__.py  # Create empty __init__.py

# Create the file structure
touch backend/app/main.py
touch backend/app/database.py
touch backend/app/models.py
touch backend/app/rag_pipeline.py
touch backend/app/config.py
touch backend/run.py
touch frontend/streamlit_app.py
```

**Your folder structure should look like:**
```
rag_project/
├── .venv/                 # Virtual environment (created by uv)
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── database.py
│   │   ├── models.py
│   │   ├── rag_pipeline.py
│   │   └── config.py
│   └── run.py
├── frontend/
│   └── streamlit_app.py
├── pyproject.toml
├── uv.lock
├── .env
├── docker-compose.yml
└── README.md
```

---

## **STEP 4: Install Dependencies**

### **4.1 Install all required packages**
```bash
# Inside rag_project folder
uv add fastapi uvicorn[standard] python-multipart pydantic \
       pypdf pdfplumber \
       langchain langchain-community sentence-transformers \
       psycopg2-binary sqlalchemy pgvector \
       numpy tiktoken \
       streamlit requests \
       python-dotenv
```

### **4.2 Verify installation**
```bash
# Activate virtual environment (if not already active)
source .venv/bin/activate  # Mac/Linux
# or
.venv\Scripts\activate     # Windows

# Check installed packages
uv pip list
```

---

## **STEP 5: Write Configuration (config.py & .env)**

Create `.env` in the project root:
```env
DATABASE_URL=postgresql://rag_user:rag_password@localhost:5433/rag_db
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama2
```

Create `backend/app/config.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Database
    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "postgresql://rag_user:rag_password@127.0.0.1:5433/rag_db"
    )
    
    # Ollama
    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama2")
    
    # Embeddings - all-MiniLM-L6-v2 gives 384-dimensional vectors
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384
    
    # Chunking
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Search
    TOP_K = 5
    
    # Files
    UPLOAD_DIR = "uploads"
    os.makedirs(UPLOAD_DIR, exist_ok=True)

config = Config()
```

---

## **STEP 6: Write Database Module (database.py)**

Create `backend/app/database.py`:
```python
from sqlalchemy import create_engine, Column, Integer, String, Text, JSON, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from pgvector.sqlalchemy import Vector
from datetime import datetime
from .config import config

engine = create_engine(config.DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(config.EMBEDDING_DIM))
    payload = Column(JSON, name="metadata")
    created_at = Column(DateTime, default=datetime.utcnow)

class Document(Base):
    __tablename__ = "documents"
    
    id = Column(String, primary_key=True)
    filename = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

def init_db():
    from sqlalchemy import text
    import time
    
    max_retries = 5
    for i in range(max_retries):
        try:
            with engine.connect() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()
            
            Base.metadata.create_all(bind=engine)
            
            with engine.connect() as conn:
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS idx_embedding 
                    ON document_chunks 
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100)
                """))
                conn.commit()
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
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def delete_document(db, document_id: str):
    """Deletes a document and its chunks from the database"""
    from sqlalchemy import text
    
    # Delete chunks
    db.execute(
        text("DELETE FROM document_chunks WHERE metadata->>'document_id' = :doc_id"),
        {"doc_id": document_id}
    )
    
    # Delete document record
    db.execute(
        text("DELETE FROM documents WHERE id = :doc_id"),
        {"doc_id": document_id}
    )
    
    db.commit()
```

---

## **STEP 7: Write Pydantic Models (models.py)**

Create `backend/app/models.py`:
```python
from pydantic import BaseModel
from typing import List, Optional

class UploadResponse(BaseModel):
    document_id: str
    chunks_created: int
    message: str

class QuestionRequest(BaseModel):
    question: str
    document_id: str

class AnswerResponse(BaseModel):
    answer: str
    sources: list
    document_id: str
```

---

## **STEP 8: Write RAG Pipeline (rag_pipeline.py)**

Create `backend/app/rag_pipeline.py`:
```python
import uuid
from typing import List, Dict, Any
import pdfplumber
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from sqlalchemy import text
import requests
from .config import config
from .database import DocumentChunk

class RagPipeline:
    def __init__(self):
        print("Loading embedding model..")
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        print("Embedding model loaded")
        self.ollama_url = config.OLLAMA_URL
        self.ollama_model = config.OLLAMA_MODEL
        self.chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP

    def extract_text_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        pages = []
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({"page": page_num, "text": text.strip()})
        print(f"Extracted {len(pages)} pages")
        return pages

    def chunk_text(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chunks = []
        for page in pages:
            text = page["text"]
            paragraphs = text.split('\n\n')
            current_chunk = ""
            
            for para in paragraphs:
                if not para.strip():
                    continue
                   
                if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                    chunks.append({"text": current_chunk.strip(), "page": page["page"]})
                    overlap_text = current_chunk[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                    current_chunk = overlap_text + " " + para if overlap_text else para
                else:
                    current_chunk = current_chunk + "\n\n" + para if current_chunk else para
            
            if current_chunk:
                chunks.append({"text": current_chunk.strip(), "page": page["page"]})
        
        print(f"Created {len(chunks)} chunks")
        return chunks

    def create_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        texts = [chunk["text"] for chunk in chunks]
        print(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding.tolist()
        return chunks

    def store_chunks(self, db: Session, chunks: List[Dict[str, Any]], doc_id: str) -> int:
        for chunk in chunks:
            db_chunk = DocumentChunk(
                content=chunk["text"],
                embedding=chunk["embedding"],
                payload={"document_id": doc_id, "page": chunk["page"]}
            )
            db.add(db_chunk)
        db.commit()
        print(f"Stored {len(chunks)} chunks")
        return len(chunks)

    def process_pdf(self, file_path: str, filename: str, db: Session) -> Dict[str, Any]:
        doc_id = str(uuid.uuid4())
        print(f"Processing document: {doc_id} ({filename})")
        
        # Save document to DB
        from .database import Document
        db_doc = Document(id=doc_id, filename=filename)
        db.add(db_doc)
        db.commit()
        
        # Extract, chunk, embed, store
        pages = self.extract_text_from_pdf(file_path)
        if not pages:
            raise ValueError("No text found in PDF")
        chunks = self.chunk_text(pages)
        if not chunks:
            raise ValueError("No chunks created from text")
        chunks_with_embeddings = self.create_embeddings(chunks)
        count = self.store_chunks(db, chunks_with_embeddings, doc_id)
        
        return {
            "document_id": doc_id, 
            "chunks_created": count, 
            "pages_processed": len(pages)
        }

    def search(self, db: Session, query: str, doc_id: str, top_k: int = config.TOP_K):
        query_embedding = self.embedding_model.encode([query])[0]
        
        sql = """
            SELECT content, metadata, 1 - (embedding <=> CAST(:query_embedding AS vector)) as similarity
            FROM document_chunks
            WHERE metadata->>'document_id' = :doc_id
            ORDER BY embedding <=> CAST(:query_embedding AS vector)
            LIMIT :top_k
        """
        result = db.execute(
            text(sql), 
            {
                "query_embedding": query_embedding.tolist(), 
                "doc_id": doc_id, 
                "top_k": top_k
            }
        )
        return [{"content": row[0], "metadata": row[1], "similarity": row[2]} for row in result]

    def generate_answer(self, question: str, search_results: List[Dict[str, Any]]):
        if not search_results:
            return {"answer": "No relevant information found in the document.", "sources": []}
        
        context = "\n\n---\n\n".join([f"[Page {r['metadata'].get('page', 'unknown')}] {r['content']}" for r in search_results])

        prompt = f"""You are a helpful assistant. Answer based ONLY on the context provided.
If the context doesn't contain the answer, say "I don't have enough information."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )
            
            if response.status_code == 200:
                answer = response.json()["response"]
            else:
                answer = f"Error: LLM returned status {response.status_code}. Response: {response.text}"
                
        except requests.exceptions.ConnectionError:
            answer = "Error: Ollama is not running. Please start Ollama."
        except Exception as e:
            answer = f"Error: {str(e)}"
        
        sources = [
            {
                "content": r["content"][:300] + "...",
                "page": r["metadata"].get("page"),
                "similarity": r["similarity"]
            }
            for r in search_results
        ]
        
        return {"answer": answer, "sources": sources}

    def query(self, db: Session, question: str, doc_id: str):
        results = self.search(db, question, doc_id)
        return self.generate_answer(question, results)
```

---

## **STEP 9: Write FastAPI Main (main.py)**

Create `backend/app/main.py`:
```python
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import shutil
import os
import requests
from .config import config
from .database import init_db, get_db
from .models import UploadResponse, QuestionRequest, AnswerResponse
from .rag_pipeline import RagPipeline

app = FastAPI(title="RAG Document Q&A API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"], 
)

rag = RagPipeline()

@app.on_event("startup")
async def startup_event():
    init_db()
    try:
        response = requests.get(f"{config.OLLAMA_URL}/api/tags")
        if response.status_code == 200:
            print("Ollama is running")
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            if config.OLLAMA_MODEL not in model_names:
                print(f"Model {config.OLLAMA_MODEL} not found. Pull it with: ollama pull {config.OLLAMA_MODEL}")
        else:
            print("Ollama is not responding properly")
    except:
        print("Ollama is not running. Start it with: ollama serve")

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...), db: Session = Depends(get_db)):
    filename = file.filename
    if not filename or not filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    file_path = os.path.join(config.UPLOAD_DIR, filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        result = rag.process_pdf(file_path, filename, db)
        return UploadResponse(
            document_id=result["document_id"],
            chunks_created=result["chunks_created"],
            message=f"Successfully processed {result['pages_processed']} pages"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@app.get("/documents")
async def get_documents(db: Session = Depends(get_db)):
    from .database import Document
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [{"id": d.id, "filename": d.filename} for d in docs]

@app.delete("/documents/{document_id}")
async def delete_document_api(document_id: str, db: Session = Depends(get_db)):
    from .database import delete_document
    try:
        delete_document(db, document_id)
        return {"message": "Document deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")

@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest, db: Session = Depends(get_db)):
    try:
        result = rag.query(db, request.question, request.document_id)
        return AnswerResponse(
            answer=result["answer"],
            sources=result["sources"],
            document_id=request.document_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "RAG API is running"}
```

---

## **STEP 10: Write Streamlit Frontend (streamlit_app.py)**

Create `frontend/streamlit_app.py`:
```python
import streamlit as st
import requests
import time

API_URL = "http://localhost:8000"

st.set_page_config(page_title="RAG Document Q&A", layout="wide")

if "document_id" not in st.session_state:
    st.session_state.document_id = None
    st.session_state.messages = []
    st.session_state.processing = False

st.title("RAG Document Q&A System")
st.markdown("Upload a PDF and ask questions about its content")

with st.sidebar:
    st.header("Upload Document")
    
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        disabled=st.session_state.processing
    )
    
    if uploaded_file and not st.session_state.document_id:
        if st.button("Process Document", type="primary"):
            st.session_state.processing = True
            with st.spinner("Processing PDF... This may take a moment."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
                    response = requests.post(f"{API_URL}/upload", files=files)
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state.document_id = data["document_id"]
                        st.session_state.messages = []
                        st.success("Document processed!")
                    else:
                        st.error(f"Upload failed: {response.text}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
            st.session_state.processing = False
            st.rerun()
    
    st.divider()
    st.header("Existing Documents")
    try:
        docs_res = requests.get(f"{API_URL}/documents")
        if docs_res.status_code == 200:
            docs = docs_res.json()
            if docs:
                options = {d["id"]: d["filename"] for d in docs}
                current_index = 0
                if st.session_state.document_id in options:
                    current_index = list(options.keys()).index(st.session_state.document_id)
                
                if not st.session_state.document_id:
                    st.session_state.document_id = list(options.keys())[0]
                    st.session_state.messages = []
                    
                selected_doc_id = st.selectbox(
                    "Select a document to chat with",
                    options=list(options.keys()),
                    format_func=lambda x: options[x],
                    index=current_index
                )
                
                if selected_doc_id != st.session_state.document_id:
                    st.session_state.document_id = selected_doc_id
                    st.session_state.messages = []
                    st.rerun()
                
                if st.session_state.document_id:
                    st.success(f"Active: {options.get(st.session_state.document_id, 'Unknown')}")
                    if st.button("Delete Document from Database", type="primary"):
                        with st.spinner("Deleting document..."):
                            del_res = requests.delete(f"{API_URL}/documents/{st.session_state.document_id}")
                            if del_res.status_code == 200:
                                st.session_state.document_id = None
                                st.session_state.messages = []
                                st.rerun()
                            else:
                                st.error(f"Failed to delete: {del_res.text}")
            else:
                st.info("No documents found in database.")
    except Exception as e:
        st.error(f"Failed to load documents: {str(e)}")
    
    st.divider()
    st.header("Status")
    try:
        health = requests.get(f"{API_URL}/health")
        if health.status_code == 200:
            st.success("Backend: Online")
        else:
            st.warning("Backend: Issues")
    except:
        st.error("Backend: Offline")

if st.session_state.document_id:
    st.markdown("### Ask Questions About Your Document")
    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("View Sources"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f"**Source {i}** - Page {src.get('page', '?')} (Similarity: {src['similarity']:.3f})")
                        st.caption(src["content"])
    
    if prompt := st.chat_input("Ask a question about your document..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": prompt,
                            "document_id": st.session_state.document_id
                        }
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        st.markdown(data["answer"])
                        if data["sources"]:
                            with st.expander("View Sources"):
                                for i, src in enumerate(data["sources"], 1):
                                    st.markdown(f"**Source {i}** - Page {src.get('page', '?')} (Similarity: {src['similarity']:.3f})")
                                    st.caption(src["content"])
                        
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": data["answer"],
                            "sources": data["sources"]
                        })
                    else:
                        st.error(f"Error: {response.text}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
else:
    st.info("Upload a PDF to get started!")
```

---

## **STEP 11: Create Docker Files**

### **docker-compose.yml**
Create `docker-compose.yml` in the project root:
```yaml
version: '3.8'

services:
  postgres:
    image: ankane/pgvector:latest
    container_name: rag-postgres
    environment:
      POSTGRES_USER: rag_user
      POSTGRES_PASSWORD: rag_password
      POSTGRES_DB: rag_db
    ports:
      - "5433:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rag_user -d rag_db"]
      interval: 10s
      timeout: 5s
      retries: 5

volumes:
  pgdata:
```

---

## **STEP 12: Run the Project**

### **Terminal 1: PostgreSQL**
```bash
docker-compose up -d
```

### **Terminal 2: Ollama**
```bash
ollama serve
# In another terminal:
ollama pull llama2
```

### **Terminal 3: Backend**
```bash
cd backend
python -m uvicorn app.main:app --reload
```

### **Terminal 4: Frontend**
```bash
cd frontend
streamlit run streamlit_app.py
```

---

<br><br>

# Master the Art of Building Without AI: A Complete Guide to Self-Reliant Engineering

## **The Core Philosophy**

**Being a great engineer isn't about memorizing syntax. It's about:**
1. **Knowing what's possible** (concepts)
2. **Knowing how to find details** (search skills)
3. **Knowing how to adapt** (critical thinking)
4. **Knowing why things work** (deep understanding)

---

## **PART 1: The Mental Framework**

### **The 4 Levels of Engineering Knowledge**

| Level | What It Means | Example |
|-------|--------------|---------|
| **1. Awareness** | "I know this exists" | "I know pgvector is a thing" |
| **2. Understanding** | "I know what it does" | "pgvector stores vectors for similarity search" |
| **3. Application** | "I know how to use it" | "I can write CREATE TABLE with vector column" |
| **4. Mastery** | "I know when and why" | "I know when pgvector vs Pinecone, trade-offs" |

### **Your Goal: Reach Level 3 for Core Components**

You don't need Level 4 for everything. But you MUST have Level 3 for:
- RAG pipeline flow
- Embeddings concept
- Vector search basics
- LLM integration
- API design

---

## **PART 2: What You MUST Know (Without Googling)**

### **1. The RAG Pipeline (Memorize This)**
```
PDF → Extract → Chunk → Embed → Store → Search → Retrieve → Prompt → LLM → Answer
```

**Why this order?**
- You can't chunk without text
- You can't embed without chunks
- You can't store without embeddings
- You can't search without stored vectors
- You can't answer without search results

### **2. Core Algorithms (Understand the Logic)**

#### **Cosine Similarity (The Math)**
```
Cosine Similarity = (A · B) / (||A|| × ||B||)

What this means:
- A and B are vectors (lists of numbers)
- Dot product tells how similar direction is
- Divide by magnitudes to normalize
- Range: -1 (opposite) to 1 (same direction)
- For embeddings: 0 to 1 (all positive)
```

#### **The Retrieval Query (Understand the SQL)**
```sql
-- You MUST understand this:
SELECT content, 
       1 - (embedding <=> CAST(:query AS vector)) as similarity
FROM chunks
ORDER BY embedding <=> CAST(:query AS vector)
LIMIT 5;

-- <=> is the cosine distance operator
-- CAST(:query AS vector) is required to parse numeric arrays cleanly!
-- 1 - distance = similarity (0 to 1)
```

### **3. Must-Know Architecture Patterns**

#### **The Full Request Flow**
```
User Question → API → Search → Context → LLM → API → User
     ↓           ↓       ↓         ↓       ↓      ↓
  "What is"   FastAPI  PGVector  Prompt  Ollama  Response
```

---

## **PART 3: The Search Skills (What to Google)**

### **Your Documentation Strategy**

#### **Step 1: Know What to Search**
```
I know: "I need to create a vector column in PostgreSQL"
Search: "pgvector create table vector column"
Result: CREATE TABLE items (embedding vector(384));
```

#### **Step 2: Know How to Read Examples**
```python
# Found on Stack Overflow:
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column

class Item(Base):
    embedding = Column(Vector(384))

# You ask: "What does Vector(384) mean?"
# Answer: 384 is the embedding dimension from all-MiniLM-L6-v2
```

---

## **PART 4: The Code You Should Write From Memory**

### **The Core 50 Lines (Memorize the Structure)**

```python
# 1. CONFIG (10 lines)
class Config:
    DATABASE_URL = "postgresql://user:pass@localhost:5433/db"
    OLLAMA_URL = "http://localhost:11434"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    CHUNK_SIZE = 500
    TOP_K = 5

# 2. DATABASE SETUP (10 lines)
from pgvector.sqlalchemy import Vector
class Chunk(Base):
    id = Column(Integer, primary_key=True)
    content = Column(Text)
    embedding = Column(Vector(384))
    payload = Column(JSON)

# 3. EMBEDDING (5 lines)
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(["text1", "text2"])

# 4. SEARCH (10 lines)
query_embedding = model.encode([question])[0]
sql = """
    SELECT content, 1 - (embedding <=> CAST(:query AS vector)) as score
    FROM chunks
    ORDER BY embedding <=> CAST(:query AS vector) LIMIT 5
"""
results = db.execute(sql, {"query": query_embedding.tolist()})

# 5. LLM CALL (10 lines)
import requests
response = requests.post(f"{OLLAMA_URL}/api/generate", json={
    "model": "llama2",
    "prompt": f"Context: {context}\nQuestion: {question}",
    "stream": False
}, timeout=180)
answer = response.json()["response"]

# 6. API ENDPOINT (5 lines)
@app.post("/ask")
def ask(question: str, doc_id: str):
    return {"answer": generate_answer(question)}
```

---

## **PART 5: Deep Dive - The "Why" Behind Everything**

### **Why Sentence-Transformers?**
- **OpenAI**: Paid, requires internet, vectors are 1536 dimensions
- **Sentence-Transformers**: Free, runs locally, 384 dimensions

### **Why PGVector over Pinecone?**
**For your project:** PGVector is the right choice (local, free, perfect for Docker)

### **Why Overlapping Chunks?**
```
Document: "John went to the store. He bought milk."

Without overlap:
Chunk 1: "John went to the store." 
Chunk 2: "He bought milk." 

Question: "Who bought milk?"
Without overlap: Only chunk 2 has "He" but no "John" → Loses context
With overlap: Chunk 2 has "John went to the store" → Preserves context
```

---

## **PART 6: The Problem-Solving Mindset**

### **When You Encounter an Error**

#### **Step 1: Read the Error**
```
Error: "FATAL: password authentication failed for user 'rag_user'"
# What this tells you:
# 1. The database exists
# 2. Docker is pointing to the wrong port or old volume!
# 3. Solution: Use port 5433 and clear docker volumes (`docker-compose down -v`)
```

#### **Step 2: Understand the Fix**
```python
# Wrong:
sql = "... embedding <=> :query"  # Wrong

# Right:
sql = "... embedding <=> CAST(:query AS vector)"  # Right

# Why? Python passes lists as numeric arrays. pgvector demands explicit vector typing!
```

---

## **PART 7: The Engineering Mindset**

### **1. The "Why" Over "How"**
```
Good Engineer: "I used cosine similarity because it measures direction"
Better Engineer: "I used cosine similarity over Euclidean because embedding magnitude can vary based on text length, and direction captures meaning better"
```

### **2. The Trade-off Conversation**
**Always consider:**
- **Speed vs Accuracy**: More chunks = better but slower
- **Cost vs Quality**: Better models = better but more expensive
- **Simplicity vs Performance**: Complex pipelines = better but harder to debug

---

## **FINAL CHECKLIST: Interview Ready**

### **You're ready when you can:**
- [x] Draw the RAG architecture on a whiteboard
- [x] Write the core 50 lines from memory
- [x] Know what to search for each piece
- [x] Explain trade-offs (why PGVector over Pinecone)
- [x] Scale the system in your head

**You don't need to know everything. You need to know:**
- What's possible
- How to find details
- How to adapt examples
- How to think critically

**That's engineering. And you've got it.**
