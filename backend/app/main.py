from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
import shutil
import os
import requests
import json
import asyncio
from .config import config
from .database import init_db, get_db
from .models import UploadResponse, QuestionRequest, AnswerResponse, Source
from .rag_pipeline import RagPipeline


app = FastAPI(
    title="RAG Document Q&A API",
    version="2.0 (LangChain)",
    description="RAG system with LangChain, streaming, and memory support"
)


# CORS - SAME
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"], 
)

# Initialize RAG pipeline - SAME
rag = RagPipeline()


@app.on_event("startup")
async def startup_event():
    """Initialize database and check Ollama - SAME"""
    init_db()

    try:
        response = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=10)
        if response.status_code == 200:
            print("Ollama is running")
            
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            configured_model = config.OLLAMA_MODEL.removesuffix(":latest")
            installed_models = {name.removesuffix(":latest") for name in model_names}
            if configured_model not in installed_models:
                print(f"Model {config.OLLAMA_MODEL} not found. Pull it with: ollama pull {config.OLLAMA_MODEL}")
        else:
            print("Ollama is not responding properly")
    except:
        print("Ollama is not running. Start it with: ollama serve")


# ============================================================================
# EXISTING ENDPOINTS (UNCHANGED)
# ============================================================================

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload and process a PDF document - SAME"""
    filename = file.filename
    if not filename or not filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    file_path = os.path.join(config.UPLOAD_DIR, filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process PDF (now using LangChain internally)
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
    """Get all uploaded documents - SAME"""
    from .database import Document
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [{"id": d.id, "filename": d.filename} for d in docs]


@app.delete("/documents/{document_id}")
async def delete_document_api(document_id: str, db: Session = Depends(get_db)):
    """Delete a document - SAME"""
    from .database import delete_document
    try:
        delete_document(db, document_id)
        return {"message": "Document deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")


# ============================================================================
# UPDATED ENDPOINT: /ask (Now uses Source model)
# ============================================================================

@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest, db: Session = Depends(get_db)):
    """Ask a question about a document - UPDATED with Source model"""
    try:
        result = rag.query(db, request.question, request.document_id)
        
        # Convert sources to Source models
        sources = [
            Source(
                content=s.get("content", ""),
                page=s.get("page"),
                similarity=s.get("similarity")
            )
            for s in result.get("sources", [])
        ]
        
        return AnswerResponse(
            answer=result["answer"],
            sources=sources,
            document_id=request.document_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# ============================================================================
# NEW ENDPOINT 1: /ask/stream (Streaming Responses)
# ============================================================================

@app.post("/ask/stream")
async def ask_question_stream(request: QuestionRequest, db: Session = Depends(get_db)):
    """Ask a question with streaming response (word by word) - NEW"""
    
    async def stream_generator():
        try:
            # Get the full answer first
            if request.use_memory:
                result = rag.query_with_memory(
                    request.question,
                    doc_id=request.document_id,
                    chat_history=request.chat_history
                )
            else:
                result = rag.query(db, request.question, request.document_id)
            answer = result.get("answer", "")
            sources = result.get("sources", [])
            
            # Stream each word
            words = answer.split()
            for i, word in enumerate(words):
                # Send token
                yield json.dumps({
                    "type": "token",
                    "content": word + (" " if i < len(words) - 1 else "")
                }) + "\n"
                await asyncio.sleep(0.02)  # Simulate streaming speed
            
            # Send sources at the end
            yield json.dumps({
                "type": "sources",
                "sources": sources
            }) + "\n"
            
            # Send completion signal
            yield json.dumps({
                "type": "complete"
            }) + "\n"
            
        except Exception as e:
            yield json.dumps({
                "type": "error",
                "content": str(e)
            }) + "\n"
    
    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream"
    )


# ============================================================================
# NEW ENDPOINT 2: /ask/memory (Conversation Memory)
# ============================================================================

@app.post("/ask/memory", response_model=AnswerResponse)
async def ask_question_with_memory(request: QuestionRequest, db: Session = Depends(get_db)):
    """Ask a question with conversation memory - NEW"""
    try:
        # Use the memory-enabled query
        result = rag.query_with_memory(
            request.question,
            doc_id=request.document_id,
            chat_history=request.chat_history
        )
        
        # Convert sources to Source models
        sources = [
            Source(
                content=s.get("content", ""),
                page=s.get("page"),
                similarity=s.get("similarity")
            )
            for s in result.get("sources", [])
        ]
        
        return AnswerResponse(
            answer=result["answer"],
            sources=sources,
            document_id=request.document_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# ============================================================================
# NEW ENDPOINT 3: /memory/clear (Clear Conversation Memory)
# ============================================================================

@app.post("/memory/clear")
async def clear_memory():
    """Clear conversation memory - NEW"""
    try:
        rag.clear_memory()
        return {"message": "Memory cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear memory: {str(e)}")


# ============================================================================
# NEW ENDPOINT 4: /ask/scores (Get Similarity Scores)
# ============================================================================

@app.post("/ask/scores")
async def ask_with_scores(request: QuestionRequest, db: Session = Depends(get_db)):
    """Get answer with similarity scores - NEW"""
    try:
        # Get similarity scores
        scores = rag.get_similarity_scores(db, request.question, request.document_id)
        
        # Get answer using the query
        result = rag.query(db, request.question, request.document_id)
        
        return {
            "answer": result["answer"],
            "chunks_with_scores": scores,
            "document_id": request.document_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# ============================================================================
# HEALTH CHECK (Updated)
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint - UPDATED"""
    return {
        "status": "healthy",
        "message": "RAG API is running with LangChain",
        "version": "2.0"
    }


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)