from pydantic import BaseModel
from typing import List, Optional



class UploadResponse(BaseModel):
    document_id : str
    chunks_created: int
    message: str

class QuestionRequest(BaseModel):
    question: str
    document_id: str
    chat_history: List[dict] = []
    use_memory: bool = False

class Source(BaseModel):
    content: str
    page: Optional[int] = None
    similarity: Optional[float] = None

class AnswerResponse(BaseModel):
    answer: str
    sources: List[Source]
    document_id: str