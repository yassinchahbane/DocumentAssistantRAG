import uuid
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import PGVector
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.documents import Document

from .config import config
from .database import Document
from .models import Source


class RagPipeline:
    def __init__(self):
        print("Initializing LangChain RAG Pipeline...")
        
        # 1. REPLACES: SentenceTransformer
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print(f"Embeddings loaded: {config.EMBEDDING_MODEL}")
        
        # 2. REPLACES: Your custom chunk_text()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""],
            length_function=len
        )
        print(f"Text splitter configured: {config.CHUNK_SIZE} chars, {config.CHUNK_OVERLAP} overlap")
        
        # 3. REPLACES: Manual Ollama HTTP calls
        self.llm = Ollama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_URL,
            temperature=0.0,
            timeout=180
        )
        print(f"LLM configured: {config.OLLAMA_MODEL}")
        
        # 4. REPLACES: f-string prompts
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a helpful assistant. Answer based ONLY on the context provided.
If the context doesn't contain the answer, say "I don't have enough information."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
        )
        print("Prompt template configured")
        
        # Store components for later use
        self.vectorstore = None
        self.qa_chain = None
        self.memory = None
        self.current_doc_id = None
    
    def get_vectorstore(self, db: Optional[Session] = None) -> PGVector:
        """Get or create PGVector instance"""
        if self.vectorstore is None:
            self.vectorstore = PGVector(
                connection_string=config.DATABASE_URL,
                embedding_function=self.embeddings,
                collection_name=getattr(config, 'COLLECTION_NAME', 'rag_documents')
            )
            print("PGVector instance created")
        return self.vectorstore
    
    def process_pdf(self, file_path: str, filename: str, db: Session) -> Dict[str, Any]:
        """Process PDF using LangChain - REPLACES your entire process_pdf()"""
        doc_id = str(uuid.uuid4())
        print(f"Processing document: {doc_id} ({filename})")
        
        # 1. REPLACES: extract_text_from_pdf()
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} pages")
        
        # 2. REPLACES: chunk_text()
        chunks = self.text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks")
        
        # Add custom metadata
        for chunk in chunks:
            chunk.metadata["document_id"] = doc_id
            chunk.metadata["filename"] = filename
            # If page number exists, keep it
            if "page" not in chunk.metadata:
                chunk.metadata["page"] = 1
        
        # 3. REPLACES: create_embeddings() + store_chunks()
        vectorstore = self.get_vectorstore(db)
        vectorstore.add_documents(chunks)
        print(f" Stored {len(chunks)} chunks in PGVector")
        
        # 4. KEEP: Save to your Document table for tracking
        db_doc = Document(id=doc_id, filename=filename)
        db.add(db_doc)
        db.commit()
        
        # 5. NEW: Create QA chain for this document
        self.current_doc_id = doc_id
        self.create_qa_chain(doc_id)
        
        return {
            "document_id": doc_id,
            "chunks_created": len(chunks),
            "pages_processed": len(documents)
        }
    
    def create_qa_chain(self, doc_id: str, with_memory: bool = False):
        """NEW: Create a RetrievalQA chain for a specific document"""
        vectorstore = self.get_vectorstore()
        self.current_doc_id = doc_id
        
        # Create retriever with metadata filtering
        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": config.TOP_K,
                "filter": {"document_id": doc_id}
            }
        )
        
        # Optional: Add memory for conversation
        if with_memory and self.memory is None:
            self.memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="result"
            )
        
        # Create QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",  # Options: "stuff", "map_reduce", "refine", "map_rerank"
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": self.prompt_template,
                "verbose": True
            }
        )
        print(f"QA chain created for document: {doc_id}")
    
    def search(self, db: Session, query: str, doc_id: str) -> List[Dict[str, Any]]:
        """REPLACES: Your manual SQL search with LangChain's similarity_search"""
        vectorstore = self.get_vectorstore(db)
        
        # LangChain handles the search
        results = vectorstore.similarity_search_with_score(
            query,
            k=config.TOP_K,
            filter={"document_id": doc_id}
        )

        # Keep documents created by the previous storage implementation queryable.
        if not results:
            from sqlalchemy import text

            query_embedding = self.embeddings.embed_query(query)
            legacy_results = db.execute(
                text("""
                    SELECT content, metadata, embedding <=> CAST(:embedding AS vector) AS distance
                    FROM document_chunks
                    WHERE metadata->>'document_id' = :doc_id
                    ORDER BY distance
                    LIMIT :limit
                """),
                {
                    "embedding": str(query_embedding),
                    "doc_id": doc_id,
                    "limit": config.TOP_K
                }
            ).mappings().all()

            return [
                {
                    "content": row["content"],
                    "metadata": row["metadata"] or {},
                    "similarity": row["distance"]
                }
                for row in legacy_results
            ]
        
        # Format results (same structure as your original for compatibility)
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity": score
            }
            for doc, score in results
        ]
    
    def generate_answer(self, question: str, search_results: List[Dict[str, Any]]):
        """REPLACES: Your manual generate_answer() with LangChain"""
        if not search_results:
            return {
                "answer": "No relevant information found in the document.",
                "sources": []
            }
        
        # Build context from search results
        context = "\n\n---\n\n".join([
            f"[Page {r['metadata'].get('page', 'unknown')}] {r['content']}" 
            for r in search_results
        ])
        
        # Use LangChain prompt template (REPLACES f-string)
        prompt = self.prompt_template.format(
            context=context,
            question=question
        )
        
        # Use LangChain LLM (REPLACES requests.post)
        try:
            answer = self.llm.invoke(prompt)
        except Exception as e:
            answer = f"Error: {str(e)}"
        
        # Format sources (same as before)
        sources = [
            {
                "content": r["content"][:300] + "...",
                "page": r["metadata"].get("page"),
                "similarity": r["similarity"]
            }
            for r in search_results
        ]
        
        return {"answer": answer, "sources": sources}
    
    def query(self, db: Session, question: str, doc_id: str, use_chain: bool = True):
        """REPLACES: Your query() method - now supports chain or manual fallback"""
        # Retrieve before calling the LLM so empty PGVector collections can
        # fall back to chunks created by the previous storage implementation.
        results = self.search(db, question, doc_id)
        return self.generate_answer(question, results)
    
    def query_with_memory(
        self,
        question: str,
        doc_id: str,
        chat_history: Optional[List[Dict]] = None
    ):
        """NEW: Query with conversation memory (LangChain feature)"""
        if self.qa_chain is None or self.current_doc_id != doc_id:
            self.create_qa_chain(doc_id, with_memory=True)

        if self.qa_chain is None:
            raise ValueError("No document processed. Upload a document first.")
        
        # Initialize memory if not exists
        if self.memory is None:
            self.memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="result"
            )
        
        # Add chat history to memory if provided
        if chat_history:
            for msg in chat_history:
                if msg.get("role") == "user":
                    self.memory.chat_memory.add_user_message(msg.get("content", ""))
                elif msg.get("role") == "assistant":
                    self.memory.chat_memory.add_ai_message(msg.get("content", ""))
        
        # Use chain with memory
        result = self.qa_chain.invoke({"query": question})
        
        # Add to memory
        self.memory.chat_memory.add_user_message(question)
        self.memory.chat_memory.add_ai_message(result["result"])
        
        # Format sources
        sources = [
            {
                "content": doc.page_content[:300] + "...",
                "page": doc.metadata.get("page", "unknown")
            }
            for doc in result.get("source_documents", [])
        ]
        
        return {
            "answer": result["result"],
            "sources": sources
        }
    
    def clear_memory(self):
        """NEW: Clear conversation memory"""
        if self.memory:
            self.memory.clear()
            print("Memory cleared")
    
    def get_similarity_scores(
        self,
        db: Session,
        query: str,
        doc_id: str,
        top_k: Optional[int] = None
    ):
        """NEW: Get similarity scores (like your original search)"""
        if top_k is None:
            top_k = config.TOP_K
            
        vectorstore = self.get_vectorstore(db)
        results = vectorstore.similarity_search_with_score(
            query,
            k=top_k,
            filter={"document_id": doc_id}
        )
        
        return [
            {
                "content": doc.page_content,
                "page": doc.metadata.get("page", "unknown"),
                "similarity": score
            }
            for doc, score in results
        ]