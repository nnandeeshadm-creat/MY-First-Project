from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import shutil
import os
import asyncio
import signal
import sys
import json
from .offline_document_parser import ForensicDocumentExtractor
from .offline_llm_handler import OfflineLLMHandler
from .offline_query_manager import OfflineQueryManager
from .offline_rag_pipeline import OfflineRAGPipeline
from .local_qa_pipeline import get_local_qa_pipeline
from .hybrid_qa_pipeline import HybridQAPipeline
from .response_formatter import get_response_formatter

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Patient Discharge Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

forensic_extractor = ForensicDocumentExtractor()
llm_handler = OfflineLLMHandler()

# Initialize local QA pipeline (lazy loads models)
local_qa_pipeline = get_local_qa_pipeline()
print(f"🔍 Local QA Pipeline initialized: {'✅ Available' if local_qa_pipeline.is_available() else '⚠️ Using fallback'}")

# Vector manager for RAG
class SimpleVectorManager:
    def __init__(self):
        self.documents = {}
    
    def add_document(self, doc_id, text):
        self.documents[doc_id] = text
    
    def similarity_search(self, query, k=5, filter_source=None):
        class SimpleDocument:
            def __init__(self, content, metadata):
                self.page_content = content
                self.metadata = metadata
        
        results = []
        query_lower = query.lower()
        
        for doc_id, text in self.documents.items():
            if filter_source and doc_id != filter_source:
                continue
            
            lines = text.split('\n')
            relevant_lines = []
            
            for line in lines:
                if any(word in line.lower() for word in query_lower.split() if len(word) > 2):
                    relevant_lines.append(line)
            
            if relevant_lines:
                content = '\n'.join(relevant_lines[:10])  # Top 10 relevant lines
                results.append(SimpleDocument(content, {"source": doc_id}))
        
        return results[:k]
    
    def get_document_text(self, doc_id):
        return self.documents.get(doc_id, "")

vector_manager = SimpleVectorManager()
rag_pipeline = OfflineRAGPipeline(vector_manager, llm_handler)
query_manager = OfflineQueryManager(forensic_extractor, llm_handler, rag_pipeline)

# Initialize hybrid QA pipeline (combines local QA + structured fallback)
hybrid_qa = HybridQAPipeline(local_qa_pipeline, query_manager)
print(f"🔀 Hybrid QA Pipeline initialized: {'✅ Ready' if hybrid_qa.is_available() else '⚠️ Fallback mode'}")

# Store processing status
processing_status = {}

async def process_document_async(file_path: str, filename: str):
    """Process document in background using forensic extraction"""
    try:
        print(f"🔄 Starting forensic extraction for: {filename}")
        
        # EXTRACT mode: Forensic-level document extraction
        extraction_result = forensic_extractor.extract_document(file_path)
        
        if extraction_result.get('extraction_remarks'):
            for remark in extraction_result['extraction_remarks']:
                if remark.get('issue') == 'extraction_error':
                    processing_status[filename] = {
                        "status": "error", 
                        "message": remark.get('note', 'Extraction failed')
                    }
                    return
        
        text = extraction_result.get('full_text', '')
        print(f"✅ Forensic extraction completed: {len(text)} characters")
        
        # Add to vector store
        vector_manager.add_document(filename, text)
        
        # Process with query manager for backward compatibility
        query_manager.process_document(text, filename)
        
        processing_status[filename] = {
            "status": "completed",
            "message": f"Forensic extraction completed. Extracted {len(text)} characters",
            "filename": filename,
            "extracted_data": query_manager.structured_data,
            "forensic_data": extraction_result
        }
        
        print(f"✅ Forensic processing completed for: {filename}")
        
    except asyncio.CancelledError:
        print(f"⚠️ Processing cancelled for: {filename}")
        processing_status[filename] = {"status": "cancelled", "message": "Processing was cancelled"}
        raise
    except Exception as e:
        print(f"❌ Processing error for {filename}: {e}")
        processing_status[filename] = {
            "status": "error",
            "message": f"Processing failed: {str(e)}"
        }

@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload and process medical document"""
    try:
        # Validate file type
        file_ext = Path(file.filename).suffix.lower()
        supported_extensions = ['.pdf', '.txt', '.docx', '.doc', '.png', '.jpg', '.jpeg']
        
        if file_ext not in supported_extensions:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {file_ext}. Supported types: {', '.join(supported_extensions)}"
            )
        
        # Validate file size (50MB limit)
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to beginning
        
        if file_size > 50 * 1024 * 1024:  # 50MB
            raise HTTPException(
                status_code=400,
                detail="File size too large. Maximum size is 50MB."
            )
        
        print(f"📁 Processing file: {file.filename} ({file_size} bytes)")
        
        # Save file
        file_path = UPLOAD_DIR / file.filename
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"✅ File saved: {file_path}")
        
        # Initialize processing status
        processing_status[file.filename] = {
            "status": "processing",
            "message": "Starting document processing..."
        }
        
        # Process in background
        background_tasks.add_task(process_document_async, str(file_path), file.filename)
        
        return {
            "status": "processing",
            "filename": file.filename,
            "message": "Document upload successful. Processing started...",
            "processing_id": file.filename
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.get("/processing-status/{filename}")
async def get_processing_status(filename: str):
    """Check processing status"""
    status = processing_status.get(filename, {})
    return {
        "filename": filename,
        "status": status.get("status", "unknown"),
        "message": status.get("message", "Status not available"),

        "extracted_data": status.get("extracted_data", {}),
        "forensic_data": status.get("forensic_data", {})
    }

@app.post("/query")
async def query_document(payload: dict):
    """Enhanced query using tokenization and embeddings"""
    query = payload.get("query", "").strip()
    filename = payload.get("filename", "")
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    try:
        formatter = get_response_formatter()
        # Step 1: Tokenize query for better processing
        tokenized_query = llm_handler._preprocess_question(query)
        print(f"🔤 Tokenized query: {tokenized_query}")
        
        # Step 2: Prepare documents for search (prefer all uploaded docs; fallback to current/forensic)
        docs = []
        if filename and filename in vector_manager.documents:
            docs = [{"doc_id": filename, "page_content": vector_manager.documents.get(filename, "")}]
        elif vector_manager.documents:
            docs = [
                {"doc_id": doc_id, "page_content": text}
                for doc_id, text in vector_manager.documents.items()
                if (text or "").strip()
            ]
        elif forensic_extractor.extracted_data:
            docs = [{
                "doc_id": forensic_extractor.extracted_data.get('file', {}).get('filename') or "current_doc",
                "page_content": forensic_extractor.extracted_data.get('full_text', '')
            }]

        # First try hybrid QA pipeline (local QA + structured extraction) for concise answers
        if hybrid_qa.is_available() and docs:
            try:
                print("🔍 Trying hybrid QA pipeline (pre-embedding)...")
                chunks_for_qa = []
                full_text = ""
                for doc in docs:
                    full_text += doc.get("page_content", "") + "\n"
                    doc_id = doc.get("doc_id", "unknown")
                    text = doc.get("page_content", "")
                    sentences = [s.strip() for s in text.split('.') if s.strip()]
                    for i, sent in enumerate(sentences):
                        if len(sent) > 10:
                            chunks_for_qa.append({
                                "text": sent,
                                "doc_id": doc_id,
                                "chunk_id": f"{doc_id}__{i}",
                                "original_idx": i
                            })

                # Cap chunks to keep hybrid QA fast on CPU
                if len(chunks_for_qa) > 80:
                    chunks_for_qa = chunks_for_qa[:80]

                if chunks_for_qa:
                    hybrid_result = hybrid_qa.answer_query(
                        query,
                        chunks_for_qa,
                        full_text=full_text,
                        filename=filename,
                        top_k_rerank=5
                    )

                    if hybrid_result and hybrid_result.get("answer"):
                        print(f"✅ Hybrid QA answered: {hybrid_result['answer'][:80]}... (method: {hybrid_result.get('method')}, conf: {hybrid_result.get('confidence'):.2f})")
                        formatted_result = formatter.format_response(
                            query,
                            hybrid_result["answer"],
                            hybrid_result.get("confidence", 0.5),
                            hybrid_result.get("method", "hybrid")
                        )
                        return {
                            "answer": formatted_result["answer"],
                            "confidence": float(hybrid_result.get("confidence", 0.5)),
                            "category": hybrid_result.get("category", "hybrid"),
                            "processing_method": hybrid_result.get("method", "hybrid"),
                            "sources": hybrid_result.get("sources", []),
                            "suggestions": ["Ask about other details", "Explore more"],
                            "medical_instructions": [],
                            "safety_alerts": [],
                            "show_sections": hybrid_result.get("confidence", 0.5) < 0.5
                        }
            except Exception as e:
                print(f"⚠️ Hybrid QA error: {e}, continuing to embeddings")

        # Step 3: Use embeddings and semantic search across prepared docs if available
        embedding_result = None
        if docs:
            llm_handler.build_vector_index(docs)
            embedding_result = llm_handler.retrieve(tokenized_query, top_k=5)
            print(f"🔍 Found {len(embedding_result)} relevant chunks via embeddings (docs={len(docs)})")
        
        # Step 4: Enhanced answer generation using embeddings + traditional methods
        if embedding_result and len(embedding_result) > 0:
            # Use top chunks for complete context, lightly filtered by query terms
            def _filter_to_query_lines(text_val: str, q: str) -> str:
                try:
                    q_terms = [w for w in (q or "").lower().split() if len(w) > 2]
                    if not q_terms:
                        return text_val
                    kept = [ln for ln in (text_val or "").split('\n') if any(w in ln.lower() for w in q_terms)]
                    return '\n'.join(kept) if kept else text_val
                except Exception:
                    return text_val

            context_chunks = [_filter_to_query_lines(chunk['text'], query) for chunk in embedding_result[:3]]
            enhanced_context = "\n\n".join(context_chunks)
            
            # Generate answer using enhanced context
            enhanced_result = llm_handler.generate(
                f"Context:\n{enhanced_context}\n\nQuestion: {query}", 
                intent="general"
            )
            
            # Calculate confidence based on embedding scores
            avg_score = sum(float(chunk['score']) for chunk in embedding_result[:3]) / min(3, len(embedding_result))
            enhanced_confidence = float(min(0.9, max(0.3, avg_score * 0.8 + float(enhanced_result.get('confidence', 0.5)) * 0.2)))
            
            print(f"✅ Enhanced answer generated with confidence: {enhanced_confidence}")
            
            # Collect source metadata for transparency
            sources = []
            for res in embedding_result[:5]:
                meta = res.get('meta', {}) or {}
                sources.append({
                    "doc_id": meta.get('doc_id'),
                    "chunk_id": meta.get('chunk_id'),
                    "score": float(res.get('score', 0.0))
                })

            def clean_value(val):
                if hasattr(val, 'item'):
                    return val.item()
                elif hasattr(val, 'tolist'):
                    return val.tolist()
                elif isinstance(val, dict):
                    return {k: clean_value(v) for k, v in val.items()}
                elif isinstance(val, (list, tuple)):
                    return [clean_value(v) for v in val]
                elif isinstance(val, (int, float, str, bool, type(None))):
                    return val
                else:
                    return str(val)
            
            response = {
                "answer": str(enhanced_result.get('answer', '')),
                "confidence": float(enhanced_confidence),
                "category": "embedding_enhanced",
                "suggestions": clean_value(enhanced_result.get('suggestions', [])),
                "medical_instructions": clean_value(enhanced_result.get('medical_instructions', [])),
                "safety_alerts": clean_value(enhanced_result.get('safety_alerts', [])),
                "entities": clean_value(enhanced_result.get('medical_entities', [])),
                "embedding_chunks": int(len(embedding_result)),
                "semantic_scores": [float(chunk['score']) for chunk in embedding_result[:3]],
                "sources": sources,
                "indexed_docs": len(docs),
                "processing_method": "tokenization_embeddings_semantic_search",
                "tokenized_query": str(tokenized_query),
                "show_sections": bool(enhanced_confidence < 0.6)
            }

            # Clean and friendly formatting for embedding path
            formatted_result = formatter.format_response(
                query,
                response["answer"],
                response["confidence"],
                response["processing_method"]
            )
            response["answer"] = formatted_result["answer"]
            return response
        # Final fallback: Traditional processing
        print("📋 Using traditional structured extraction fallback")
        traditional_result = query_manager.handle_query(query)
        
        # Add section selector flag if no good match found
        show_sections = False
        if "not found" in traditional_result["answer"].lower() or traditional_result.get("confidence", 0) < 0.5:
            show_sections = True

        # Format response with greeting detection and answer cleanup
        formatted_result = formatter.format_response(
            query,
            traditional_result["answer"],
            traditional_result.get("confidence", 0.8),
            "traditional_structured_extraction"
        )

        return {
            "answer": formatted_result["answer"],
            "confidence": traditional_result.get("confidence", 0.8),
            "category": traditional_result.get("category", "General"),
            "suggestions": traditional_result.get("suggestions", []),
            "medical_instructions": traditional_result.get("medical_instructions", []),
            "safety_alerts": traditional_result.get("safety_alerts", []),
            "entities": traditional_result.get("entities", []),
            "processing_method": "traditional_structured_extraction",
            "show_sections": show_sections
        }
    except asyncio.CancelledError:
        raise
    except Exception as e:
        print(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.post("/extract-data")
async def extract_document_data():
    """Extract forensic-level structured data from document"""
    try:
        if not forensic_extractor.extracted_data:
            raise HTTPException(status_code=400, detail="No document data available. Please upload a document first.")
        
        return {
            "status": "success", 
            "forensic_data": forensic_extractor.extracted_data,
            "traditional_data": query_manager.structured_data,
            "extraction_type": "forensic_mcp",
            "blocks_count": len(forensic_extractor.extracted_data.get('blocks', [])),
            "tables_count": len(forensic_extractor.extracted_data.get('tables', [])),
            "forms_count": len(forensic_extractor.extracted_data.get('forms', [])),
            "entities_count": len(forensic_extractor.extracted_data.get('entities', []))
        }
    except Exception as e:
        print(f"Extract data error: {e}")
        raise HTTPException(status_code=500, detail=f"Data extraction failed: {str(e)}")

@app.get("/")
async def root():
    return {"message": "Patient Discharge Assistant API running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "mcp_protocol": "active",
        "forensic_extractor": "operational",
        "components": {
            "extract_mode": True,
            "answer_mode": True,
            "legacy_compatibility": True
        }
    }

# Graceful shutdown handler
def signal_handler(signum, frame):
    print("\n🔄 Gracefully shutting down...")
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

@app.get("/supported-formats")
async def get_supported_formats():
    """Return supported file formats for forensic extraction"""
    return {
        "supported_formats": ['.pdf', '.txt', '.docx', '.doc', '.png', '.jpg', '.jpeg', '.xlsx', '.pptx', '.html', '.csv', '.eml'],
        "extraction_capabilities": ["text", "tables", "forms", "metadata", "entities", "blocks", "chunks"],
        "protocol": "MCP QueryHandler",
        "modes": ["EXTRACT", "ANSWER"]
    }

@app.post("/mcp-extract")
async def mcp_extract_only(file_path: str):
    """Pure MCP EXTRACT mode endpoint"""
    try:
        extraction_result = forensic_extractor.extract_document(file_path)
        return extraction_result
    except asyncio.CancelledError:
        raise HTTPException(status_code=499, detail="Request cancelled")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MCP extraction failed: {str(e)}")

@app.post("/mcp-answer")
async def mcp_answer_only(payload: dict):
    """Pure MCP ANSWER mode endpoint"""
    query = payload.get("query", "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    try:
        mcp_response = forensic_extractor.answer_query(query)
        return {"mcp_response": mcp_response}
    except asyncio.CancelledError:
        raise HTTPException(status_code=499, detail="Request cancelled")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MCP answer failed: {str(e)}")

@app.get("/available-sections")
async def get_available_sections():
    """Get all available sections for UI selection"""
    try:
        if not query_manager.structured_data:
            return {"sections": [], "message": "No document uploaded"}
        
        sections = []
        for key, value in query_manager.structured_data.items():
            if value and isinstance(value, str):
                section_name = key.replace('_', ' ').title()
                preview = value[:80] + "..." if len(value) > 80 else value
                sections.append({
                    "key": key,
                    "name": section_name,
                    "preview": preview,
                    "length": len(value)
                })
        
        return {"sections": sections, "total_sections": len(sections)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get sections: {str(e)}")

@app.post("/get-section")
async def get_specific_section(payload: dict):
    """Get specific section content by key"""
    section_key = payload.get("section_key", "").strip()
    if not section_key:
        raise HTTPException(status_code=400, detail="Section key is required")
    
    try:
        if not query_manager.structured_data:
            raise HTTPException(status_code=400, detail="No document uploaded")
        
        content = query_manager.structured_data.get(section_key, "")
        if not content:
            raise HTTPException(status_code=404, detail="Section not found")
        
        section_name = section_key.replace('_', ' ').title()
        
        # Format as section response
        answer = f"📄 **{section_name}**\n\n{content}\n\n📝 This is the complete content from the selected section."
        
        return {
            "answer": answer,
            "category": "get_section",
            "confidence": 0.95,
            "suggestions": [],
            "section_name": section_name,
            "section_key": section_key
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get section: {str(e)}")

@app.post("/tokenize")
async def tokenize_text(payload: dict):
    """Tokenize text using Hugging Face transformers"""
    text = payload.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")
    
    try:
        # Use LLM handler's tokenization
        if llm_handler.llm_tokenizer:
            tokens = llm_handler.llm_tokenizer.encode(text, add_special_tokens=False)
            decoded_tokens = [llm_handler.llm_tokenizer.decode([token]) for token in tokens]
            
            return {
                "status": "success",
                "text": text,
                "token_count": len(tokens),
                "tokens": decoded_tokens[:50],  # First 50 tokens for display
                "token_ids": tokens[:50],
                "tokenizer_model": "gpt2",
                "method": "huggingface_transformers"
            }
        else:
            # Fallback to simple whitespace tokenization
            simple_tokens = text.split()
            return {
                "status": "success",
                "text": text,
                "token_count": len(simple_tokens),
                "tokens": simple_tokens[:50],
                "method": "whitespace_fallback"
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tokenization failed: {str(e)}")

@app.post("/generate-embedding")
async def generate_embedding(payload: dict):
    """Generate embedding vector using SentenceTransformers"""
    text = payload.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")
    
    try:
        if llm_handler.embed_model:
            # Generate embedding using SentenceTransformers
            embedding = llm_handler.embed_model.encode([text], convert_to_numpy=True)
            embedding_vector = embedding[0].tolist()
            
            return {
                "status": "success",
                "text": text,
                "embedding_dimension": len(embedding_vector),
                "embedding_vector": embedding_vector[:10],  # First 10 dimensions for display
                "model": "all-MiniLM-L6-v2",
                "method": "sentence_transformers"
            }
        else:
            raise HTTPException(status_code=503, detail="Embedding model not available")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")

@app.post("/semantic-search")
async def semantic_search(payload: dict):
    """Perform semantic similarity search using embeddings"""
    query = payload.get("query", "").strip()
    top_k = payload.get("top_k", 5)
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    try:
        # Check if we have documents indexed
        if not vector_manager.documents:
            raise HTTPException(status_code=400, detail="No documents available for search")
        
        # Build vector index if not already built
        docs = [{"doc_id": doc_id, "page_content": text} for doc_id, text in vector_manager.documents.items()]
        llm_handler.build_vector_index(docs)
        
        # Perform semantic search
        results = llm_handler.retrieve(query, top_k=top_k)
        
        return {
            "status": "success",
            "query": query,
            "results_count": len(results),
            "results": [
                {
                    "text": result['text'][:200] + "..." if len(result['text']) > 200 else result['text'],
                    "score": round(result['score'], 4),
                    "doc_id": result['meta']['doc_id'],
                    "chunk_id": result['meta']['chunk_id']
                }
                for result in results
            ],
            "method": "faiss_semantic_search"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Semantic search failed: {str(e)}")

@app.get("/embeddings-stats")
async def get_embeddings_stats():
    """Get statistics about embeddings and indexed documents"""
    try:
        stats = {
            "documents_indexed": len(vector_manager.documents),
            "total_text_length": sum(len(text) for text in vector_manager.documents.values()),
            "chunks_indexed": len(llm_handler._chunk_metadata),
            "embedding_model": "all-MiniLM-L6-v2" if llm_handler.embed_model else None,
            "tokenizer_model": "gpt2" if llm_handler.llm_tokenizer else None,
            "faiss_index_available": llm_handler._faiss_index is not None,
            "embedding_dimension": 384 if llm_handler.embed_model else None
        }
        
        return {"status": "success", "stats": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")