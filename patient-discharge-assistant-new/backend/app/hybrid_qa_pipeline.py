"""
Hybrid QA Pipeline
- First try: Local Extractive QA (deepset/roberta-base-squad2)
- Fallback: Structured section-based extraction from query_manager
- Result: Best of both worlds - accurate span extraction + safety fallback
"""

import logging
import re
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class HybridQAPipeline:
    """
    Combines local QA extraction with structured section extraction.
    Falls back gracefully when QA confidence is low.
    """
    
    def __init__(self, qa_pipeline, query_manager):
        """
        Args:
            qa_pipeline: LocalQAPipeline instance
            query_manager: OfflineQueryManager instance for structured fallback
        """
        self.qa_pipeline = qa_pipeline
        self.query_manager = query_manager
        self.confidence_threshold = 0.55  # Below this, try structured fallback
    
    def answer_query(
        self,
        query: str,
        chunks: list,
        full_text: str = "",
        filename: str = "",
        top_k_rerank: int = 5
    ) -> Dict[str, Any]:
        """
        Answer query using hybrid approach:
        1. Try local QA extraction on reranked chunks
        2. If confidence < threshold, try structured extraction
        3. Return best answer with appropriate confidence
        
        Args:
            query: user question
            chunks: list of chunk dicts with 'text', 'doc_id', 'chunk_id'
            full_text: full document text (for structured fallback)
            filename: document filename
            top_k_rerank: number of chunks to rerank
        
        Returns:
            {
                "answer": str,
                "confidence": float,
                "method": "qa_extraction" | "structured_extraction" | "not_found",
                "sources": list of source metadata,
                "category": str
            }
        """
        
        # Step 1: Try local QA extraction
        logger.info(f"🔄 HybridQA: Attempting QA extraction for '{query}'")
        qa_result = self._try_qa_extraction(query, chunks, top_k_rerank)
        
        if qa_result and qa_result.get("confidence", 0) >= self.confidence_threshold:
            logger.info(f"✅ HybridQA: QA extraction succeeded (conf={qa_result['confidence']:.2f})")
            return qa_result
        
        # Step 2: QA confidence too low, try structured extraction
        logger.info(f"⚠️ HybridQA: QA confidence low, trying structured fallback")
        
        # Use the query_manager if available
        if self.query_manager and self.query_manager.structured_data:
            structured_result = self._try_structured_extraction(query)
            
            if structured_result and structured_result.get("confidence", 0) > 0.3:
                logger.info(f"✅ HybridQA: Structured extraction succeeded (conf={structured_result['confidence']:.2f})")
                return structured_result
        
        # Step 3: All methods failed
        logger.info(f"❌ HybridQA: No answer found for '{query}'")
        return {
            "answer": "Information not clearly found in the document. Please try rephrasing your question.",
            "confidence": 0.2,
            "method": "not_found",
            "sources": [],
            "category": "no_answer"
        }
    
    def _try_qa_extraction(self, query: str, chunks: list, top_k: int = 5) -> Optional[Dict[str, Any]]:
        """Try extractive QA on reranked chunks."""
        if not self.qa_pipeline or not self.qa_pipeline.is_available():
            return None
        
        if not chunks:
            return None
        
        try:
            # Extract text from chunks
            chunk_texts = [c.get("text", "") for c in chunks if c.get("text", "").strip()]
            if not chunk_texts:
                return None
            
            # Rerank
            reranked = self.qa_pipeline.rerank(query, chunk_texts, top_k=top_k)
            
            if not reranked:
                return None
            
            # Try QA on top reranked chunks
            best_result = None
            best_score = 0
            best_chunk_idx = -1
            
            for i, (chunk_text, rerank_score) in enumerate(reranked[:3]):
                qa_result = self.qa_pipeline.extract_answer(query, chunk_text)
                
                if not qa_result or not qa_result.get("answer", "").strip():
                    continue
                
                # Combine rerank + QA scores
                combined_score = 0.6 * rerank_score + 0.4 * qa_result.get("score", 0.0)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_result = qa_result
                    best_chunk_idx = i
            
            if best_result and best_result.get("answer", "").strip():
                # Find original chunk for source metadata
                best_chunk = chunks[0] if chunks else {}
                for c in chunks:
                    if best_result.get("answer") in c.get("text", ""):
                        best_chunk = c
                        break
                
                return {
                    "answer": best_result.get("answer", "").strip(),
                    "confidence": min(0.95, max(0.5, best_score)),
                    "method": "qa_extraction",
                    "sources": [{
                        "doc_id": best_chunk.get("doc_id", ""),
                        "chunk_id": best_chunk.get("chunk_id", ""),
                        "score": best_score
                    }],
                    "category": "local_qa_extractive"
                }
        
        except Exception as e:
            logger.error(f"❌ QA extraction error: {e}")
        
        return None
    
    def _try_structured_extraction(self, query: str) -> Optional[Dict[str, Any]]:
        """Fall back to structured section-based extraction."""
        if not self.query_manager:
            return None
        
        try:
            # Use existing query_manager logic
            result = self.query_manager.handle_query(query)
            
            if result and result.get("answer"):
                # Adjust confidence for structured results
                answer = result.get("answer", "")
                conf = result.get("confidence", 0.8)
                
                # Lower confidence if it's a generic "not found" message
                if "not found" in answer.lower() or "not available" in answer.lower():
                    conf = 0.25
                
                return {
                    "answer": answer,
                    "confidence": conf,
                    "method": "structured_extraction",
                    "sources": result.get("section_key") and [{
                        "section": result.get("section_key", ""),
                        "source": "structured_data"
                    }] or [],
                    "category": result.get("category", "general")
                }
        
        except Exception as e:
            logger.error(f"❌ Structured extraction error: {e}")
        
        return None
    
    def is_available(self) -> bool:
        """Check if hybrid pipeline is ready."""
        return (self.qa_pipeline and self.qa_pipeline.is_available()) or bool(self.query_manager)
