"""
Local Offline QA Pipeline
- Embedding: BAAI/bge-large-en-v1.5
- Reranker: BAAI/bge-reranker-large
- Extractive QA: deepset/roberta-base-squad2
No internet required after first download.
"""

import logging
import numpy as np
import re
from typing import List, Dict, Any, Tuple, Optional
import traceback

logger = logging.getLogger(__name__)

# Try to import required libraries; gracefully degrade if missing
MODELS_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from transformers import pipeline
    import torch
    MODELS_AVAILABLE = True
    logger.info("✅ Local QA models libraries available (sentence-transformers, transformers, torch)")
except ImportError as e:
    logger.warning(f"⚠️ Local QA models not available. Install: pip install sentence-transformers transformers torch. Error: {e}")

# Model names (will be downloaded on first use)
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-large"
QA_MODEL = "deepset/roberta-base-squad2"


class LocalQAPipeline:
    """
    Complete local QA pipeline: embed → retrieve → rerank → extract answer
    """
    
    def __init__(self):
        self.embed_model = None
        self.reranker = None
        self.qa_pipeline = None
        self.device = "cpu"
        self._initialize_models()
    
    def _initialize_models(self):
        """Lazy load models on first use or init."""
        if not MODELS_AVAILABLE:
            logger.warning("⚠️ Local QA pipeline disabled (models not installed)")
            return
        
        try:
            # Auto-detect GPU
            if torch.cuda.is_available():
                self.device = "cuda"
                logger.info("🚀 GPU detected, using CUDA")
            else:
                self.device = "cpu"
                logger.info("💻 Using CPU (slower; consider GPU for production)")
            
            # Load embedding model
            logger.info(f"📥 Loading embedding model: {EMBEDDING_MODEL}")
            self.embed_model = SentenceTransformer(EMBEDDING_MODEL, device=self.device)
            logger.info("✅ Embedding model loaded")
            
            # Load reranker
            logger.info(f"📥 Loading reranker: {RERANKER_MODEL}")
            self.reranker = CrossEncoder(RERANKER_MODEL, device=self.device)
            logger.info("✅ Reranker loaded")
            
            # Load QA model
            logger.info(f"📥 Loading QA model: {QA_MODEL}")
            self.qa_pipeline = pipeline(
                "question-answering",
                model=QA_MODEL,
                tokenizer=QA_MODEL,
                device=0 if self.device == "cuda" else -1
            )
            logger.info("✅ QA model loaded")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize local QA models: {e}")
            traceback.print_exc()
    
    def is_available(self) -> bool:
        """Check if models are loaded and ready."""
        return self.embed_model is not None and self.reranker is not None and self.qa_pipeline is not None
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Convert texts to embedding vectors."""
        if not self.is_available():
            raise RuntimeError("Local QA pipeline not initialized")
        
        try:
            embeddings = self.embed_model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            return embeddings
        except Exception as e:
            logger.error(f"❌ Embedding failed: {e}")
            raise
    
    def rerank(self, query: str, chunks: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Rerank chunks by relevance to query using cross-encoder.
        Returns: list of (chunk_text, score) tuples, top-k only.
        """
        if not self.is_available() or not self.reranker:
            logger.warning("⚠️ Reranker not available, returning chunks as-is")
            return [(c, 0.5) for c in chunks[:top_k]]
        
        try:
            # Prepare pairs for reranker
            pairs = [(query, chunk) for chunk in chunks]
            
            # Get relevance scores
            scores = self.reranker.predict(pairs, show_progress_bar=False)
            
            # Sort by score (descending)
            ranked = sorted(
                zip(chunks, scores.tolist()),
                key=lambda x: x[1],
                reverse=True
            )
            
            return ranked[:top_k]
        except Exception as e:
            logger.error(f"❌ Reranking failed: {e}")
            return [(c, 0.5) for c in chunks[:top_k]]
    
    def extract_answer(
        self,
        query: str,
        context: str,
        max_answer_length: int = 200
    ) -> Dict[str, Any]:
        """
        Extract answer span from context using QA model.
        Applies smart trimming to remove extra context from factual queries.
        Returns: {"answer": str, "score": float, "start": int, "end": int}
        """
        if not self.is_available() or not self.qa_pipeline:
            logger.warning("⚠️ QA model not available")
            return {"answer": "", "score": 0.0, "start": 0, "end": 0}
        
        try:
            # Guard against empty context
            if not context or len(context.strip()) < 10:
                return {"answer": "", "score": 0.0, "start": 0, "end": 0}
            
            result = self.qa_pipeline(
                question=query,
                context=context,
                max_answer_length=max_answer_length
            )
            
            answer = result.get("answer", "")
            # Post-process: trim answer for factual queries
            answer = self._trim_answer(query, answer)
            
            return {
                "answer": answer,
                "score": float(result.get("score", 0.0)),
                "start": result.get("start", 0),
                "end": result.get("end", 0)
            }
        except Exception as e:
            logger.error(f"❌ QA extraction failed: {e}")
            return {"answer": "", "score": 0.0, "start": 0, "end": 0}
    
    def _trim_answer(self, query: str, answer: str) -> str:
        """
        Trim overly long answers for factual queries.
        E.g., if asked for 'name', extract only the name; for 'age', extract age number.
        """
        if not answer or len(answer) < 5:
            return answer
        
        q_lower = query.lower()
        
        # Query patterns for factual extraction
        patterns = {
            # Name queries
            r"\b(name|patient\s*name|full\s*name)\b": [
                r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+[A-Z][a-z]+)?)\b",  
                r"\b(?:Mrs?|Ms|Dr)\.?\s+([A-Za-z\s]+)\b"
            ],
            # Age queries  
            r"\b(age|old|years?\s*old|how\s*old)\b": [
                r"(\d{1,3})\s*(?:years?|yrs?|y\/o)",
                r"(\d{1,3})-year-old"
            ],
            # Gender queries
            r"\b(gender|sex|male|female)\b": [
                r"\b(male|female|m|f)\b"
            ],
            # Date queries
            r"\b(date|admission|discharge|admitted|discharged)\b": [
                r"(\d{1,2}[\/-]\d{1,2}[\/-]\d{2,4})",
                r"(\d{4}-\d{2}-\d{2})",
                r"([A-Z][a-z]{2}-\d{4})"
            ],
            # Blood pressure
            r"\b(blood\s*pressure|bp|hypertension)\b": [
                r"(\d{2,3}\/\d{2,3})\s*(?:mm\s*hg|mmhg)?",
                r"(\d{2,3})\s*/\s*(\d{2,3})"
            ],
            # Blood sugar/glucose
            r"\b(blood\s*sugar|glucose|sugar\s*level|fasting|postprandial)\b": [
                r"(\d{2,3}\s*mg\/dl|\d{2,3}\s*mg\s*dl)"
            ]
        }
        
        # Try to match query type and extract specific fact
        for pattern, extract_patterns in patterns.items():
            if re.search(pattern, q_lower):
                for extract_pattern in extract_patterns:
                    match = re.search(extract_pattern, answer, re.IGNORECASE)
                    if match:
                        extracted = match.group(1) if match.lastindex else match.group(0)
                        extracted = extracted.strip().rstrip('.,;:')
                        if len(extracted) > 2:
                            logger.info(f"✂️ Trimmed: '{answer}' → '{extracted}'")
                            return extracted
        
        # If no specific match, trim if answer is too long
        if len(answer) > 200:
            sentences = re.split(r'[.!?]', answer)
            if sentences and sentences[0].strip():
                trimmed = sentences[0].strip()
                logger.info(f"✂️ Long answer trimmed: '{answer[:100]}...' → '{trimmed}'")
                return trimmed
        
        return answer
    
    def pipeline(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_k_rerank: int = 5,
        top_k_qa: int = 3
    ) -> Dict[str, Any]:
        """
        Full pipeline: rerank chunks → extract answer from top K.
        
        Args:
            query: user question
            chunks: list of dicts with 'text', 'doc_id', 'chunk_id'
            top_k_rerank: how many chunks to pass to reranker
            top_k_qa: how many top reranked chunks to try for QA
        
        Returns:
            {
                "answer": extracted answer text,
                "confidence": float 0-1,
                "source_chunk_idx": index in original chunks,
                "source": {"doc_id": "...", "chunk_id": "..."},
                "rerank_score": float,
                "qa_score": float,
                "all_candidates": [{"answer": "...", "source": {...}, "scores": {...}}]
            }
        """
        if not chunks:
            logger.warning("⚠️ No chunks provided")
            return {
                "answer": "",
                "confidence": 0.0,
                "source_chunk_idx": -1,
                "source": {},
                "all_candidates": []
            }
        
        try:
            # Step 1: Extract chunk texts
            chunk_texts = [c.get("text", "") for c in chunks]
            
            # Step 2: Rerank
            reranked = self.rerank(query, chunk_texts, top_k=top_k_rerank)
            logger.info(f"🔄 Reranked {len(chunk_texts)} chunks → top {len(reranked)}")
            
            # Step 3: Try QA on top reranked chunks
            candidates = []
            for rank_idx, (chunk_text, rerank_score) in enumerate(reranked[:top_k_qa]):
                qa_result = self.extract_answer(query, chunk_text)
                
                # Find original chunk index
                orig_idx = chunk_texts.index(chunk_text) if chunk_text in chunk_texts else -1
                
                candidate = {
                    "answer": qa_result.get("answer", ""),
                    "qa_score": qa_result.get("score", 0.0),
                    "rerank_score": rerank_score,
                    "combined_score": 0.6 * rerank_score + 0.4 * qa_result.get("score", 0.0),
                    "source_chunk_idx": orig_idx,
                    "source": chunks[orig_idx] if orig_idx >= 0 else {},
                    "rank_position": rank_idx
                }
                candidates.append(candidate)
            
            if not candidates or not candidates[0]["answer"]:
                logger.warning("⚠️ No answer extracted from top chunks")
                return {
                    "answer": "",
                    "confidence": 0.2,
                    "source_chunk_idx": -1,
                    "source": {},
                    "all_candidates": candidates
                }
            
            # Best candidate
            best = sorted(candidates, key=lambda x: x["combined_score"], reverse=True)[0]
            
            # Confidence: normalize combined score to 0-1, clamp to reasonable range
            confidence = min(0.95, max(0.3, best["combined_score"]))
            
            # Boost confidence for short, specific answers (name, age, etc)
            if len(best["answer"]) < 30 and best["qa_score"] > 0.6:
                confidence = min(0.98, confidence + 0.05)
            
            logger.info(f"✅ Best answer found: '{best['answer'][:60]}...' (confidence: {confidence:.2f})")
            
            return {
                "answer": best["answer"],
                "confidence": float(confidence),
                "source_chunk_idx": best["source_chunk_idx"],
                "source": best["source"],
                "rerank_score": float(best["rerank_score"]),
                "qa_score": float(best["qa_score"]),
                "rank_position": best["rank_position"],
                "all_candidates": candidates
            }
        
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}")
            traceback.print_exc()
            return {
                "answer": "",
                "confidence": 0.0,
                "source_chunk_idx": -1,
                "source": {},
                "all_candidates": []
            }


# Global instance (lazy initialized)
_local_qa = None

def get_local_qa_pipeline() -> LocalQAPipeline:
    """Get or create the global local QA pipeline."""
    global _local_qa
    if _local_qa is None:
        _local_qa = LocalQAPipeline()
    return _local_qa
