# Transformers, SentenceTransformers, FAISS algorithms

import re
import string
import random
import hashlib
import json
from typing import Dict, List, Optional, Any
from difflib import SequenceMatcher
from collections import defaultdict
from datetime import datetime
import math
import sys
import traceback
import numpy as np

# Transformers library
try:
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    from transformers import pipeline, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTE_TRANS_AVAILABLE = True
except Exception:
    SENTE_TRANS_AVAILABLE = False

# FAISS library
try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

# Model constants
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_TOKENIZER_NAME = "gpt2"
CHUNK_SIZE_TOKENS = 600
CHUNK_STRIDE_TOKENS = 200
EMBED_BATCH = 64

random.seed(42)


class OfflineLLMHandler:
    def __init__(self):
        self._faiss_index = None
        self._chunk_metadata: List[Dict[str, Any]] = []
        self.embed_model = None
        self.llm_tokenizer = None
        self.medical_ner = None
        self.semantic_model = None
        self.medical_knowledge = {
            'conditions': {
                'diabetes': {'aliases': ['dm', 'diabetes mellitus', 'diabetic', 'sugar disease']},
                'hypertension': {'aliases': ['htn', 'high blood pressure', 'high bp']},
                'heart_disease': {'aliases': ['cardiac', 'heart condition', 'coronary', 'chd']}
            },
            'medications': {
                'metformin': {'aliases': ['metformin']},
                'amlodipine': {'aliases': ['amlodipine']},
                'aspirin': {'aliases': ['aspirin']}
            }
        }

        self.response_enhancer = MedicalResponseEnhancer()
        self.suggestion_generator = SmartSuggestionGenerator()
        self.instruction_generator = MedicalInstructionGenerator(self.medical_knowledge)

        self.response_templates = {
            'medical_professional': self._medical_professional_template,
            'patient_friendly': self._patient_friendly_template,
            'technical_detailed': self._technical_detailed_template,
            'conversational': self._conversational_template,
            'educational': self._educational_template,
            'emergency_aware': self._emergency_aware_template
        }

        self.context_awareness = {}
        self.response_history = []
        self.conversation_context = []
        self.personality_traits = {
            'empathy_level': 0.9,
            'technical_depth': 0.8,
            'conversational_tone': 0.95,
            'safety_awareness': 1.0,
            'educational_focus': 0.85
        }

        self.capabilities = {
            'medical_reasoning': True,
            'contextual_understanding': True,
            'safety_monitoring': True,
            'educational_content': True,
            'personalized_responses': True
        }

        # improved patterns
        self.field_patterns = {
            "patient_name": {
                "keywords": ["name", "patient name", "full name", "pt name", "patient", "mr", "mrs", "ms", "dr"],
                "patterns": [
                    r"(?:Patient\s+)?Name\s*[:\-]\s*([A-Za-z\-\.'\s]+)",
                    r"(?:Mr|Mrs|Ms|Dr)\.?\s+([A-Za-z\-\.'\s]+)",
                    r"Patient\s*[:\-]\s*([A-Za-z\-\.'\s]+)"
                ],
                "priority": 10,
                "confidence_threshold": 0.5
            },
            "age": {
                "keywords": ["age", "how old", "years old", "y/o", "yo", "years", "yrs"],
                "patterns": [
                    r"Age\s*[:\-]\s*(\d+)\s*(?:years?|yrs?|Y)?",
                    r"\(Age[:\s]*(\d+)[^\)]*\)",
                    r"(\d+)\s*(?:year|yr)\s*old",
                    r"(\d+)\s*months?\s*old"  # support months for infants
                ],
                "priority": 9,
                "confidence_threshold": 0.6
            },
            "gender": {
                "keywords": ["gender", "sex", "male", "female", "m", "f"],
                "patterns": [
                    r"Gender\s*[:\-]\s*(Male|Female|M|F)",
                    r"Sex\s*[:\-]\s*(Male|Female|M|F)",
                    r"\b(Male|Female|M|F)\b"
                ],
                "priority": 8,
                "confidence_threshold": 0.6
            },
            "diagnosis": {
                "keywords": ["diagnosis", "condition", "problem", "illness", "disease", "diagnosed with"],
                "patterns": [
                    r"(?:Discharge\s+)?Diagnosis\s*[:\-]\s*([^\n]+)",
                    r"Diagnosed\s+with\s*[:\-]?\s*([^\n]+)",
                    r"Primary\s+Diagnosis\s*[:\-]\s*([^\n]+)"
                ],
                "priority": 9,
                "confidence_threshold": 0.5
            },
            "medications": {
                "keywords": ["medication", "medicine", "drug", "prescription", "pills", "tablets", "meds"],
                "patterns": [
                    r"(?:Discharge\s+)?Medications?\s*[:\-]\s*([^\n]+(?:\n[^\n]*)*?)(?=\n\s*[A-Z]|$)",
                    r"Prescribed\s*[:\-]\s*([^\n]+)",
                    r"Take\s+([^\n]+)"
                ],
                "priority": 9,
                "confidence_threshold": 0.5
            }
        }

        self.medical_synonyms = {
            "diabetes": ["dm", "diabetes mellitus", "diabetic", "sugar disease", "type 2 diabetes", "t2dm"],
            "hypertension": ["htn", "high blood pressure", "high bp", "elevated bp", "arterial hypertension"],
            "medication": ["medicine", "drug", "prescription", "pills", "tablets", "meds", "pharmaceuticals"],
            "doctor": ["physician", "consultant", "dr", "attending", "medical officer", "clinician"],
            "hospital": ["medical center", "clinic", "healthcare facility", "medical facility", "health center"],
            "heart_disease": ["cardiac condition", "coronary artery disease", "cad", "heart condition", "cardiovascular disease"],
            "blood_pressure": ["bp", "arterial pressure", "systolic", "diastolic"],
            "blood_sugar": ["glucose", "blood glucose", "sugar level", "glycemic level", "hba1c"]
        }

        self.emergency_keywords = [
            'chest pain', 'difficulty breathing', 'severe headache', 'stroke symptoms',
            'heart attack', 'emergency', 'urgent', 'severe pain', 'bleeding',
            'unconscious', 'seizure', 'allergic reaction'
        ]

        self._init_nlp_components()

    def _init_nlp_components(self):
        """Initialize NLP models: Transformers, SentenceTransformers, FAISS"""
        # SentenceTransformers embedding model
        if SENTE_TRANS_AVAILABLE:
            try:
                self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)
                print("✅ Embedding model loaded:", EMBED_MODEL_NAME)
            except Exception as e:
                print("⚠️ Embedding model load failed:", e)
                self.embed_model = None
        else:
            print("ℹ️ sentence-transformers not available — embeddings disabled.")
            self.embed_model = None

        # Hugging Face AutoTokenizer
        if TRANSFORMERS_AVAILABLE:
            try:
                self.llm_tokenizer = AutoTokenizer.from_pretrained(LLM_TOKENIZER_NAME, use_fast=True)
                if getattr(self.llm_tokenizer, "pad_token", None) is None:
                    self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token
                print("✅ Tokenizer loaded:", LLM_TOKENIZER_NAME)
            except Exception as e:
                print("⚠️ Tokenizer load failed:", e)
                self.llm_tokenizer = None
        else:
            print("ℹ️ transformers not available — using simple whitespace tokenizer for chunking.")
            self.llm_tokenizer = None

        # Transformers NER pipeline
        if TRANSFORMERS_AVAILABLE:
            try:
                self.medical_ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")
                print("✅ NER pipeline loaded")
            except Exception as e:
                print("⚠️ NER pipeline load failed:", e)
                self.medical_ner = None
        else:
            self.medical_ner = None

    # Tokenization algorithms
    def _chunk_text_by_tokens(self, text: str):
        """Tokenization and chunking algorithm"""
        if self.llm_tokenizer:
            try:
                token_ids = self.llm_tokenizer.encode(text, add_special_tokens=False)
            except Exception:
                tokens = text.split()
                token_ids = list(range(len(tokens)))
            chunks = []
            i = 0
            while i < len(token_ids):
                end = min(i + CHUNK_SIZE_TOKENS, len(token_ids))
                try:
                    chunk_text = self.llm_tokenizer.decode(token_ids[i:end], skip_special_tokens=True, clean_up_tokenization_spaces=True)
                except Exception:
                    chunk_text = " ".join(text.split()[i:end]) if text.split() else text
                chunks.append((chunk_text, i, end))
                if end == len(token_ids):
                    break
                i = i + CHUNK_SIZE_TOKENS - CHUNK_STRIDE_TOKENS
            return chunks
        else:
            parts = []
            approx_chars = CHUNK_SIZE_TOKENS * 4
            i = 0
            while i < len(text):
                chunk_text = text[i:i+approx_chars]
                parts.append((chunk_text, i, min(i+approx_chars, len(text))))
                i += approx_chars - (CHUNK_STRIDE_TOKENS * 4)
            return parts

    # FAISS vector indexing algorithms
    def build_vector_index(self, docs: List[Dict[str, Any]]):
        """FAISS HNSW index building with SentenceTransformers embeddings"""
        self._chunk_metadata = []
        texts = []
        for doc in docs:
            doc_id = doc.get('doc_id') or doc.get('filename') or f"doc_{len(self._chunk_metadata)}"
            text = doc.get('page_content', '') or ""
            if not text.strip():
                continue
            chunks = self._chunk_text_by_tokens(text)
            for idx, (chunk_text, start_t, end_t) in enumerate(chunks):
                meta = {
                    'doc_id': doc_id,
                    'chunk_id': f"{doc_id}__{idx}",
                    'text': chunk_text,
                    'start_token': start_t,
                    'end_token': end_t
                }
                self._chunk_metadata.append(meta)
                texts.append(chunk_text)

        if not texts:
            print("⚠️ No text chunks to index.")
            self._faiss_index = None
            return

        if self.embed_model is None or not FAISS_AVAILABLE:
            print("⚠️ Embeddings disabled (missing sentence-transformers) or FAISS not available.")
            self._faiss_index = None
            return

        # SentenceTransformers batch embedding
        try:
            emb_batches = []
            for i in range(0, len(texts), EMBED_BATCH):
                batch_texts = texts[i:i+EMBED_BATCH]
                emb_batch = self.embed_model.encode(batch_texts, convert_to_numpy=True, show_progress_bar=False)
                emb_batches.append(emb_batch)
            if not emb_batches:
                return

            # Stack to (n_chunks, dim) and ensure float32 for FAISS
            all_embs = np.vstack(emb_batches).astype('float32')
            dim = all_embs.shape[1]

            # FAISS HNSW algorithm
            index = faiss.IndexHNSWFlat(dim, 32)
            index.hnsw.efConstruction = 200
            faiss.normalize_L2(all_embs)
            index.add(all_embs)
            index.hnsw.efSearch = 64
            self._faiss_index = index
            print(f"✅ Built FAISS index: {len(texts)} chunks (dim={dim})")
        except Exception as e:
            print("❌ Failed to build FAISS index:", e)
            traceback.print_exc()
            self._faiss_index = None

    def retrieve(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """FAISS similarity search algorithm"""
        if self._faiss_index is None or self.embed_model is None:
            q = query.lower().strip()
            results = []
            for idx, meta in enumerate(self._chunk_metadata):
                txt = meta['text'].lower()
                common = sum(1 for w in set(q.split()) if w in txt)
                score = common / max(1, len(set(q.split())))
                if score > 0:
                    results.append({'score': score, 'meta': meta, 'text': meta['text']})
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:top_k]
        try:
            q_emb = self.embed_model.encode([query], convert_to_numpy=True).astype('float32')
            faiss.normalize_L2(q_emb)
            D, I = self._faiss_index.search(q_emb, top_k)
            results = []
            for score, idx in zip(D[0], I[0]):
                if idx < 0 or idx >= len(self._chunk_metadata):
                    continue
                meta = self._chunk_metadata[idx]
                results.append({'score': float(score), 'meta': meta, 'text': meta['text']})
            return results
        except Exception as e:
            print("❌ Retrieval failed:", e)
            traceback.print_exc()
            return []

    # Core algorithms
    def generate(self, prompt: str, intent: str = "general") -> Dict[str, Any]:
        """Multi-strategy answer generation algorithm"""
        question = self._extract_question(prompt)
        context = self._extract_context(prompt)

        if not context.strip():
            return {
                'answer': "Please upload a medical document first, then I can answer your questions about it.",
                'suggestions': ['Upload a medical document', 'Try asking about patient information', 'Ask about medications or diagnosis'],
                'medical_instructions': [], 'safety_alerts': [], 'confidence': 0.0
            }

        safety_alerts = self._check_safety_concerns(question, context)
        processed_question = self._preprocess_question(question)
        medical_entities = self._extract_medical_entities(question, context)

        base_answer = self._multi_strategy_answer(processed_question, context)
        confidence = self._calculate_confidence(base_answer, question, context)

        enhanced_answer = base_answer
        medical_instructions = self.instruction_generator.generate_instructions(question, base_answer, medical_entities)
        smart_suggestions = self.suggestion_generator.generate_suggestions(question, base_answer, medical_entities, context)
        final_answer = self._apply_personality_and_safety(enhanced_answer, question, safety_alerts)
        self._update_conversation_context(question, final_answer, medical_entities)
        template_type = self._select_template_type(question, intent)

        return {
            'answer': final_answer,
            'suggestions': smart_suggestions,
            'medical_instructions': medical_instructions,
            'safety_alerts': safety_alerts,
            'confidence': confidence,
            'medical_entities': medical_entities,
            'template_used': template_type
        }

    def extractive_answer(self, query: str, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """RAG pipeline with FAISS retrieval"""
        if not docs:
            return {
                'answer': "No relevant information found in the document.",
                'suggestions': ['Try uploading a medical document', 'Ask about patient information', 'Check if the document contains the information you need'],
                'medical_instructions': [], 'safety_alerts': [], 'confidence': 0.0
            }

        try:
            self.build_vector_index(docs)
        except Exception as e:
            print("⚠️ build_vector_index raised:", e)

        retrieved = self.retrieve(query, top_k=10)
        if not retrieved:
            combined_text = " ".join([d.get('page_content', '') for d in docs])
            return self.generate(f"Context: {combined_text}\n\nQuestion: {query}")

        top_n = retrieved[:3]
        combined_context = "\n\n".join([f"[Source: {r['meta']['doc_id']} | score: {r['score']:.3f}]\n{r['text']}" for r in top_n])
        return self.generate(f"Context:\n{combined_context}\n\nQuestion: {query}")

    # Medical extraction algorithms
    def _check_safety_concerns(self, question: str, context: str) -> List[str]:
        alerts = []
        ql = question.lower()
        cl = context.lower()
        for keyword in self.emergency_keywords:
            if keyword in ql or keyword in cl:
                alerts.append(f"⚠️ If experiencing {keyword}, seek immediate medical attention or call emergency services")
        if any(word in ql for word in ['side effect', 'adverse reaction', 'allergic']):
            alerts.append("⚠️ For medication concerns or adverse reactions, contact your healthcare provider immediately")
        return alerts[:2]

    def _extract_medical_entities(self, question: str, context: str) -> List[Dict[str, Any]]:
        entities = []
        # Transformers NER algorithm
        if self.medical_ner:
            try:
                ner_results = self.medical_ner(question + " " + context[:500])
                for ent in ner_results:
                    if ent.get('score', 0) > 0.8:
                        entities.append({'text': ent.get('word'), 'label': ent.get('entity'), 'confidence': ent.get('score')})
            except Exception:
                pass
        # Rule-based entity extraction
        entities.extend(self._rule_based_entity_extraction(question, context))
        unique = {}
        for e in entities:
            key = (e.get('text'), e.get('label'))
            if key not in unique:
                unique[key] = e
        return list(unique.values())

    def _rule_based_entity_extraction(self, question: str, context: str) -> List[Dict[str, Any]]:
        entities = []
        text = (question + " " + context).lower()
        for condition, info in self.medical_knowledge.get('conditions', {}).items():
            aliases = info.get('aliases', [])
            if any(alias in text for alias in [condition] + aliases):
                entities.append({'text': condition, 'label': 'CONDITION', 'confidence': 0.9})
        for med, info in self.medical_knowledge.get('medications', {}).items():
            aliases = info.get('aliases', [])
            if any(alias in text for alias in aliases + [med]):
                entities.append({'text': med, 'label': 'MEDICATION', 'confidence': 0.85})
        return entities

    def _calculate_confidence(self, answer: str, question: str, context: str) -> float:
        if not answer or "not found" in answer.lower() or "no relevant information" in answer.lower():
            return 0.2
        confidence = 0.5
        if len(answer) > 80:
            confidence += 0.2
        if ':' in answer:
            confidence += 0.05
        if any(word in answer.lower() for word in ['mg', 'tablet', 'daily', 'twice']):
            confidence += 0.1
        if any(phrase in answer.lower() for phrase in ['might be', 'possibly', 'unclear']):
            confidence -= 0.2
        return min(max(confidence, 0.0), 1.0)

    def _update_conversation_context(self, question: str, answer: str, entities: List[Dict]):
        self.conversation_context.append({'question': question, 'answer': answer, 'entities': entities, 'timestamp': datetime.now().isoformat()})
        if len(self.conversation_context) > 5:
            self.conversation_context = self.conversation_context[-5:]

    # Template algorithms
    def _medical_professional_template(self, query: str, content: str, intent: str, entities: List[Dict] = None) -> str:
        if not content.strip() or "not found" in content.lower():
            return "The requested clinical data is not documented in the available medical record. Consider reviewing additional documentation or contacting the primary care team."
        professional_phrases = ["Clinical documentation indicates:", "Patient presentation demonstrates:", "Medical assessment reveals:"]
        intro = random.choice(professional_phrases)
        clinical_context = self._generate_clinical_context(entities) if entities else ""
        if intent == "get_diagnosis":
            response = f"{intro}\n\n**Primary Diagnoses:**\n{content}"
            if clinical_context:
                response += f"\n\n**Clinical Considerations:**\n{clinical_context}"
            response += "\n\n*Recommend correlation with clinical presentation and diagnostic workup.*"
            return response
        elif intent == "get_medications":
            response = f"{intro}\n\n**Discharge Pharmacotherapy:**\n{content}"
            if clinical_context:
                response += f"\n\n**Medication Guidance:**\n{clinical_context}"
            response += "\n\n*Ensure patient counseling on medication adherence and monitoring.*"
            return response
        else:
            response = f"{intro}\n\n{content}"
            if clinical_context:
                response += f"\n\n**Additional Context:**\n{clinical_context}"
            response += "\n\n*Clinical correlation advised.*"
            return response

    def _generate_clinical_context(self, entities: List[Dict]) -> str:
        context_parts = []
        for entity in entities:
            if entity['label'] == 'CONDITION':
                info = self.medical_knowledge['conditions'].get(entity['text'])
                if info:
                    context_parts.append(f"• {entity['text'].title()}: {info.get('instructions', '')}")
            elif entity['label'] == 'MEDICATION':
                info = self.medical_knowledge['medications'].get(entity['text'])
                if info:
                    context_parts.append(f"• {entity['text'].title()}: {info.get('purpose', '')}")
        return '\n'.join(context_parts[:3])

    def _patient_friendly_template(self, query: str, content: str, intent: str, entities: List[Dict] = None) -> str:
        if not content.strip() or "not found" in content.lower():
            return "😊 I don't see that specific information in your medical records. Let me know what else you'd like to know - I'm here to help explain your health information!"
        formatted_content = self._format_with_medical_emojis(content, intent)
        if intent == "get_patient_info":
            return f"👩‍⚕️ **Patient Information**\n\n{formatted_content}\n\n📝 Is there anything specific about the patient details you'd like me to explain?"
        elif intent == "get_diagnosis":
            educational_info = self._get_condition_education(content)
            response = f"🩺 **Medical Conditions**\n\n{formatted_content}"
            if educational_info:
                response += f"\n\n📚 **What this means:**\n{educational_info}"
            response += "\n\n💙 Your healthcare team is managing these conditions. Do you have questions about your diagnosis?"
            return response
        elif intent == "get_medications":
            med_guidance = self._get_medication_guidance(content)
            response = f"💊 **Your Medications**\n\n{formatted_content}"
            if med_guidance:
                response += f"\n\n📝 **Important Notes:**\n{med_guidance}"
            response += "\n\n✅ Take these exactly as prescribed. Contact your doctor if you have concerns!"
            return response
        else:
            return f"📝 **Medical Information**\n\n{formatted_content}\n\n😊 Hope this helps! Feel free to ask more questions."

    def _generate_educational_content(self, entities: List[Dict]) -> str:
        content_parts = []
        for entity in entities:
            if entity['label'] == 'CONDITION':
                condition_info = self.medical_knowledge['conditions'].get(entity['text'])
                if condition_info:
                    content_parts.append(f"• {entity['text'].title()}: {condition_info.get('instructions', '')}")
            elif entity['label'] == 'MEDICATION':
                med_info = self.medical_knowledge['medications'].get(entity['text'])
                if med_info:
                    content_parts.append(f"• {entity['text'].title()}: {med_info.get('instructions', '')}")
        return '\n'.join(content_parts[:3])

    def _format_with_medical_emojis(self, content: str, intent: str) -> str:
        lines = content.split('\n')
        formatted_lines = []
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            if intent == "get_medications":
                if line[0:2].strip().isdigit():
                    formatted_lines.append(f"💊 {line}")
                else:
                    formatted_lines.append(line)
            elif intent == "get_diagnosis":
                if line[0:2].strip().isdigit():
                    formatted_lines.append(f"🩺 {line}")
                else:
                    formatted_lines.append(line)
            elif intent == "get_patient_info":
                if 'name' in line.lower():
                    formatted_lines.append(f"👤 {line}")
                elif 'age' in line.lower():
                    formatted_lines.append(f"🎂 {line}")
                elif 'gender' in line.lower():
                    formatted_lines.append(f"♀️ {line}" if 'female' in line.lower() else f"♂️ {line}")
                else:
                    formatted_lines.append(line)
            else:
                formatted_lines.append(line)
        return '\n'.join(formatted_lines)

    def _get_condition_education(self, content: str) -> str:
        education = []
        cl = content.lower()
        if 'diabetes' in cl:
            education.append("• **Diabetes**: Your body has trouble controlling blood sugar levels")
            education.append("• **Management**: Take medications regularly, follow diet, monitor blood sugar")
        if 'hypertension' in cl or 'blood pressure' in cl:
            education.append("• **Hypertension**: High blood pressure that needs regular monitoring")
            education.append("• **Care**: Take BP medications daily, limit salt, exercise regularly")
        if 'gastroenteritis' in cl:
            education.append("• **Gastroenteritis**: Stomach infection causing nausea and loose stools")
            education.append("• **Recovery**: Stay hydrated, eat light foods, avoid outside food")
        return '\n'.join(education[:4])

    def _get_medication_guidance(self, content: str) -> str:
        guidance = []
        cl = content.lower()
        if 'metformin' in cl:
            guidance.append("• **Metformin**: Take with food to avoid stomach upset")
        if 'telmisartan' in cl:
            guidance.append("• **Telmisartan**: Blood pressure medicine - take at same time daily")
        if 'pantoprazole' in cl:
            guidance.append("• **Pantoprazole**: Stomach protection - take before meals")
        if 'paracetamol' in cl:
            guidance.append("• **Paracetamol**: For fever/pain only when needed")
        return '\n'.join(guidance[:4])

    def _educational_template(self, query: str, content: str, intent: str, entities: List[Dict] = None) -> str:
        if not content.strip():
            return "Let me help you understand your medical information better. What specific aspect would you like me to explain?"
        intro = random.choice(["Let me break this down for you:", "Here's what you need to know:", "Let me explain this in simple terms:", "Understanding your health information:"])
        simplified = self._simplify_medical_terms(content)
        response = f"{intro}\n\n{simplified}"
        if entities:
            tips = self._generate_educational_tips(entities)
            if tips:
                response += f"\n\n**Key Points to Remember:**\n{tips}"
        return response

    def _emergency_aware_template(self, query: str, content: str, intent: str, entities: List[Dict] = None) -> str:
        emergency_indicators = ['chest pain', 'difficulty breathing', 'severe', 'emergency', 'urgent']
        if any(ind in query.lower() for ind in emergency_indicators):
            return f"🚨 **IMPORTANT**: If you're experiencing emergency symptoms, please call emergency services immediately or go to the nearest emergency room.\n\nRegarding your question: {content}\n\nFor non-emergency concerns, contact your healthcare provider."
        return self._conversational_template(query, content, intent, entities)

    def _simplify_medical_terms(self, content: str) -> str:
        simplifications = {
            'hypertension': 'high blood pressure',
            'diabetes mellitus': 'diabetes (high blood sugar)',
            'myocardial infarction': 'heart attack',
            'cerebrovascular accident': 'stroke',
            'pharmacotherapy': 'medication treatment',
            'therapeutic': 'treatment',
            'prophylactic': 'preventive'
        }
        simplified = content
        for k, v in simplifications.items():
            simplified = re.sub(k, v, simplified, flags=re.IGNORECASE)
        return simplified

    def _generate_educational_tips(self, entities: List[Dict]) -> str:
        tips = []
        for entity in entities:
            if entity['label'] == 'CONDITION':
                info = self.medical_knowledge['conditions'].get(entity['text'])
                if info and 'instructions' in info:
                    tips.append(f"• {info['instructions']}")
        return '\n'.join(tips[:3])

    def _technical_detailed_template(self, query: str, content: str, intent: str, entities: List[Dict] = None) -> str:
        if not content.strip() or "not found" in content.lower():
            return "Comprehensive analysis of available medical documentation does not contain the requested information parameters."
        intro = random.choice(["Detailed medical record analysis reveals:", "Comprehensive documentation review shows:"])
        lines = content.split('\n')
        formatted = '\n'.join([f"• {line.strip()}" for line in lines if line.strip()])
        return f"{intro}\n\n{formatted}\n\n**Clinical Significance:** This information should be interpreted within the broader clinical context and patient presentation."

    def _conversational_template(self, query: str, content: str, intent: str, entities: List[Dict] = None) -> str:
        if not content.strip() or "not found" in content.lower():
            return "Hmm, I don't see that information in the document. What else would you like to know?"
        starter = random.choice(["Great question! Here's what I found:", "I can help with that. The records show:", "Sure thing! Looking at the information:"])
        return f"{starter}\n\n{content}\n\nAnything else you'd like to know about this?"

    def _apply_personality_and_safety(self, response: str, query: str, safety_alerts: List[str]) -> str:
        if safety_alerts:
            response = '\n'.join(safety_alerts) + '\n\n' + response
        if any(word in query.lower() for word in ['pain', 'worried', 'concerned', 'scared', 'afraid']):
            if self.personality_traits['empathy_level'] > 0.8:
                response += "\n\n💙 I understand this might be concerning. Your feelings are completely normal, and your healthcare team is here to support you."
        if any(word in query.lower() for word in ['how', 'why', 'what does', 'explain']):
            if self.personality_traits['educational_focus'] > 0.7:
                response += "\n\n📚 Would you like me to explain any medical terms or provide more details about this topic?"
        if self.personality_traits['conversational_tone'] > 0.9:
            response += "\n\n❓ Feel free to ask if you have any other questions!"
        return response

    def _select_template_type(self, query: str, intent: str) -> str:
        ql = query.lower()
        if any(word in ql for word in ['clinical', 'medical professional', 'doctor']):
            return 'medical_professional'
        elif any(word in ql for word in ['technical', 'detailed analysis', 'comprehensive']):
            return 'technical_detailed'
        else:
            return 'patient_friendly'

    def _preprocess_question(self, question: str) -> str:
        for term, synonyms in self.medical_synonyms.items():
            for synonym in synonyms:
                pattern = r'\b' + re.escape(synonym) + r'\b'
                question = re.sub(pattern, term, question, flags=re.IGNORECASE)
        question = question.lower().strip()
        question = re.sub(r'\s+', ' ', question)
        return question

    def _multi_strategy_answer(self, question: str, context: str) -> str:
        # Strategy 1: Enhanced field matching
        field_answer = self._enhanced_field_matching(question, context)
        if field_answer and field_answer.get("confidence", 0) > 0.5:  # Lower threshold
            return field_answer["answer"]
        
        # Strategy 2: Pattern-based extraction
        pattern_answer = self._pattern_based_extraction(question, context)
        if pattern_answer:
            return pattern_answer
        
        # Strategy 3: Contextual search
        contextual_answer = self._contextual_search(question, context)
        if contextual_answer:
            return contextual_answer
        
        # Strategy 4: Comprehensive text search
        comprehensive_answer = self._comprehensive_text_search(question, context)
        if comprehensive_answer:
            return comprehensive_answer
        
        return self._intelligent_fallback(question, context)

    def _enhanced_field_matching(self, question: str, context: str) -> Optional[Dict[str, Any]]:
        best_match = None
        best_confidence = 0.0
        question_words = set(question.lower().split())
        for field, info in self.field_patterns.items():
            keyword_score = self._calculate_keyword_similarity(question_words, info["keywords"])
            confidence = keyword_score * (info["priority"] / 10.0)
            if confidence > best_confidence and confidence > info["confidence_threshold"]:
                value = self._extract_field_value_enhanced(field, context, info["patterns"])
                if value:
                    best_match = {"field": field, "value": value, "confidence": confidence, "answer": self._format_field_answer(field, value)}
                    best_confidence = confidence
        return best_match

    def _calculate_keyword_similarity(self, question_words: set, keywords: List[str]) -> float:
        max_score = 0.0
        for keyword in keywords:
            keyword_words = set(keyword.lower().split())
            if keyword_words.issubset(question_words) and len(question_words) > 0:
                score = len(keyword_words) / len(question_words)
                max_score = max(max_score, score)
            else:
                overlap = len(question_words & keyword_words)
                if overlap > 0:
                    score = overlap / max(len(question_words), len(keyword_words))
                    max_score = max(max_score, score)
        return max_score

    def _extract_field_value_enhanced(self, field: str, context: str, patterns: List[str]) -> Optional[str]:
        for pattern in patterns:
            try:
                matches = re.finditer(pattern, context, re.IGNORECASE | re.MULTILINE)
                for match in matches:
                    val = match.group(1).strip()
                    if val and len(val) > 0:
                        if self._validate_extracted_value(field, val):
                            return self._clean_extracted_value(val)
            except Exception:
                continue
        return None

    def _validate_extracted_value(self, field: str, value: str) -> bool:
        if field == "age":
            try:
                m = re.search(r'\d+', value)
                if not m:
                    return False
                age = int(m.group())
                return 0 <= age < 150
            except:
                return False
        elif field == "patient_name":
            # allow letters, spaces, hyphens, apostrophes, periods
            cleaned = re.sub(r"[^A-Za-z\-\.'\s]", "", value).strip()
            parts = [p for p in re.split(r"[\s\-']", cleaned) if p]
            return len(parts) >= 1 and all(len(p) >= 1 for p in parts)
        return True

    def _pattern_based_extraction(self, question: str, context: str) -> Optional[str]:
        question_patterns = {
            "what_is": r"what\s+(?:is|are)\s+(?:the\s+)?(.+)",
            "how_much": r"how\s+(?:much|many)\s+(.+)",
            "when": r"when\s+(?:was|is|did|will)\s+(.+)",
            "where": r"where\s+(?:is|was|will)\s+(.+)",
            "who": r"who\s+(?:is|was|will)\s+(.+)"
        }
        for q_type, pattern in question_patterns.items():
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                target = match.group(1).strip()
                return self._extract_by_question_type(q_type, target, context)
        return None

    def _extract_by_question_type(self, q_type: str, target: str, context: str) -> Optional[str]:
        if q_type == "what_is":
            patterns = [
                rf"{re.escape(target)}\s*[:\-]\s*([^.\n]+)",
                rf"({target}[^.\n]*)",
                rf"([^.\n]*{re.escape(target)}[^.\n]*)"
            ]
            for pattern in patterns:
                match = re.search(pattern, context, re.IGNORECASE)
                if match:
                    return f"Regarding {target}: {match.group(1).strip()}"
        return None

    def _contextual_search(self, question: str, context: str) -> Optional[str]:
        ql = question.lower()
        query_words = [w for w in ql.split() if len(w) > 2]
        
        # Enhanced pattern matching
        field_patterns = [
            r'✅\s*([^:]+):\s*([^\n]+)',
            r'([A-Z][^:]+):\s*([^\n]+)', 
            r'•\s*([^:]+):\s*([^\n]+)',
            r'([^\n]*[A-Za-z]+[^\n]*):\s*([^\n]+)',  # Any text with colon
            r'(\d+\.\s*[^\n]+)',  # Numbered items
        ]
        
        best_matches = []
        for pattern in field_patterns:
            matches = re.findall(pattern, context)
            for match in matches:
                if len(match) == 2:
                    field, value = match
                    match_text = f"{field} {value}".lower()
                else:
                    field, value = "", match[0] if match else ""
                    match_text = value.lower()
                
                # Count word matches
                word_matches = sum(1 for word in query_words if word in match_text)
                if word_matches > 0:
                    if field:
                        best_matches.append((word_matches, f"**{field.strip()}:** {value.strip()}"))
                    else:
                        best_matches.append((word_matches, value.strip()))
        
        if best_matches:
            # Return best match
            best_matches.sort(key=lambda x: x[0], reverse=True)
            return best_matches[0][1]
        
        return None

    def _intelligent_fallback(self, question: str, context: str) -> str:
        available_info = self._analyze_available_information(context)
        suggestions = []
        if "patient" in question.lower():
            if available_info.get("patient_info"):
                suggestions.extend(["Ask about the patient's name, age, or gender", "Ask about admission or discharge dates"])
        if any(word in question.lower() for word in ["medication", "medicine", "drug"]):
            if available_info.get("medications"):
                suggestions.append("Ask 'what medications are prescribed?'")
        if any(word in question.lower() for word in ["diagnosis", "condition", "problem"]):
            if available_info.get("diagnosis"):
                suggestions.append("Ask 'what is the diagnosis?'")
        if suggestions:
            return f"I found information in the document that might help. Try asking:\n• " + "\n• ".join(suggestions[:3])
        else:
            return "I can help you understand the medical document. Try asking about patient information, diagnosis, medications, test results, or discharge instructions."

    def _analyze_available_information(self, context: str) -> Dict[str, bool]:
        info_indicators = {
            "patient_info": ["name", "age", "gender", "patient"],
            "medications": ["medication", "prescription", "drug", "tablet"],
            "diagnosis": ["diagnosis", "condition", "disease"],
            "tests": ["test", "result", "lab", "investigation"],
            "vitals": ["blood pressure", "heart rate", "temperature"],
            "dates": ["admission", "discharge", "date"]
        }
        available = {}
        cl = context.lower()
        for k, inds in info_indicators.items():
            available[k] = any(ind in cl for ind in inds)
        return available

    def _format_field_answer(self, field: str, value: str) -> str:
        field_display_names = {"patient_name": "Patient Name", "age": "Age", "gender": "Gender", "diagnosis": "Diagnosis", "medications": "Medications"}
        display_name = field_display_names.get(field, field.replace('_', ' ').title())
        if field == "age":
            if not re.search(r'year', value, re.IGNORECASE):
                value = value + " years"
        return f"**{display_name}:** {value}"

    def _clean_extracted_value(self, value: str) -> str:
        if not value:
            return value
        value = re.sub(r'\s+', ' ', value.strip())
        value = re.sub(r'[,;:\-]+$', '', value)
        if value:
            value = value[0].upper() + value[1:]
        return value.strip()

    def _extract_question(self, prompt: str) -> str:
        match = re.search(r"Question:\s*(.*?)(?:\n|$)", prompt, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else prompt.strip()

    def _extract_context(self, prompt: str) -> str:
        match = re.search(r"Context\s*:?\s*\n(.*?)(?:\n\nQuestion:|$)", prompt, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        match = re.search(r"Context\s*\n(.*?)(?:\n\nQuestion:|$)", prompt, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else (prompt if len(prompt) < 2000 else prompt[:2000])
    
    def _comprehensive_text_search(self, question: str, context: str) -> Optional[str]:
        """Comprehensive search to find data that other methods miss"""
        ql = question.lower()
        query_words = [w for w in ql.split() if len(w) > 2]
        
        if not query_words:
            return None
        
        # Search all lines in context
        lines = context.split('\n')
        relevant_lines = []
        
        for line in lines:
            if not line.strip():
                continue
            
            line_lower = line.lower()
            # Count word matches in this line
            word_matches = sum(1 for word in query_words if word in line_lower)
            
            # Include line if it has any query words
            if word_matches > 0:
                relevant_lines.append((word_matches, line.strip()))
        
        if relevant_lines:
            # Sort by relevance and return top matches
            relevant_lines.sort(key=lambda x: x[0], reverse=True)
            top_lines = [line[1] for line in relevant_lines[:5]]
            
            # Format response
            if len(top_lines) == 1:
                return top_lines[0]
            else:
                return '\n'.join([f"• {line}" for line in top_lines])
        
        return None

# Helper classes from original (kept same with minor improvements)

class MedicalResponseEnhancer:
    def __init__(self):
        self.medical_patterns = {
            'dosage': r'(\d+(?:\.\d+)?\s*(?:mg|g|ml|units?))',
            'frequency': r'(once|twice|three times|\d+\s*times?)\s*(?:daily|per day|a day)',
            'duration': r'for\s+(\d+\s*(?:days?|weeks?|months?))',
        }

    def enhance_medication_info(self, text: str) -> str:
        enhanced_lines = []
        for line in text.split('\n'):
            if any(word in line.lower() for word in ['tablet', 'mg', 'daily', 'twice']):
                dosage = re.search(self.medical_patterns['dosage'], line, re.IGNORECASE)
                frequency = re.search(self.medical_patterns['frequency'], line, re.IGNORECASE)
                enhanced_line = line
                if dosage and frequency:
                    enhanced_line += f" [{dosage.group(1)} {frequency.group(1)}]"
                enhanced_lines.append(enhanced_line)
            else:
                enhanced_lines.append(line)
        return '\n'.join(enhanced_lines)

class SmartSuggestionGenerator:
    def generate_suggestions(self, query: str, answer: str, entities: List[Dict], context: str) -> List[str]:
        suggestions = []
        ql = query.lower()
        al = (answer or "").lower()
        if 'diagnosis' in ql:
            suggestions.extend(["💊 What medications are prescribed for this condition?", "🏥 What treatment was provided during the hospital stay?", "📋 What are the discharge care instructions?"])
        elif 'medication' in ql:
            suggestions.extend(["⏰ What are the exact dosing schedules?", "⚠️ What side effects should I watch for?", "🍽️ Should these be taken with or without food?"])
        elif 'test' in ql or 'result' in ql:
            suggestions.extend(["📈 Are these results within normal ranges?", "🔍 What do these findings indicate for my health?", "🔄 Will these tests need to be repeated?"])
        else:
            suggestions.extend(["🩺 Can you explain the main diagnosis?", "💊 What medications should I continue at home?", "📋 What are the most important discharge instructions?", "📅 When should I schedule follow-up appointments?"])
        if entities and isinstance(entities, list):
            for entity in entities:
                if entity.get('label') == 'CONDITION':
                    condition = entity.get('text', '')
                    if condition == 'diabetes':
                        suggestions.append("🍯 What should my target blood sugar levels be?")
                    elif condition == 'hypertension':
                        suggestions.append("🩸 How often should I monitor my blood pressure?")
        if any(word in al for word in ['pain', 'symptoms', 'side effects']):
            suggestions.append("🚨 What symptoms require immediate medical attention?")
        unique = list(dict.fromkeys(suggestions))
        return unique[:4]

class MedicalInstructionGenerator:
    def __init__(self, medical_knowledge: Dict):
        self.medical_knowledge = medical_knowledge

    def generate_instructions(self, query: str, answer: str, entities: List[Dict]) -> List[str]:
        instructions = []
        ql = query.lower()
        if 'discharge' in ql:
            instructions.extend(["📅 Schedule follow-up appointments as recommended", "💊 Take all medications exactly as prescribed", "🚨 Contact your healthcare provider if symptoms worsen"])
        elif 'medication' in ql:
            instructions.extend(["💊 Take medications exactly as prescribed", "⏰ Take at the same time each day", "🚨 Contact doctor if you experience side effects"])
        return instructions[:4]

# ---------------------------
# Module-level quick test if run as script
# ---------------------------
if __name__ == "__main__":
    # Quick smoke test (no external LLM API calls)
    handler = OfflineLLMHandler()
    sample_doc = {
        'doc_id': 'sample1',
        'page_content': """Name: Suresh Kumar
Age: 62 years
Gender: Male
Diagnosis: Type 2 Diabetes Mellitus
Discharge Medications:
Metformin 500 mg twice daily
Amlodipine 5 mg once daily
"""
    }
    print("\n--- Running smoke extractive test ---")
    out = handler.extractive_answer("What medications should the patient take?", docs=[sample_doc])
    print("\nANSWER:\n", out['answer'])
    print("\nMEDICAL ENTITIES:\n", out['medical_entities'])
    print("\nSUGGESTIONS:\n", out['suggestions'])
    print("\nCONFIDENCE:\n", out['confidence'])
    print("\nTEMPLATE USED:\n", out['template_used'])
