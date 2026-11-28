import re
from typing import Dict, List, Optional, Any


class OfflineQueryManager:
    def __init__(self, forensic_extractor, llm_handler, rag_pipeline=None):
        self.forensic_extractor = forensic_extractor
        self.llm_handler = llm_handler
        self.rag_pipeline = rag_pipeline
        self.structured_data: Dict[str, Any] = {}
        self.raw_text: str = ""

    def process_document(self, text: str, filename: str = None):
        """Document processing algorithm"""
        print(f"🔄 Processing document: {len(text)} characters")
        self.raw_text = text or ""
        self.structured_data = self._extract_all_data(self.raw_text)
        print(f"✅ Extracted {len(self.structured_data)} sections")

    def _extract_all_data(self, text: str) -> Dict[str, Any]:
        """Comprehensive data extraction algorithm"""
        flattened = self._direct_extraction(text)

        if hasattr(self.forensic_extractor, 'extracted_data') and self.forensic_extractor.extracted_data:
            forensic_data = self.forensic_extractor.extracted_data
            forensic_extracted = self._convert_forensic_to_legacy(forensic_data)

            for key, value in forensic_extracted.items():
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        if subvalue and not flattened.get(subkey):
                            flattened[subkey] = subvalue
                else:
                    if value and not flattened.get(key):
                        flattened[key] = value

        normalized = {k.strip().lower(): v for k, v in flattened.items()}
        return normalized

    def _convert_forensic_to_legacy(self, forensic_data: Dict[str, Any]) -> Dict[str, Any]:
        """Format conversion algorithm"""
        legacy_data: Dict[str, Any] = {}
        patient_info: Dict[str, Any] = {}

        for form in forensic_data.get('forms', []):
            key = (form.get('key') or "").lower()
            value = form.get('value') or ""
            if 'name' in key or 'patient' in key:
                patient_info['patient_name'] = value
            elif 'age' in key:
                patient_info['age'] = value
            elif 'gender' in key or 'sex' in key:
                patient_info['gender'] = value
            elif 'admission' in key:
                patient_info['admission_date'] = value
            elif 'discharge' in key and 'date' in key:
                patient_info['discharge_date'] = value

        legacy_data['patient_information'] = patient_info

        diagnosis_info: Dict[str, Any] = {}
        for block in forensic_data.get('blocks', []):
            if block.get('block_type') == 'heading' and 'diagnosis' in (block.get('text') or "").lower():
                # try to find the following block as diagnosis text (best-effort)
                diagnosis_info['diagnosis'] = block.get('text') or ""
                break

        legacy_data['diagnosis'] = diagnosis_info

        clinical_info = {'summary': (forensic_data.get('full_text') or "")[:500]}
        legacy_data['clinical_summary'] = clinical_info

        return legacy_data

    def _direct_extraction(self, text: str) -> Dict[str, Any]:
        """Pattern-based extraction algorithm"""
        if not text:
            return {}

        data: Dict[str, Any] = {}

        sections_patterns = {
            'patient_name': [
                r"Patient Name\s*[:\-]\s*([A-Za-zÀ-ÖØ-öø-ÿ\-\.'\s]{2,200})",
                r"\bName\s*[:\-]\s*([A-Za-zÀ-ÖØ-öø-ÿ\-\.'\s]{2,200})",
                r"\b(Mr|Mrs|Ms|Dr)\.?\s+([A-Za-zÀ-ÖØ-öø-ÿ\-\.'\s]{2,200})"
            ],
            'age': [
                r"Age\s*[:\-]\s*(\d{1,3})\b",
                r"\b(\d{1,3})\s*years?\s*old\b",
                r"(\d{1,3})-year-old"
            ],
            'gender': [
                r"Age/Gender\s*[:\-]\s*\d+\s*/\s*(Male|Female|M|F)\b",
                r"Gender\s*[:\-]\s*(Male|Female|M|F)\b",
                r"\b(Male|Female|M|F)\b"
            ],
            'patient_id': [
                r"Patient ID\s*[:\-]\s*([A-Za-z0-9\-_/]+)",
                r"Hospital Number\s*[:\-]\s*([A-Za-z0-9\-_/]+)"
            ],
            'admission_date': [
                r"(?:Date of|Admission) Date\s*[:\-]\s*([^\n\r]+)",
                r"Date of Admission\s*[:\-]\s*([^\n\r]+)"
            ],
            'discharge_date': [
                r"(?:Date of|Discharge) Date\s*[:\-]\s*([^\n\r]+)",
                r"Date of Discharge\s*[:\-]\s*([^\n\r]+)"
            ],
            'doctor': [
                r"Consultant Doctor\s*[:\-]\s*([^\n\r]+)",
                r"Attending Physician\s*[:\-]\s*([^\n\r]+)",
                r"Doctor\s*[:\-]\s*([^\n\r,]+)"
            ],
            'department': [
                r"Department\s*[:\-]\s*([^\n\r]+)"
            ],
            'ward_room': [
                r"Ward/Room No\s*[:\-]\s*([^\n\r]+)",
                r"Room\s*[:\-]\s*([^\n\r]+)"
            ]
        }

        for field, patterns in sections_patterns.items():
            for pattern in patterns:
                m = re.search(pattern, text, re.IGNORECASE)
                if m:
                    groups = [g for g in m.groups() if g is not None]
                    value = groups[-1].strip() if groups else m.group(1).strip()
                    if value and len(value) > 0:
                        data[field] = value
                        break

        complete_sections = {
            'chief_complaints': [
                r"CHIEF COMPLAINTS?\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"Chief Complaint\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'history': [
                r"HISTORY OF PRESENT ILLNESS\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"Present History\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"History\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'past_medical_history': [
                r"PAST MEDICAL HISTORY\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'general_examination': [
                r"GENERAL EXAMINATION\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'systemic_examination': [
                r"SYSTEMIC EXAMINATION\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'temperature': [
                r"Temperature\s*[:\-]\s*([\d\.]+\s*°?\s*[CF]?)"
            ],
            'investigations': [
                r"INVESTIGATIONS?\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"(?m)^\s*INVESTIGATIONS?\s*(?:[:\-])?\s*\n([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}(?::|\n)|\Z)"
            ],
            'diagnosis': [
                r"(?:PRIMARY\s+)?DIAGNOSIS\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"Diagnosis\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"(?m)^\s*(?:PRIMARY\s+)?DIAGNOSIS\s*(?:[:\-])?\s*\n([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}(?::|\n)|\Z)"
            ],
            'treatment': [
                r"TREATMENT GIVEN\s*(?:DURING HOSPITAL STAY)?\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"Treatment\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'condition_at_discharge': [
                r"CONDITION AT DISCHARGE\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'medications': [
                r"MEDICATIONS ON DISCHARGE\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"DISCHARGE MEDICATIONS?\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'discharge_advice': [
                r"FOLLOW-UP ADVICE\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"DISCHARGE ADVICE\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"DISCHARGE INSTRUCTIONS\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'discharge_instructions': [
                r"DISCHARGE INSTRUCTIONS\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"POST-DISCHARGE INSTRUCTIONS\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'follow_up_advice': [
                r"FOLLOW-UP ADVICE\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)",
                r"FOLLOW UP\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'clinical_summary': [
                r"CLINICAL SUMMARY\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ],
            'doctors_remarks': [
                r"DOCTOR(?:'S)? REMARKS\s*[:\-]\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)"
            ]
        }

        for section, patterns in complete_sections.items():
            for pattern in patterns:
                m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                if m:
                    content = m.group(1).strip()
                    content = re.sub(r'\n\s*\n\s*\n+', '\n\n', content)
                    content = re.sub(r'^\s*:?\s*', '', content)
                    content = re.sub(r'\s+$', '', content)
                    content = re.sub(r'\n(\d+\.)', r'\n\1 ', content)
                    content = re.sub(r'\n([•-])', r'\n\1 ', content)
                    if content and len(content) > 3:
                        data[section] = content[:20000] if len(content) > 20000 else content
                        break

        additional_sections = re.findall(
            r'^([A-Z][A-Z0-9 \/\-]{2,})\s*:?\s*([\s\S]*?)(?=\n\s*[A-Z][A-Z\s]{4,}:|\Z)',
            text, re.MULTILINE
        )
        for section_name, content in additional_sections:
            section_key = section_name.lower().strip().replace(' ', '_').replace('/', '_').replace('-', '_')
            if section_key not in data and content.strip() and len(content.strip()) > 10:
                formatted_content = content.strip()
                formatted_content = re.sub(r'\n\s*\n\s*\n+', '\n\n', formatted_content)
                formatted_content = re.sub(r'\n(\d+\.)', r'\n\1 ', formatted_content)
                formatted_content = re.sub(r'\n([•-])', r'\n\1 ', formatted_content)
                data[section_key] = formatted_content[:20000] if len(formatted_content) > 20000 else formatted_content

        return data

    def handle_query(self, query: str) -> Dict:
        """Query processing algorithm"""
        try:
            query_lower = (query or "").lower().strip()

            if "name" in query_lower:
                patient_name = self.structured_data.get("patient_name", "")
                if not patient_name:
                    patient_name = "No patient name found in the document"
                return self._format_response(patient_name, "get_patient_name")

            if "age" in query_lower and "range" not in query_lower:
                age = self.structured_data.get("age", "")
                if not age:
                    age = "No age information found in the document"
                return self._format_response(age, "get_patient_age")

            if "gender" in query_lower or "sex" in query_lower:
                gender = self.structured_data.get("gender", "")
                if not gender:
                    gender = "No gender information found in the document"
                return self._format_response(gender, "get_patient_gender")

            if "diagnosis" in query_lower:
                diagnosis = self.structured_data.get("diagnosis", "")
                if not diagnosis:
                    diagnosis = "No diagnosis information found in the document"
                return self._format_response(diagnosis, "get_diagnosis")

            if "medication" in query_lower or "medicine" in query_lower:
                medications = self.structured_data.get("medications", "")
                if not medications:
                    medications = "No medication information found in the document"
                return self._format_response(medications, "get_medications")

            if "instruction" in query_lower or ("discharge" in query_lower and "advice" in query_lower):
                advice = self.structured_data.get("discharge_advice", "") or self.structured_data.get("discharge_instructions", "")
                if not advice:
                    for key in ['follow_up_advice', 'instructions', 'advice']:
                        if self.structured_data.get(key):
                            advice = self.structured_data[key]
                            break
                if not advice:
                    advice = "No discharge instructions found in the document"
                return self._format_response(advice, "get_discharge_info")

            if "summary" in query_lower:
                summary_content = self.structured_data.get("clinical_summary", "")
                if not summary_content:
                    summary_content = "No clinical summary found in the document"
                return self._format_response(summary_content, "get_summary")

            if "chief" in query_lower and "complaint" in query_lower:
                complaints = self.structured_data.get("chief_complaints", "")
                if not complaints:
                    complaints = "No chief complaints found in the document"
                return self._format_response(complaints, "get_chief_complaints")

            if "history" in query_lower:
                history = self.structured_data.get("history", "")
                if not history:
                    history = "No history information found in the document"
                return self._format_response(history, "get_history")

            if "temperature" in query_lower:
                temp = self.structured_data.get("temperature", "")
                if not temp:
                    temp = "No temperature information found in the document"
                return self._format_response(temp, "get_temperature")

            if "investigation" in query_lower or "test" in query_lower:
                investigations = self.structured_data.get("investigations", "")
                if not investigations:
                    investigations = "No investigation results found in the document"
                return self._format_response(investigations, "get_investigations")

            if "treatment" in query_lower:
                treatment = self.structured_data.get("treatment", "")
                if not treatment:
                    treatment = "No treatment information found in the document"
                return self._format_response(treatment, "get_treatment")

            if "doctor" in query_lower or "consultant" in query_lower:
                doctor = self.structured_data.get("doctor", "")
                if not doctor:
                    doctor = "No doctor information found in the document"
                return self._format_response(doctor, "get_doctor")

            exact_answer = self._smart_search(query_lower)
            if exact_answer:
                return exact_answer

            search_results = []
            query_words = [word for word in query_lower.split() if len(word) > 2]

            for key, value in self.structured_data.items():
                if value and isinstance(value, str):
                    value_lower = value.lower()
                    if "instruction" in query_lower and "disclaimer" in key.lower():
                        continue
                    matches = sum(1 for word in query_words if word in value_lower)
                    if matches > 0:
                        search_results.append((key, value, matches))

            if search_results:
                search_results.sort(key=lambda x: x[2], reverse=True)
                best_match = search_results[0]
                section_name = best_match[0].replace('_', ' ').title()
                content = best_match[1]

                relevant_content = self._extract_relevant_content(query_lower, content)
                formatted_content = self._format_clean_answer(relevant_content)

                answer = f"📋 **{self._get_answer_title(query_lower)}**\n\n{formatted_content}\n\n✨ Hope this helps! Feel free to ask more questions."

                return {
                    "answer": answer,
                    "category": "search_result",
                    "confidence": 0.9,
                    "suggestions": self._generate_suggestions("search_result"),
                    "medical_instructions": [],
                    "safety_alerts": [],
                    "entities": [],
                    "extracted_data": self.structured_data,
                    "section_found": section_name,
                    "section_key": best_match[0]
                }

            available_info = [k.replace('_', ' ') for k, v in self.structured_data.items() if v]
            if available_info:
                clickable_sections = []
                section_buttons = []
                keys = list(self.structured_data.keys())
                for i, info in enumerate(available_info[:12]):
                    section_key = keys[i] if i < len(keys) else info.replace(' ', '_').lower()
                    clickable_sections.append(f"• **{info.title()}**")
                    section_buttons.append({"key": section_key, "name": info.title()})

                more_count = len(available_info) - 12
                sections_text = "\n".join(clickable_sections)

                if more_count > 0:
                    response = f"📄 **Available Sections (Click to view):**\n\n{sections_text}\n\n*...and {more_count} more sections*\n\n💡 Click any section above to view its content!"
                else:
                    response = f"📄 **Available Sections (Click to view):**\n\n{sections_text}\n\n💡 Click any section above to view its content!"

                formatted_response = self._format_response(response, "section_list")
                formatted_response["section_buttons"] = section_buttons
                formatted_response["show_sections"] = True
                return formatted_response

            else:
                response = "Please upload a document first, then I can answer questions about it."
                return self._format_response(response, "general_query")

        except Exception as e:
            print(f"❌ Query error: {e}")
            return {
                "answer": f"Error processing query: {str(e)}",
                "category": "error",
                "confidence": 0.0,
                "suggestions": []
            }

    def _format_response(self, content: str, intent: str) -> Dict:
        """Response formatting algorithm"""

        if intent == "get_patient_name":
            if "not found" in content.lower():
                answer = f"❌ **Patient Name**\n\n{content}\n\n💡 Try asking about other information available in the document."
            else:
                answer = f"👤 **Patient Name**\n\n{content}\n\n📝 This is the patient's full name.\n\n❓ Feel free to ask if you have any other questions!"

        elif intent == "get_patient_age":
            if "not found" in content.lower():
                answer = f"❌ **Patient Age**\n\n{content}"
            else:
                age_text = content if "year" in content.lower() else f"{content} years"
                answer = f"🎂 **Patient Age**\n\n{age_text}\n\n📝 This is the patient's current age.\n\n❓ Feel free to ask if you have any other questions!"

        elif intent == "get_patient_gender":
            if "not found" in content.lower():
                answer = f"❌ **Patient Gender**\n\n{content}"
            else:
                emoji = "♀️" if "female" in content.lower() else "♂️"
                answer = f"{emoji} **Patient Gender**\n\n{content}\n\n📝 This is the patient's gender.\n\n❓ Feel free to ask if you have any other questions!"

        elif intent == "get_diagnosis":
            if "not found" in content.lower():
                answer = f"❌ **Diagnosis**\n\n{content}"
            else:
                lines = content.split('\n')
                formatted_lines = []
                for line in lines:
                    line = line.strip()
                    if line:
                        if line[0].isdigit() or any(word in line.lower() for word in ['fever', 'hypertension', 'diabetes']):
                            formatted_lines.append(f"🩺 {line}")
                        else:
                            formatted_lines.append(line)
                formatted_content = '\n'.join(formatted_lines) if formatted_lines else f"🩺 {content}"
                answer = f"🩺 **Medical Conditions**\n\n{formatted_content}\n\n📚 This shows the patient's diagnosed conditions.\n\n❓ Feel free to ask if you have any other questions!"

        elif intent == "get_medications":
            if "not found" in content.lower():
                answer = f"❌ **Medications**\n\n{content}"
            else:
                lines = content.split('\n')
                formatted_lines = []
                for line in lines:
                    line = line.strip()
                    if line:
                        if line[0].isdigit() or 'mg' in line.lower():
                            formatted_lines.append(f"💊 {line}")
                        else:
                            formatted_lines.append(line)
                formatted_content = '\n'.join(formatted_lines)
                answer = f"💊 **Your Medications**\n\n{formatted_content}\n\n✅ Take these exactly as prescribed. Contact your doctor if you have concerns!\n\n❓ Feel free to ask if you have any other questions!"

        elif intent == "get_chief_complaints":
            if "not found" in content.lower():
                answer = f"❌ **Chief Complaints**\n\n{content}"
            else:
                answer = f"🤒 **Chief Complaints**\n\n{content}\n\n📝 These are the main symptoms the patient presented with."

        elif intent == "get_history":
            if "not found" in content.lower():
                answer = f"❌ **Medical History**\n\n{content}"
            else:
                answer = f"📋 **Medical History**\n\n{content}\n\n📝 This describes the patient's condition and symptoms."

        elif intent == "get_temperature":
            if "not found" in content.lower():
                answer = f"❌ **Temperature**\n\n{content}"
            else:
                answer = f"🌡️ **Temperature**\n\n{content}\n\n📝 This is the patient's body temperature reading."

        elif intent == "get_investigations":
            if "not found" in content.lower():
                answer = f"❌ **Investigations**\n\n{content}"
            else:
                answer = f"🔬 **Investigation Results**\n\n{content}\n\n📊 These are the test results and findings."

        elif intent == "get_treatment":
            if "not found" in content.lower():
                answer = f"❌ **Treatment**\n\n{content}"
            else:
                answer = f"🏥 **Treatment Given**\n\n{content}\n\n💊 This shows the treatment provided during hospital stay."

        elif intent == "get_doctor":
            if "not found" in content.lower():
                answer = f"❌ **Doctor Information**\n\n{content}"
            else:
                answer = f"👨⚕️ **Consulting Doctor**\n\n{content}\n\n🩺 This is the doctor who treated the patient."

        elif intent == "get_discharge_info":
            if "not found" in content.lower():
                answer = f"❌ **Discharge Instructions**\n\n{content}"
            else:
                answer = f"📋 **Discharge Instructions**\n\n{content}\n\n📝 Please follow these instructions carefully for your recovery."

        elif intent == "get_summary":
            if "not found" in content.lower():
                answer = f"❌ **Clinical Summary**\n\n{content}"
            else:
                answer = f"📝 **Clinical Summary**\n\n{content}\n\n📊 This summarizes the patient's condition and treatment."

        elif intent == "search_result":
            answer = content

        elif intent == "section_list":
            answer = content

        else:
            answer = f"📝 **Medical Information**\n\n{content}\n\n😊 Hope this helps! Feel free to ask more questions."

        suggestions = self._generate_suggestions(intent)

        # Confidence tuning: reduce when content indicates not found
        conf = 0.95
        try:
            if isinstance(content, str) and "not found" in content.lower():
                conf = 0.4
        except Exception:
            pass

        return {
            "answer": answer,
            "category": intent,
            "confidence": conf,
            "suggestions": suggestions,
            "medical_instructions": [],
            "safety_alerts": [],
            "entities": [],
            "extracted_data": self.structured_data
        }

    def _generate_suggestions(self, intent: str) -> List[str]:
        """Suggestion generation algorithm"""
        suggestions = []

        suggestion_map = {
            'patient_name': "👤 What is the patient's name?",
            'age': "🎂 What is the patient's age?",
            'gender': "⚧ What is the patient's gender?",
            'diagnosis': "🩺 What is the diagnosis?",
            'medications': "💊 What medications were prescribed?",
            'chief_complaints': "🤒 What were the chief complaints?",
            'history': "📋 What is the medical history?",
            'past_medical_history': "📋 What is the past medical history?",
            'temperature': "🌡️ What was the temperature?",
            'general_examination': "🔍 What were the examination findings?",
            'systemic_examination': "🔬 What were the systemic examination results?",
            'investigations': "🔬 What were the investigation results?",
            'treatment': "🏥 What treatment was given?",
            'discharge_advice': "📋 What are the discharge instructions?",
            'discharge_instructions': "📋 What are the discharge instructions?",
            'follow_up_advice': "📋 What are the follow-up instructions?",
            'condition_at_discharge': "✅ What was the condition at discharge?",
            'doctors_remarks': "💬 What are the doctor's remarks?",
            'doctor': "👨⚕️ Who is the treating doctor?",
            'admission_date': "📅 When was the patient admitted?",
            'discharge_date': "📅 When was the patient discharged?"
        }

        for key, suggestion in suggestion_map.items():
            if self.structured_data.get(key) and len(suggestions) < 6:
                suggestions.append(suggestion)

        return suggestions[:6] if suggestions else [
            "📄 Please upload a medical document first",
            "💡 Try asking about patient information",
            "🔍 Check what information is available"
        ]

    def _format_section_content(self, content: str) -> str:
        """Content formatting algorithm"""
        if not content:
            return content

        formatted = content.strip()
        formatted = re.sub(r'\n\s*\n\s*\n+', '\n\n', formatted)
        formatted = re.sub(r'(\n\s*)(\d+\.)\s*', r'\n\2 ', formatted)
        formatted = re.sub(r'(\n\s*)([•-])\s*', r'\n\2 ', formatted)

        formatted = re.sub(r'(?m)^\s*(\d+\.)\s*(.*?(?:mg|tablet|capsule|daily|twice).*)', r'\1 💊 \2', formatted, flags=re.IGNORECASE)
        formatted = re.sub(r'(?m)^\s*(\d+\.)\s*(.*?(?:follow|visit|appointment).*)', r'\1 📅 \2', formatted, flags=re.IGNORECASE)
        formatted = re.sub(r'(?m)^\s*(\d+\.)\s*(.*?(?:diet|food|eat).*)', r'\1 🍽️ \2', formatted, flags=re.IGNORECASE)
        formatted = re.sub(r'(?m)^\s*(\d+\.)\s*(.*?(?:exercise|walk|activity).*)', r'\1 🚶 \2', formatted, flags=re.IGNORECASE)

        return formatted

    def _smart_search(self, query: str) -> Optional[Dict]:
        """Smart search algorithm"""
        if "hospital" in query:
            for key, value in self.structured_data.items():
                if isinstance(value, str) and any(word in value.lower() for word in ['hospital', 'medical center', 'clinic']):
                    hospital_match = re.search(r'([A-Za-z0-9 \-\']+(?:Hospital|Medical Center|Clinic))', value, re.IGNORECASE)
                    if hospital_match:
                        hospital_name = hospital_match.group(1).strip()
                        return {
                            "answer": f"🏥 **Hospital Name**\n\n{hospital_name}\n\n📍 This is where the patient received medical care.",
                            "category": "hospital_info",
                            "confidence": 0.95,
                            "suggestions": self._generate_suggestions("hospital_info"),
                            "medical_instructions": [],
                            "safety_alerts": [],
                            "entities": [],
                            "extracted_data": self.structured_data
                        }

        if "discharge" in query and "date" in query:
            for key in ['discharge_date', 'date_of_discharge', 'date of discharge']:
                if self.structured_data.get(key):
                    discharge_date = self.structured_data.get(key)
                    return {
                        "answer": f"📅 **Discharge Date**\n\n{discharge_date}\n\n🏠 This is when the patient was discharged from the hospital.",
                        "category": "discharge_date",
                        "confidence": 0.95,
                        "suggestions": self._generate_suggestions("discharge_date"),
                        "medical_instructions": [],
                        "safety_alerts": [],
                        "entities": [],
                        "extracted_data": self.structured_data
                    }
            for key, value in self.structured_data.items():
                if isinstance(value, str):
                    date_match = re.search(r'(?:Date of Discharge|Discharge Date)\s*[:\-]\s*([^\n\r]+)', value, re.IGNORECASE)
                    if date_match:
                        discharge_date = date_match.group(1).strip()
                        return {
                            "answer": f"📅 **Discharge Date**\n\n{discharge_date}\n\n🏠 This is when the patient was discharged from the hospital.",
                            "category": "discharge_date",
                            "confidence": 0.95,
                            "suggestions": self._generate_suggestions("discharge_date"),
                            "medical_instructions": [],
                            "safety_alerts": [],
                            "entities": [],
                            "extracted_data": self.structured_data
                        }

        return None

    def _extract_relevant_content(self, query: str, content: str) -> str:
        """Content relevance extraction algorithm"""
        if not content:
            return ""
        lines = content.split('\n')
        relevant_lines = []
        query_words = [w for w in query.split() if len(w) > 2]
        for line in lines:
            line_clean = line.strip()
            if not line_clean:
                continue
            if any(word in line_clean.lower() for word in query_words):
                clean = re.sub(r'&amp;|&#38;', '&', line_clean)
                clean = re.sub(r'&#39;|&apos;', "'", clean)
                if not self._is_incomplete_sentence(clean):
                    relevant_lines.append(clean)
        return '\n'.join(relevant_lines[:8])

    def _format_clean_answer(self, content: str) -> str:
        """Answer formatting algorithm"""
        if not content:
            return "Information not found in the document."

        lines = [ln.strip() for ln in content.split('\n') if ln.strip()]
        formatted_lines = []
        for line in lines:
            if line.startswith(('1.', '2.', '3.', '4.', '5.')):
                formatted_lines.append(f"• {line.split('.', 1)[1].strip()}")
            elif not line.startswith('•'):
                formatted_lines.append(f"• {line}")
            else:
                formatted_lines.append(line)
        return '\n'.join(formatted_lines)

    def _is_incomplete_sentence(self, sentence: str) -> bool:
        """Sentence completeness algorithm"""
        s = sentence.strip()
        incomplete_endings = [
            'for any', 'based on', 'at the time of', 'in case of', 'please contact',
            'this discharge', 'the patient', 'condition at', 'issued based'
        ]
        for ending in incomplete_endings:
            if s.lower().endswith(ending):
                return True
        if len(s) < 12:
            return True
        return False

    def _get_answer_title(self, query: str) -> str:
        """Title generation algorithm"""
        if "hospital" in query:
            return "Hospital Information"
        if "discharge" in query and "date" in query:
            return "Discharge Date"
        if "investigation" in query or "test" in query:
            return "Investigation Results"
        if "treatment" in query:
            return "Treatment Information"
        if "medication" in query:
            return "Medications"
        return "Medical Information"

    def get_mcp_response(self, query: str) -> str:
        """MCP QueryHandler algorithm"""
        if hasattr(self.forensic_extractor, 'answer_query'):
            try:
                return self.forensic_extractor.answer_query(query)
            except Exception as e:
                return f"MCP QueryHandler error: {e}"
        return "MCP QueryHandler not available"
