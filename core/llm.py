"""
LLM Module
Interfaces with Ollama, Gemini, OpenAI, or Template-based fallback for answer generation.
Configurable via LLM_PROVIDER environment variable.
"""

import os
import sys
import re
import json
import logging
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_GENERATE_URL,
    OLLAMA_TIMEOUT, GEMINI_API_KEY, GEMINI_MODEL, OPENAI_API_KEY, OPENAI_MODEL,
    SYSTEM_PROMPT, ANSWER_PROMPT_TEMPLATE
)

logger = logging.getLogger(__name__)


class LLMManager:
    """
    Manages LLM interaction via Ollama, Gemini, OpenAI, or template fallback.
    Provider selected via LLM_PROVIDER environment variable.
    """

    def __init__(self):
        self.provider = LLM_PROVIDER.lower()
        self.ollama_available = False
        self.gemini_available = False
        self.openai_available = False

        if self.provider == "ollama":
            self.ollama_available = self._check_ollama()
        elif self.provider == "gemini":
            self.gemini_available = self._check_gemini()
        elif self.provider == "openai":
            self.openai_available = self._check_openai()
        else:
            logger.info(f"Using template fallback LLM provider (LLM_PROVIDER='{self.provider}')")

    def _check_ollama(self) -> bool:
        """Check if Ollama is running and accessible."""
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                has_model = any(OLLAMA_MODEL in name for name in model_names)
                if has_model:
                    logger.info(f"Ollama is running with model '{OLLAMA_MODEL}'")
                    return True
                else:
                    logger.warning(f"Ollama running but '{OLLAMA_MODEL}' not found. Available: {model_names}")
                    return False
            return False
        except (requests.ConnectionError, requests.Timeout):
            logger.warning("Ollama is not running. Falling back to template response.")
            return False

    def _check_gemini(self) -> bool:
        """Check if Gemini API key is configured."""
        if not GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY is not set. Falling back to template response.")
            return False
        logger.info(f"Gemini LLM configured with model '{GEMINI_MODEL}'")
        return True

    def _check_openai(self) -> bool:
        """Check if OpenAI API key is configured."""
        if not OPENAI_API_KEY:
            logger.warning("OPENAI_API_KEY is not set. Falling back to template response.")
            return False
        logger.info(f"OpenAI LLM configured with model '{OPENAI_MODEL}'")
        return True

    def generate(self, context: str, question: str, intent: str = None) -> dict:
        """Generate an answer using configured LLM provider or fallback template."""
        if self.provider == "ollama" and self.ollama_available:
            return self._generate_with_ollama(context, question, intent=intent)
        elif self.provider == "gemini" and self.gemini_available:
            return self._generate_with_gemini(context, question, intent=intent)
        elif self.provider == "openai" and self.openai_available:
            return self._generate_with_openai(context, question, intent=intent)
        else:
            return self._generate_fallback(context, question, intent=intent)

    def _generate_with_ollama(self, context: str, question: str, intent: str = None) -> dict:
        """Generate answer using Ollama API."""
        prompt = ANSWER_PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 1024,
            }
        }

        try:
            response = requests.post(
                OLLAMA_GENERATE_URL,
                json=payload,
                timeout=OLLAMA_TIMEOUT
            )

            if response.status_code == 200:
                result = response.json()
                answer = result.get("response", "").strip()

                if answer:
                    return {
                        "answer": answer,
                        "model_used": f"ollama-{OLLAMA_MODEL}",
                        "generation_success": True,
                    }

            logger.warning(f"Ollama returned status {response.status_code}")
            return self._generate_fallback(context, question, intent=intent)

        except (requests.ConnectionError, requests.Timeout) as e:
            logger.warning(f"Ollama request failed: {e}")
            self.ollama_available = False
            return self._generate_fallback(context, question, intent=intent)

    def _generate_with_gemini(self, context: str, question: str, intent: str = None) -> dict:
        """Generate answer using Gemini REST API."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        user_prompt = ANSWER_PROMPT_TEMPLATE.format(context=context, question=question)
        
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1024}
        }

        try:
            response = requests.post(url, json=payload, timeout=30)
            if response.status_code == 200:
                data = response.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        answer = parts[0]["text"].strip()
                        return {
                            "answer": answer,
                            "model_used": f"gemini-{GEMINI_MODEL}",
                            "generation_success": True,
                        }
            logger.warning(f"Gemini API error ({response.status_code}): {response.text}")
            return self._generate_fallback(context, question, intent=intent)
        except Exception as e:
            logger.error(f"Gemini generation error: {e}")
            return self._generate_fallback(context, question, intent=intent)

    def _generate_with_openai(self, context: str, question: str, intent: str = None) -> dict:
        """Generate answer using OpenAI Chat Completion API."""
        url = "https://api.openai.com/v1/chat/completions"
        user_prompt = ANSWER_PROMPT_TEMPLATE.format(context=context, question=question)
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 1024
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=30)
            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices", [])
                if choices:
                    answer = choices[0].get("message", {}).get("content", "").strip()
                    if answer:
                        return {
                            "answer": answer,
                            "model_used": f"openai-{OPENAI_MODEL}",
                            "generation_success": True,
                        }
            logger.warning(f"OpenAI API error ({response.status_code}): {response.text}")
            return self._generate_fallback(context, question, intent=intent)
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            return self._generate_fallback(context, question, intent=intent)

    def _generate_fallback(self, context: str, question: str, intent: str = None) -> dict:
        """
        Template-based fallback response when external LLM is not available or disabled.
        Formats the retrieved context into a structured answer.
        """
        if not context or "No relevant information" in context:
            answer = "No reliable information for this query was found in the indexed documents."
        else:
            answer = self._format_context_as_answer(context, question, intent=intent)

        return {
            "answer": answer,
            "model_used": "template-fallback",
            "generation_success": True,
        }

    def _format_context_as_answer(self, context: str, question: str, intent: str = None) -> str:
        """Format retrieved context into a readable answer by extracting relevant sections."""
        question_lower = question.lower()

        # Determine user intent
        if intent:
            intent_eligibility = intent == "eligibility"
            intent_benefits = intent == "benefits"
            intent_apply = intent == "application"
            intent_documents = intent == "documents"
            intent_ministry = intent == "ministry"
            intent_launched_year = intent == "launched_year"
            intent_official_website = intent == "official_website"
            intent_category = intent == "category"
            intent_state_coverage = intent in ["state", "state_coverage"]
            intent_risks = intent == "risks"
            intent_premium = intent == "premium"
            intent_claims = intent == "claims"
            intent_list = intent == "recommendation"
        else:
            intent_eligibility = any(w in question_lower for w in ["eligible", "eligibility", "qualify", "patra"])
            intent_benefits = any(w in question_lower for w in ["benefit", "amount", "money", "labh", "assistance", "subsidy", "subsidies", "incentive", "rs", "rupee"])
            intent_apply = any(w in question_lower for w in ["apply", "register", "application", "aavedan", "how to", "procedure", "process"])
            intent_documents = any(w in question_lower for w in ["document", "documents", "paper", "papers", "aadhaar", "required"])
            intent_risks = any(w in question_lower for w in ["risk", "risks", "cover", "covered", "coverage", "loss", "losses", "calamities", "disaster", "disasters", "damage", "damages"])
            intent_premium = any(w in question_lower for w in ["premium", "premiums", "rate", "rates", "cost", "fee", "fees"])
            intent_claims = any(w in question_lower for w in ["claim", "claims", "assess", "assessment", "drone", "drones", "technology", "satellite", "settle", "settlement"])
            intent_ministry = any(w in question_lower for w in ["ministry", "managed by", "administered by", "department", "who runs", "which ministry"])
            intent_launched_year = any(w in question_lower for w in ["launched", "started", "launch date", "start date", "when did", "when was", "year of launch", "launched year"])
            intent_official_website = any(w in question_lower for w in ["website", "portal", "url", "link", "official website", "online portal"])
            intent_category = any(w in question_lower for w in ["category", "sector", "class", "vibhag"])
            intent_state_coverage = any(w in question_lower for w in ["state", "coverage", "region"])
            
            # List/Recommendation intent detection
            intent_list = any(w in question_lower for w in [
                "applicable for", "applicable to", "available for", "available to",
                "scheme for", "schemes for", "recommend", "suggest", "list of", "list ",
                "what are the schemes", "which schemes", "show schemes", "pension for",
                "related scheme", "related schemes", "for women", "for farmer", "for farmers",
                "for student", "for students", "for child", "for children", "for senior"
            ])

        sections = context.split("[Source")
        if len(sections) <= 1:
            return context

        # Handle list/recommendation formatting
        if intent_list:
            # Group retrieved chunks by scheme name in the order they appear in context
            schemes_data = {}
            scheme_order = []
            for section in sections[1:]:
                if "]" in section:
                    header_end = section.index("]")
                    content = section[header_end + 1:].strip()
                    if content.startswith(":"):
                        content = content[1:].strip()

                    scheme_name = "Scheme"
                    if "(" in section and ")" in section:
                        start = section.index("(") + 1
                        end = section.index(")")
                        scheme_name = section[start:end]

                    if scheme_name not in schemes_data:
                        schemes_data[scheme_name] = []
                        scheme_order.append(scheme_name)
                    schemes_data[scheme_name].append(content)

            # Filter and construct list rows
            table_rows = []
            for scheme_name in scheme_order:
                # Combine content parts and strip scheme prefix from each part
                cleaned_contents = []
                for content in schemes_data[scheme_name]:
                    prefix = f"({scheme_name}):"
                    if content.startswith(prefix):
                        content = content[len(prefix):].strip()
                    elif content.startswith(f"({scheme_name})"):
                        content = content[len(f"({scheme_name})"):].strip()
                    while content.startswith(".") or content.startswith(":") or content.startswith(" "):
                        content = content[1:].strip()
                    if content:
                        cleaned_contents.append(content)
                        
                combined_content = " ".join(cleaned_contents)
                
                # Check demographic eligibility to filter out noise
                if not self._is_scheme_demographic_match(scheme_name, combined_content, question_lower):
                    continue
                    
                # Try to extract the Description or Objectives
                desc = self._extract_section_content(combined_content, "Description")
                if not desc:
                    desc = self._extract_section_content(combined_content, "Objectives")
                if not desc:
                    desc = cleaned_contents[0] if cleaned_contents else ""
                    
                # Clean up description and take the first sentence
                one_line_desc = self._get_first_sentence(desc)
                if not one_line_desc:
                    one_line_desc = "No detailed description available."
                    
                # Clean description of any pipes to prevent breaking markdown table
                one_line_desc = one_line_desc.replace("|", "\\|")
                scheme_name_clean = scheme_name.replace("|", "\\|")
                
                table_rows.append(f"| **{scheme_name_clean}** | {one_line_desc} |")
                
            if table_rows:
                # Limit to top 12 unique schemes to prevent overly long tables
                max_display_rows = 12
                displayed_rows = table_rows[:max_display_rows]
                
                # Format demographic label for title
                demographic_label = "relevant"
                if any(w in question_lower for w in ["women", "female", "girl", "widow"]):
                    demographic_label = "women-centric"
                elif any(w in question_lower for w in ["farmer", "krishi", "agriculture"]):
                    demographic_label = "farmer and agriculture-related"
                elif any(w in question_lower for w in ["student", "education"]):
                    demographic_label = "student and education-centric"
                elif "pension" in question_lower:
                    demographic_label = "pension and senior citizen"
                    
                formatted_response = [
                    f"Based on the available information, here are the {demographic_label} schemes available in the dataset:\n",
                    "| Scheme | Purpose / Description |",
                    "| :--- | :--- |"
                ]
                formatted_response.extend(displayed_rows)
                
                if len(table_rows) > max_display_rows:
                    formatted_response.append(f"\n*Showing the top {max_display_rows} most relevant schemes out of {len(table_rows)} matches.*")
                    
                return "\n".join(formatted_response)

        # Group and parse all chunks by scheme name to prevent duplication
        parsed_schemes = {}
        
        for section in sections[1:]:
            if "]" not in section:
                continue
            header_end = section.index("]")
            chunk_text = section[header_end + 1:].strip()
            if chunk_text.startswith(":"):
                chunk_text = chunk_text[1:].strip()
                
            # Extract scheme name from parenthetical in [Source X] (Scheme Name):
            scheme_name = "Scheme"
            if "(" in section and ")" in section:
                start = section.index("(") + 1
                end = section.index(")")
                scheme_name = section[start:end].strip()
                
                # Strip the parenthesized scheme name prefix from chunk_text
                prefix = f"({scheme_name}):"
                if chunk_text.startswith(prefix):
                    chunk_text = chunk_text[len(prefix):].strip()
                while chunk_text.startswith(".") or chunk_text.startswith(":") or chunk_text.startswith(" "):
                    chunk_text = chunk_text[1:].strip()
                
            norm_name = scheme_name.strip('"').strip("'").strip()
            # Normalize common variants
            canonical_name = norm_name
            if "kisan samman निधि" in norm_name.lower() or "kisan samman nidhi" in norm_name.lower():
                canonical_name = "Pradhan Mantri Kisan Samman Nidhi"
            elif "crop insurance" in norm_name.lower() or "fasal bima" in norm_name.lower():
                canonical_name = "Pradhan Mantri Fasal Bima Yojana (PMFBY)"
            elif "kalyan anna" in norm_name.lower():
                canonical_name = "PM Garib Kalyan Anna Yojana (PMGKAY)"
                
            if canonical_name not in parsed_schemes:
                parsed_schemes[canonical_name] = {}
                
            # Parse chunks to sections
            chunk_sections = self._parse_chunk_to_sections(chunk_text)
            if chunk_sections:
                for header, contents in chunk_sections.items():
                    if header not in parsed_schemes[canonical_name]:
                        parsed_schemes[canonical_name][header] = []
                    for val in contents:
                        if val not in parsed_schemes[canonical_name][header]:
                            parsed_schemes[canonical_name][header].append(val)
            else:
                # Fallback: keep clean text under Description
                cleaned = re.sub(r"^(Scheme Name|Ministry|Category|State|Official Website|Application|Eligibility|Documents)[^\n]*\n", "", chunk_text, flags=re.IGNORECASE)
                cleaned = cleaned.strip()
                if cleaned:
                    if "Description" not in parsed_schemes[canonical_name]:
                        parsed_schemes[canonical_name]["Description"] = []
                    if cleaned not in parsed_schemes[canonical_name]["Description"]:
                        parsed_schemes[canonical_name]["Description"].append(cleaned)
                        
        # Check if user is asking about a specific scheme name that is completely missing from the retrieved context
        potential_schemes = re.findall(r"\b[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)*\b", question)
        noise_words = {
            "Which", "What", "Scheme", "Yojana", "PM", "How", "Is", "Are", "Government", "Central", 
            "State", "India", "Benefits", "Benefit", "The", "I", "A", "An", "Who", "Where", "When", 
            "Why", "DBT", "SC", "ST", "OBC", "BPL", "APL", "EWS", "NGO", "FPO", "SHG", "ATM", "KCC",
            "District", "Ministry", "Department", "National", "Pradhan", "Mantri", "Union", "Territory",
            "Kharif", "Rabi", "Compare", "Comparison", "Difference", "Differences", "Between", "Versus", "Vs"
        }
        
        for candidate_seq in potential_schemes:
            if candidate_seq in noise_words:
                continue
            terms = [t.lower() for t in candidate_seq.split() if t not in noise_words]
            if len(terms) >= 2 or (len(terms) == 1 and len(terms[0]) > 3 and terms[0] not in ["kisan", "students", "farmers", "women"]):
                matched_in_retrieved = False
                norm_terms = [t.replace("yojna", "yojana") for t in terms]
                for scheme_name in parsed_schemes.keys():
                    scheme_name_lower = scheme_name.lower().replace("yojna", "yojana")
                    if all(t in scheme_name_lower for t in norm_terms):
                        matched_in_retrieved = True
                        break
                if not matched_in_retrieved and context:
                    context_lower = context.lower().replace("yojna", "yojana")
                    if all(t in context_lower for t in norm_terms):
                        matched_in_retrieved = True
                if not matched_in_retrieved:
                    return "The requested information is not available in the indexed database."
                        
        # Map intent to canonical headers
        is_subsidy_query = any(w in question_lower for w in ["subsidy", "subsidies", "anudaan"])
        
        target_header = None
        intent_label = ""
        sent_limit = 3
        if is_subsidy_query:
            target_header = "Subsidy"
            intent_label = "Subsidy"
            sent_limit = 3
        elif intent_eligibility:
            target_header = "Eligibility"
            intent_label = "Eligibility"
            sent_limit = 3
        elif intent_benefits:
            target_header = "Benefits"
            intent_label = "Key Benefits"
            sent_limit = 4
        elif intent_apply:
            target_header = "Application"
            intent_label = "Application Process"
            sent_limit = 3
        elif intent_documents:
            target_header = "Documents"
            intent_label = "Documents Required"
            sent_limit = 3
        elif intent_ministry:
            target_header = "Ministry"
            intent_label = "Ministry"
            sent_limit = 2
        elif intent_launched_year:
            target_header = "Launched Year"
            intent_label = "Launched Year"
            sent_limit = 2
        elif intent_official_website:
            target_header = "Official Website"
            intent_label = "Official Website"
            sent_limit = 1
        elif intent_category:
            target_header = "Category"
            intent_label = "Category"
            sent_limit = 2
        elif intent_state_coverage:
            target_header = "State/Coverage"
            intent_label = "State/Coverage"
            sent_limit = 2
            
        # Format the answer based on the target header if a specific intent was requested
        if target_header:
            formatted_parts = []
            has_any_data = False
            for scheme_name, sections_dict in parsed_schemes.items():
                val_text = ""
                if target_header == "Subsidy":
                    val_text = self._extract_subsidy_sentences(sections_dict)
                elif target_header == "Launched Year":
                    launched_vals = []
                    if "Launched Year" in sections_dict:
                        launched_vals.extend(sections_dict["Launched Year"])
                    elif "Description" in sections_dict:
                        for desc in sections_dict["Description"]:
                            match = re.search(r"Launched\s+(?:on|in)\s+[^.\,]+20\d{2}", desc, re.IGNORECASE)
                            if match:
                                launched_vals.append(match.group(0).strip())
                    val_text = " ".join(launched_vals).strip()
                    val_text = re.sub(r"^(?:Launched Year|Details|Description)\s*:\s*", "", val_text, flags=re.IGNORECASE).strip()
                    val_text = re.sub(r"^launched\s+on\s+", "", val_text, flags=re.IGNORECASE).strip()
                elif target_header == "Ministry":
                    ministry_vals = []
                    if "Ministry" in sections_dict:
                        ministry_vals.extend(sections_dict["Ministry"])
                    elif "Description" in sections_dict:
                        for desc in sections_dict["Description"]:
                            match = re.search(r"(?:Ministry|Department)\s+of\s+[^.\n]+?(?:Welfare|Affairs|Resources|Development|Finance|Agriculture|Health|Environment|Education|Home|Rural|Social|Tribal|Minority|Women|Child|Labor|Employment|Consumer|Commerce|Industry|Petroleum|Jal|Shakti|AYUSH|Fisheries|Animal|Panchayati|Raj|Science|Technology)", desc, re.IGNORECASE)
                            if match:
                                ministry_vals.append(match.group(0).strip())
                    normalized_vals = []
                    for val in ministry_vals:
                        val_lower = val.lower()
                        if "cooperation" in val_lower or "ministry of agriculture" in val_lower:
                            normalized_vals.append("Department of Agriculture & Farmers Welfare")
                        else:
                            normalized_vals.append(val)
                    val_text = " ".join(normalized_vals).strip()
                    val_text = re.sub(r"^(?:Ministry|Details|Description)\s*:\s*", "", val_text, flags=re.IGNORECASE).strip()
                elif target_header == "State/Coverage":
                    state_vals = []
                    if "State/Coverage" in sections_dict:
                        state_vals.extend(sections_dict["State/Coverage"])
                    
                    has_generic = not state_vals or any(v.lower().strip() in ["state", "state level", "central", "all states", "all states/uts", "india", "national"] for v in state_vals)
                    if has_generic:
                        states_list = [
                            "Arunachal Pradesh", "Andhra Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", 
                            "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", 
                            "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", 
                            "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", 
                            "Uttarakhand", "West Bengal", "Jammu & Kashmir", "Jammu and Kashmir", "Ladakh", "Delhi", "Puducherry"
                        ]
                        state_pattern = r"\b(?:" + "|".join(re.escape(s) for s in states_list) + r")\b"
                        
                        found_states = []
                        if "Eligibility" in sections_dict:
                            for elig in sections_dict["Eligibility"]:
                                for match in re.finditer(state_pattern, elig, re.IGNORECASE):
                                    state_name = match.group(0).strip()
                                    if "jammu" in state_name.lower():
                                        state_name = "Jammu & Kashmir"
                                    # Proper title casing normalization
                                    state_name_title = " ".join(w.capitalize() for w in state_name.split())
                                    if state_name_title not in found_states:
                                        found_states.append(state_name_title)
                                        
                        if not found_states and "Description" in sections_dict:
                            for desc in sections_dict["Description"]:
                                for match in re.finditer(state_pattern, desc, re.IGNORECASE):
                                    state_name = match.group(0).strip()
                                    if "jammu" in state_name.lower():
                                        state_name = "Jammu & Kashmir"
                                    state_name_title = " ".join(w.capitalize() for w in state_name.split())
                                    if state_name_title not in found_states:
                                        found_states.append(state_name_title)
                                        
                        if found_states:
                            state_vals = found_states
                            
                    val_text = " ".join(state_vals).strip()
                    val_text = re.sub(r"^(?:State/Coverage|Details|Description)\s*:\s*", "", val_text, flags=re.IGNORECASE).strip()
                else:
                    vals = sections_dict.get(target_header, [])
                    val_text = " ".join(vals).strip()
                    if target_header == "Official Website":
                        val_text = re.sub(r"^(?:Official Website|Details|Description)\s*:\s*", "", val_text, flags=re.IGNORECASE).strip()
                        # Render URL as clickable markdown link
                        url_match = re.search(r"(https?://\S+|www\.\S+)", val_text)
                        if url_match:
                            url = url_match.group(1).rstrip(".")
                            val_text = f"[{url}]({url})"

                if val_text:
                    if target_header != "Official Website":
                        val_text = self._get_first_n_sentences(val_text, sent_limit)
                    if target_header == "Benefits":
                        val_text = self._clip_benefits_text(val_text)
                    if val_text:
                        has_any_data = True
                        parts = []
                        parts.append(f"Scheme Name:\n{scheme_name}")
                        parts.append(f"{target_header}:\n{val_text}")
                        formatted_parts.append("\n\n".join(parts))
                    
            if has_any_data:
                return "\n\n".join(formatted_parts).strip()
            else:
                return "The requested information is not available in the indexed database."
        else:
            # General overview: print key details structured as Scheme Name, Description, Benefits, Official Website (colon and next line)
            formatted_parts = []
            for scheme_name, sections_dict in parsed_schemes.items():
                parts = []
                parts.append(f"Scheme Name:\n{scheme_name}")
                
                # Description
                desc_vals = sections_dict.get("Description", [])
                desc_text = " ".join(desc_vals).strip()
                if desc_text:
                    clean_desc = self._get_first_n_sentences(desc_text, 2)
                    if clean_desc:
                        parts.append(f"Description:\n{clean_desc}")
                
                # Benefits
                benefits_vals = sections_dict.get("Benefits", [])
                benefits_text = " ".join(benefits_vals).strip()
                if benefits_text:
                    clean_benefits = self._get_first_n_sentences(benefits_text, 4)
                    clean_benefits = self._clip_benefits_text(clean_benefits)
                    if clean_benefits:
                        parts.append(f"Benefits:\n{clean_benefits}")
                
                # Official Website
                web_vals = sections_dict.get("Official Website", [])
                web_text = " ".join(web_vals).strip()
                if web_text:
                    url_match = re.search(r"(https?://\S+|www\.\S+)", web_text)
                    if url_match:
                        url = url_match.group(1).rstrip(".")
                        web_text = f"[{url}]({url})"
                    parts.append(f"Official Website:\n{web_text}")
                    
                if len(parts) > 1:
                    formatted_parts.append("\n\n".join(parts))
                
            if formatted_parts:
                separator = "\n\n----------------------------------------\n\n" if intent == "comparison" else "\n\n"
                return separator.join(formatted_parts).strip()
            else:
                return "The requested information is not available in the indexed database."
        
    def _extract_subsidy_sentences(self, sections_dict: dict) -> str:
        benefits = sections_dict.get("Benefits", [])
        desc = sections_dict.get("Description", [])
        
        all_texts = benefits + desc
        if not all_texts:
            return ""
            
        subsidy_keywords = ["subsidy", "subsidies", "incentive", "premium", "financial assistance", "assistance", "percent", "%", "₹", "rs", "rupees"]
        sentences_matched = []
        for text in all_texts:
            # Split by sentence boundaries but respect decimal points
            sentences = re.split(r'(?<!\d)\.(?!\d)\s+|\n', text)
            for s in sentences:
                s_clean = s.strip()
                if not s_clean:
                    continue
                if any(w in s_clean.lower() for w in subsidy_keywords):
                    if s_clean not in sentences_matched:
                        sentences_matched.append(s_clean)
                        
        if sentences_matched:
            return " ".join(sentences_matched)
        
        return " ".join(benefits).strip()

    def _deduplicate_list_items(self, items: list[str]) -> list[str]:
        """Deduplicate list items where some items are substrings of others or highly similar."""
        cleaned = []
        for item in sorted(items, key=len, reverse=True):
            item_clean = item.strip().lower()
            is_dup = False
            for accepted in cleaned:
                accepted_clean = accepted.strip().lower()
                if item_clean in accepted_clean or accepted_clean in item_clean:
                    is_dup = True
                    break
            if not is_dup:
                cleaned.append(item)
        
        # Preserve original order of non-duplicate items
        return [item for item in items if item in cleaned]
        
    def _parse_chunk_to_sections(self, text: str) -> dict:
        """Parse a chunk text into canonical section headers."""
        headers = [
            "Scheme Name", "Details", "Ministry", "Category", "Level", "State/Coverage", "State", 
            "Launched Year", "Description", "Benefits", "Eligibility", "Application", 
            "Documents", "Official Website", "Application Process", "Documents Required", 
            "Tags", "Schemecategory", "Objective", "Objectives", "Implementation", 
            "Implementation Agency", "Exclusions", "Exclusions List", "Subsidy", 
            "Financial Assistance", "Premium", "Premium Rates", "Claims", 
            "Claim Assessment", "Risks", "Risks Covered", "Validity", "Validity Period",
            "Department", "Nodal Agency", "Implemented By", "Authority",
            "Registration", "Government Rules", "PAC", "Infrastructure",
            "Step", "Step 1", "Step 2", "Step 3", "Step 4", "Step 5", 
            "Step 6", "Step 7", "Step 8", "Step 9", "Step 10"
        ]
        sections = {}
        
        # Find start positions of all headers in the text
        positions = []
        for header in headers:
            pattern = r"(?:^|\n)" + re.escape(header) + r"\s*:"
            for match in re.finditer(pattern, text, re.IGNORECASE):
                positions.append((match.start(), match.end(), header))
                
        if not positions:
            return sections
            
        # Sort positions by start index
        positions.sort(key=lambda x: x[0])
        
        # Extract text preceding the first header if any
        if positions:
            prefix_text = text[0:positions[0][0]].strip()
            if prefix_text:
                sections["Description"] = [prefix_text]
        
        # Extract content between headers
        for idx, (start, end, header) in enumerate(positions):
            next_start = positions[idx + 1][0] if idx + 1 < len(positions) else len(text)
            content = text[end:next_start].strip()
            content = content.strip().rstrip("\n").strip()
            if content:
                canonical = header
                if header in ["Details", "Description"]:
                    canonical = "Description"
                elif header in ["Application Process", "Application"]:
                    canonical = "Application"
                elif header in ["Documents Required", "Documents"]:
                    canonical = "Documents"
                elif header in ["Level", "State", "Coverage", "State/Coverage"]:
                    canonical = "State/Coverage"
                elif header == "Schemecategory":
                    canonical = "Category"
                elif header in ["Department", "Nodal Agency", "Implemented By", "Authority", "Implementation Agency", "Ministry"]:
                    canonical = "Ministry"
                    
                if canonical not in sections:
                    sections[canonical] = []
                if content not in sections[canonical]:
                    sections[canonical].append(content)
                    
        return sections

    def _extract_section_content(self, content: str, header: str) -> str:
        """Helper to extract a specific section from a concatenated chunk string."""
        content_lower = content.lower()
        header_lower = header.lower().strip().rstrip(":")
        
        # Try with and without colon
        found_header = None
        for variant in [header_lower + ":", header_lower]:
            if variant in content_lower:
                found_header = variant
                break
                
        if not found_header:
            return ""

        idx = content_lower.index(found_header)
        start_pos = idx + len(found_header)

        # Standard headers used in document loading (with colons to prevent partial text match)
        main_headers = [
            "scheme name:", "ministry:", "category:", "state/coverage:", "launched year:",
            "description:", "eligibility:", "benefits:", "application process:",
            "documents required:", "official website:"
        ]
        
        # Sub-headers that can serve as finer boundaries
        sub_headers = [
            "affordable premiums:", "comprehensive coverage:", "timely compensation:",
            "technology-driven implementation:", "risks covered"
        ]
        
        # If the target header is NOT risks-related, we can bound by individual risk sub-headers
        if "risk" not in header_lower:
            sub_headers.extend([
                "yield losses (standing crops):", "prevented sowing:", 
                "post-harvest losses:", "localised calamities:"
            ])
            
        boundary_headers = main_headers + sub_headers

        end_pos = len(content)
        for h in boundary_headers:
            h_clean = h.rstrip(":")
            if h_clean != header_lower:
                # First try matching exact string as defined in boundary_headers
                if h in content_lower:
                    try:
                        h_idx = content_lower.index(h, start_pos)
                        if h_idx != -1 and h_idx < end_pos:
                            end_pos = h_idx
                            continue
                    except ValueError:
                        pass
                # Otherwise try without colon for general fallback
                h_no_colon = h.replace(":", "")
                if h_no_colon in content_lower:
                    try:
                        h_idx = content_lower.index(h_no_colon, start_pos)
                        if h_idx != -1 and h_idx < end_pos:
                            end_pos = h_idx
                    except ValueError:
                        pass

        result = content[start_pos:end_pos].strip()
        # Clean leading colon/dash/whitespace
        while result.startswith(":") or result.startswith("-") or result.startswith("*") or result.startswith(" "):
            result = result[1:].strip()
        return result

    def _extract_section_content_with_index(self, content: str, header: str) -> tuple[str, int]:
        """Helper to extract a specific section and return its starting index in the content."""
        content_lower = content.lower()
        header_lower = header.lower().strip().rstrip(":")
        
        # Try with and without colon
        found_header = None
        for variant in [header_lower + ":", header_lower]:
            if variant in content_lower:
                found_header = variant
                break
                
        if not found_header:
            return "", -1

        idx = content_lower.index(found_header)
        start_pos = idx + len(found_header)

        # Standard headers used in document loading (with colons to prevent partial text match)
        main_headers = [
            "scheme name:", "ministry:", "category:", "state/coverage:", "launched year:",
            "description:", "eligibility:", "benefits:", "application process:",
            "documents required:", "official website:"
        ]
        
        # Sub-headers that can serve as finer boundaries
        sub_headers = [
            "affordable premiums:", "comprehensive coverage:", "timely compensation:",
            "technology-driven implementation:", "risks covered"
        ]
        
        # If the target header is NOT risks-related, we can bound by individual risk sub-headers
        if "risk" not in header_lower:
            sub_headers.extend([
                "yield losses (standing crops):", "prevented sowing:", 
                "post-harvest losses:", "localised calamities:"
            ])
            
        boundary_headers = main_headers + sub_headers

        end_pos = len(content)
        for h in boundary_headers:
            h_clean = h.rstrip(":")
            if h_clean != header_lower:
                # First try matching exact string as defined in boundary_headers
                if h in content_lower:
                    try:
                        h_idx = content_lower.index(h, start_pos)
                        if h_idx != -1 and h_idx < end_pos:
                            end_pos = h_idx
                            continue
                    except ValueError:
                        pass
                # Otherwise try without colon for general fallback
                h_no_colon = h.replace(":", "")
                if h_no_colon in content_lower:
                    try:
                        h_idx = content_lower.index(h_no_colon, start_pos)
                        if h_idx != -1 and h_idx < end_pos:
                            end_pos = h_idx
                    except ValueError:
                        pass

        result = content[start_pos:end_pos].strip()
        # Clean leading colon/dash/whitespace
        while result.startswith(":") or result.startswith("-") or result.startswith("*") or result.startswith(" "):
            result = result[1:].strip()
        return result, idx

    def _is_scheme_demographic_match(self, scheme_name: str, content: str, question_lower: str) -> bool:
        """Verify if a retrieved scheme is actually relevant to the targeted demographic in the query."""
        is_women_query = any(w in question_lower for w in ["women", "woman", "female", "girl", "girls", "widow", "widows", "mahila", "nari", "kanya", "lady", "ladies", "daughter", "mother"])
        is_farmer_query = any(w in question_lower for w in ["farmer", "farmers", "kisan", "agriculture", "agricultural", "krishi", "crop", "crops", "farming", "cultivator"])
        is_student_query = any(w in question_lower for w in ["student", "students", "scholarship", "education", "coaching", "school", "college"])
        is_pension_query = any(w in question_lower for w in ["pension", "pensions", "retired", "old age", "senior citizen", "vridha"])
        
        scheme_lower = scheme_name.lower()
        content_lower = content.lower()
        
        if is_women_query:
            # Exclude child-specific support schemes from direct women list queries
            if "dependent children" in scheme_lower or "children of" in scheme_lower:
                return False
            # Check for women-centric keywords
            women_keywords = ["women", "woman", "female", "girl", "daughter", "widow", "mother", "mahila", "nari", "kanya", "lady", "ladies", "pregnancy", "maternity", "nursing", "delivery", "gender", "shakti"]
            return any(w in scheme_lower or w in content_lower for w in women_keywords)
            
        if is_farmer_query:
            farmer_keywords = ["farmer", "kisan", "krishi", "agriculture", "crop", "horticulture", "livestock", "cultivator", "landholding", "soil", "seed", "irrigation", "farming", "mandi", "apmc", "enam", "fasal", "bima"]
            return any(w in scheme_lower or w in content_lower for w in farmer_keywords)

        if is_student_query:
            student_keywords = ["student", "students", "scholarship", "education", "coaching", "school", "college", "fellowship", "matric"]
            return any(w in scheme_lower or w in content_lower for w in student_keywords)

        if is_pension_query:
            pension_keywords = ["pension", "senior", "old age", "aged", "vridha", "elderly"]
            return any(w in scheme_lower or w in content_lower for w in pension_keywords)
            
        return True

    @staticmethod
    def _get_first_n_sentences(text: str, n: int) -> str:
        """Extract the first N sentences of a text, allowing more if they are short list items."""
        text = text.strip()
        if not text:
            return ""
        # Split by period followed by space, or newline
        sentences = re.split(r'(?<!\b(?:ex|eg|ie|vs|rs|dr|mr|ms|pm|St|UT|Rs))\.(?!\d)\s+|\n', text)
        result = []
        total_words = 0
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            s_clean = re.sub(r'^[•\-\*\d\.\s\:]+', '', s).strip()
            if len(s_clean) > 8:
                if not s_clean.endswith((".", "?", "!")):
                    s_clean += "."
                result.append(s_clean)
                words = len(s_clean.split())
                total_words += words
                
                # If we have reached N sentences, stop, unless they are very short (average length < 8 words)
                if len(result) >= n:
                    if total_words / len(result) >= 8 or len(result) >= 12:
                        break
        if result:
            return " ".join(result)
        return text

    def _get_first_sentence(self, text: str) -> str:
        """Extract the first logical sentence of a paragraph."""
        return self._get_first_n_sentences(text, 1)

    def _clip_benefits_text(self, text: str) -> str:
        """Enforce maximum word count and bullet points count for benefits."""
        if not text:
            return text
        
        # Enforce maximum of 8 bullet points
        lines = text.split("\n")
        non_empty = [l.strip() for l in lines if l.strip()]
        
        # Detect if it's a list (bullet points)
        is_list = False
        for line in non_empty[:4]:
            if line.startswith(("-", "*", "•", "1.", "2.", "3.", "4.")):
                is_list = True
                break
                
        if is_list:
            cleaned_lines = []
            bullet_count = 0
            for line in lines:
                stripped = line.strip()
                if stripped.startswith(("-", "*", "•", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10.")):
                    bullet_count += 1
                    if bullet_count > 8:
                        break
                cleaned_lines.append(line)
            text = "\n".join(cleaned_lines)
            
        # Enforce maximum of 200 words
        words = text.split()
        if len(words) > 200:
            text = " ".join(words[:200]) + "..."
            
        return text
