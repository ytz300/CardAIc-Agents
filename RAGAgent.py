import os
import hashlib
from pathlib import Path
from typing import List, Optional
from bs4 import BeautifulSoup
import requests
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings  
from tools.models.utils import preprocess_response_string
from urllib.parse import urljoin
import json

# Step1: source
def get_all_links(base_url, keyword_filter=None):
    response = requests.get(base_url)
    if response.status_code != 200:
        print(f"Failed to access {base_url}")
        return []
    soup = BeautifulSoup(response.text, 'html.parser')
    links = []

    for a_tag in soup.find_all('a', href=True):
        href = a_tag['href']
        full_url = urljoin(base_url, href)  # Convert relative to absolute URL

        if full_url.startswith(base_url):  # Keep only links under base_url
            if keyword_filter:
                if any(k in full_url for k in keyword_filter):
                    links.append(full_url)
            else:
                links.append(full_url)
    return links

def get_cardiac_knowledge_links():
    keyword_filter = ["heart", "cardiac", "cardiovascular", "arrhythmia", "failure", "valve"]
    root_urls = [
        "https://www.nhs.uk/conditions/coronary-heart-disease/",
        "https://www.nhs.uk/tests-and-treatments/coronary-artery-bypass-graft/why-its-done/",
        "https://www.nhs.uk/conditions/heart-block/",
        "https://www.nhs.uk/conditions/heart-failure/",
        "https://www.nhs.uk/conditions/arrhythmia/",
        "https://www.nhs.uk/conditions/heart-valve-disease/",
        "https://www.nhs.uk/conditions/congenital-heart-disease/",
        "https://www.nhs.uk/health-assessment-tools/calculate-your-heart-age/",
        "https://www.nhs.uk/conditions/heart-failure/symptoms/",
        "https://www.nhs.uk/conditions/heart-failure/diagnosis/",
        "https://www.nhs.uk/conditions/heart-failure/treatment/",
        "https://www.nhs.uk/conditions/heart-failure/living-with/",
        
        
        # "https://medlineplus.gov/heartdiseases.html",  # Heart diseases overview
        "https://medlineplus.gov/suddencardiacarrest.html",
        "https://medlineplus.gov/hearthealthtests.html",
        "https://medlineplus.gov/heartvalvediseases.html",
        "https://medlineplus.gov/heartsurgery.html",
        "https://medlineplus.gov/congenitalheartdefects.html",
        "https://medlineplus.gov/cardiacrehabilitation.html",
        "https://medlineplus.gov/howtopreventheartdisease.html",
        "https://medlineplus.gov/coronaryarterydisease.html",
        "https://medlineplus.gov/heartfailure.html",
        "https://medlineplus.gov/ency/article/000158.htm",  # Heart failure overview
        "https://medlineplus.gov/ency/article/003399.htm",  # Heart failure symptoms
        "https://medlineplus.gov/ency/article/007460.htm",  # Heart failure diagnosis
        "https://medlineplus.gov/ency/article/000159.htm",  # Congestive heart failure
        
        # Mayo Clinic
        "https://www.mayoclinic.org/diseases-conditions/heart-failure/symptoms-causes/syc-20373142",
        "https://www.mayoclinic.org/diseases-conditions/heart-failure/diagnosis-treatment/drc-20373148",
        "https://www.mayoclinic.org/diseases-conditions/adult-congenital-heart-disease/symptoms-causes/syc-20355456",
        "https://www.mayoclinic.org/diseases-conditions/heart-valve-disease/symptoms-causes/syc-20353727",
        "https://www.mayoclinic.org/diseases-conditions/heart-attack/symptoms-causes/syc-20373106",
        "https://www.mayoclinic.org/diseases-conditions/heart-arrhythmia/symptoms-causes/syc-20350668",
        "https://www.mayoclinic.org/diseases-conditions/enlarged-heart/symptoms-causes/syc-20355436",
        "https://www.mayoclinic.org/diseases-conditions/congenital-heart-defects-children/symptoms-causes/syc-20350074",

        # Cleveland Clinic
        "https://my.clevelandclinic.org/departments/heart/",
        "https://my.clevelandclinic.org/health/diseases/17069-heart-failure-understanding-heart-failure",
        "https://my.clevelandclinic.org/patient-stories/673-heart-pump-restores-life-for-man-with-failing-heart",
        "https://my.clevelandclinic.org/patient-stories/725-heart-transplant-saves-infant-with-enlarged-heart",
        "https://my.clevelandclinic.org/patient-stories/496-heart-and-kidney-transplants-life-changing-for-pediatric-cancer-survivor",
        "https://my.clevelandclinic.org/departments/heart/patient-education/recovery-care/arrhythmias-procedures-devices",
        
        # Healthline
        "https://www.healthline.com/health/heart-failure",

        # NHLBI (National Heart, Lung, and Blood Institute)
        "https://www.nhlbi.nih.gov/health/arrhythmias",
        "http://nhlbi.nih.gov/health/angina",
        "https://www.nhlbi.nih.gov/health/atrial-fibrillation",
        "https://www.nhlbi.nih.gov/health/cardiomyopathy"
    ]
    all_links = []
    for url in root_urls:
        links = get_all_links(url, keyword_filter)
        all_links.extend(links)
    all_links = list(set(all_links))
    return all_links

# Step1: source
# local guidelines with pdf
def get_local_medical_files():
    local_files = []
    base_paths = ["./file"]
    for base_path in base_paths:
        if os.path.exists(base_path):
            for file in os.listdir(base_path):
                if file.endswith(('.pdf', '.txt', '.html', '.mhtml')):
                    local_files.append(os.path.join(base_path, file))
    return local_files


class RAG_Module():
    def __init__(self, agent): 
        self.agent = agent   
        self.config  = {
                        'chunk_size': 1000,   # hparameter 
                        'chunk_overlap': 150, # hparameter 
                        'retrieval_k': 3,     # hparameter 
                        'multi_k': 8,    # before use keyword filter, get 8x candidates
                        'keyword_filter_threshold': 0.01, # hparameter 
                        'fetch_k': 50,  
                    }
     
        self.shared_embeddings = HuggingFaceEmbeddings(model_name="emilyalsentzer/Bio_ClinicalBERT")
        self.cache_dir = Path("./rag_cache")
        self.cache_dir.mkdir(exist_ok=True)
        
        # Global vector storage to avoid distributed storage
        self.global_vector_store = None
        self.global_retriever = None
        self.knowledge_base_built = False
        self._kb_signature = None  # Knowledge base signature for detecting parameter changes
        
        # Define medical data sources with modular organization
        if not self.cache_dir.exists():
            self.medical_sources = {
                'urls': get_cardiac_knowledge_links(),
                'guidelines': get_local_medical_files()
            }
    
        self.medical_keywords_config = {
            'heart_failure': {
                'weight': 5.0,
                'terms': ['heart failure', 'cardiac', 'heart', 'cardiomyopathy', 'HF', 'CHF', 'cardiac insufficiency', 'left ventricular dysfunction', 'systolic dysfunction']
            },
            'diagnosis': {
                'weight': 5.0,
                'terms': ['diagnose', 'diagnosis', 'diagnostic', 'test', 'examination', 'screening', 'assessment', 'evaluation', 'biopsy', 'ECG', 'electrocardiogram', 'stress test']
            },
            'imaging': {
                'weight': 4.0,
                'terms': ['echocardiogram', 'echo', 'X-ray', 'CT', 'MRI', 'ultrasound', 'imaging', 'Doppler']
            },
            'blood_tests': {
                'weight': 4.0,
                'terms': ['BNP', 'troponin', 'blood test', 'biomarker', 'laboratory', 'lab', 'CBC', 'electrolytes']
            },
            'symptoms': {
                'weight': 3.0,
                'terms': ['symptom', 'symptoms', 'sign', 'signs', 'manifestation', 'presentation', 'complaint', 'fatigue', 'palpitations', 'chest pain']
            },
            'breathing': {
                'weight': 3.0,
                'terms': ['dyspnea', 'shortness of breath', 'breathless', 'respiratory', 'breathing', 'orthopnea', 'paroxysmal nocturnal dyspnea']
            },
            'edema': {
                'weight': 1.0,
                'terms': ['swelling', 'edema', 'fluid retention', 'bloating']
            },
            'treatment': {
                'weight': 1.0,
                'terms': ['treatment', 'therapy', 'medication', 'management', 'intervention', 'cure', 'implantable device', 'pacemaker', 'defibrillator']
            },
            'medication': {
                'weight': 1.0,
                'terms': ['ACE inhibitor', 'beta blocker', 'diuretic', 'drug', 'medicine', 'angiotensin receptor blocker', 'aldosterone antagonist']
            },
            'causes': {
                'weight': 5.0,
                'terms': ['causes', 'etiology', 'risk factors', 'pathophysiology', 'mechanism', 'hypertension', 'ischemia', 'myocardial infarction']
            }
        }
        self.keyword_weights = {}
        for _, data in self.medical_keywords_config.items():
            for term in data['terms']:
                self.keyword_weights[term.lower()] = data['weight']

    def _extract_medical_keywords(self, query: str) -> List[str]:
        keywords = []
        query_lower = query.lower()
        # Extract keywords based on query content
        for _, data in self.medical_keywords_config.items():
            for term in data['terms']:
                if term.lower() in query_lower:
                    keywords.extend(data['terms'])
                    break  
        return list(set(keywords))

    
    def _filter_by_keywords(self, docs: List[Document], keywords: List[str], threshold: float = None) -> List[Document]:
        if not keywords:
            return docs
        filtered_docs = []
        for doc in docs:
            content_lower = doc.page_content.lower()
            total_weighted_score = 0
            matched_keywords = []
            
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if keyword_lower in content_lower:
                    # TF
                    word_count = content_lower.count(keyword_lower)
                    tf_score = word_count / len(content_lower.split())
                    
                    # replace IDF
                    weight = self.keyword_weights.get(keyword_lower, 1.0)
                    
                    # location-based bonus
                    position_bonus = 1.2 if content_lower.find(keyword_lower) < len(content_lower) * 0.3 else 1.0
                    
                    weighted_score = tf_score * weight * position_bonus
                    total_weighted_score += weighted_score
                    matched_keywords.append(keyword)
                    
            # normalize score
            final_score = total_weighted_score / len(keywords) if keywords else 0
            if final_score >= threshold:
                doc.metadata['keyword_match_ratio'] = final_score  
                doc.metadata['matched_keywords'] = matched_keywords
                doc.metadata['tf_weighted_score'] = total_weighted_score
                filtered_docs.append(doc)
                
        filtered_docs.sort(key=lambda x: x.metadata.get('keyword_match_ratio', 0), reverse=True)
        return filtered_docs

    def _enhanced_retrieval(self, query: str, keyword_filter: bool = True) -> List[Document]:
        k = self.config.get('retrieval_k', 3) # Default to 8 if not set 
        c = self.config.get('multi_k', 8)
        # First, perform vector similarity retrieval with more candidates
        initial_retrieval_k = min(k * c, 24)  # Get 3x candidates, max 24 
        retrieved_docs = []
        # Method 1: Try with score threshold (current retriever)
        try:
            retrieved_docs = self.global_retriever.invoke(query)
            if retrieved_docs:
                if len(retrieved_docs) > initial_retrieval_k:
                    retrieved_docs = retrieved_docs[:initial_retrieval_k]
            else:
                print("Score threshold retrieval returned no documents")
        except Exception as e:
            print(f"Score threshold retrieval failed: {e}")
            try:
                retrieved_docs = self.global_retriever.get_relevant_documents(query)
                if retrieved_docs:
                    print(f"Backup retriever method: {len(retrieved_docs)} docs")
                    if len(retrieved_docs) > initial_retrieval_k:
                        retrieved_docs = retrieved_docs[:initial_retrieval_k]
            except Exception as e2:
                print(f"Backup retriever also failed: {e2}")
        
        if not retrieved_docs:
            print("All retrieval methods failed - no documents retrieved from vector store")
            return []
        print(f"Final retrieval result: {len(retrieved_docs)} documents")
        
        if not keyword_filter:
            return retrieved_docs[:k]
        
        # Extract medical keywords from query (self-defined)
        keywords = self._extract_medical_keywords(query)
        print(f"Extracted keywords: {keywords[:10]}...")  # Show first 10 keywords
        
        # Apply keyword filtering if keywords are found
        if keywords:
            threshold = self.config.get('keyword_filter_threshold', 0.15)
            filtered_docs = self._filter_by_keywords(retrieved_docs, keywords,threshold)
            print(f"After keyword filtering: {len(filtered_docs)} docs (from {len(retrieved_docs)})")
            
            # If too few documents after filtering, lower threshold and retry
            if len(filtered_docs) < k // 2:
                filtered_docs = self._filter_by_keywords(retrieved_docs, keywords, threshold=threshold/2)
                print(f"Lowered threshold to , now: {len(filtered_docs)} docs")
                
                # If still too few, use original documents
                if len(filtered_docs) < k // 3:
                    print("Using original vector-based results due to insufficient keyword matches")
                    return retrieved_docs[:k]
        else:
            print("[No keywords extracted, using vector-based results only")
            filtered_docs = retrieved_docs
        
        # Return final Top-K documents
        return filtered_docs[:k]

    def _get_kb_signature(self, source_types: List[str]) -> str:
        """Generate knowledge base signature to determine if rebuild is needed"""
        return hashlib.md5(f"{sorted(source_types)}".encode()).hexdigest()
    
    def _get_medical_text_splitter(self) -> RecursiveCharacterTextSplitter:
        """Medical text specialized splitter"""
        return RecursiveCharacterTextSplitter(
            chunk_size=self.config.get('chunk_size', 1000),  # Larger size to maintain medical concept integrity
            chunk_overlap=self.config.get('chunk_overlap', 150),  # Increased overlap to maintain context
            separators=[
                "\n\n\n",  # Paragraph separation
                "\n\n", 
                "\n",
                ". ",  # After period
                "? ",
                "! ",
                "; ",  # Semicolon, commonly used in medical texts
                ", ",  # Comma
                " ",
                ""
            ],
            length_function=len,
            is_separator_regex=False,
        )

    def _fetch_raw_text(self, url: str) -> Optional[str]:
        try:
            if os.path.exists(url):
                return self._fetch_local_file(url)
            else:
                return self._fetch_web_content(url)
        except Exception as e:
            print(f"Unexpected error fetching {url}: {e}")
            return None
    
    def _fetch_local_file(self, file_path: str) -> Optional[str]:
        try:
            if file_path.endswith('.mhtml') or file_path.endswith('.html') or file_path.endswith('.htm'):
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                soup = BeautifulSoup(content, "html.parser")
                return soup.get_text(strip=True, separator=' ')
                
            elif file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
                    
            elif file_path.endswith('.pdf'):
                return self._extract_pdf_text(file_path)
            else:
                print(f"Unsupported file type for {file_path}")
                return None
                
        except Exception as e:
            print(f"Error reading local file {file_path}: {e}")
            return None
    
    def _fetch_web_content(self, url: str) -> Optional[str]:
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, "html.parser")
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                return soup.get_text(strip=True, separator=' ')
            else:
                print(f"Failed to retrieve {url}, status code: {response.status_code}")
                return None
                
        except requests.RequestException as e:
            print(f"Request error fetching {url}: {e}")
            return None
        except Exception as e:
            print(f"Error parsing content from {url}: {e}")
            return None
    
    def _extract_pdf_text(self, pdf_path: str) -> Optional[str]:
        """Extract PDF text using Docling"""
        try:
            from docling.document_converter import DocumentConverter
            converter = DocumentConverter()
            result = converter.convert(pdf_path)
            text = result.document.export_to_markdown()
            
            if text and text.strip():
                print(f"Successfully extracted PDF text using Docling for {pdf_path}")
                return text
            else:
                print(f"No text extracted from PDF: {pdf_path}")
                return None
                
        except Exception as e:
            print(f"Docling failed to process {pdf_path}: {e}")
            return None


    def _build_unified_knowledge_base(self, source_types: List[str] = None) -> bool:
        """
        Build unified knowledge base instead of distributed processing
        """
        if source_types is None:
            source_types = ['urls', 'guidelines']
            
        # Generate persistent storage path
        kb_signature = self._get_kb_signature(source_types)
        kb_cache_dir = self.cache_dir / f"kb_{kb_signature}"
        faiss_index_path = kb_cache_dir / "faiss_index"
        
        if self._load_from_cache(faiss_index_path, kb_signature):
            return True

        all_documents = self._collect_documents(source_types)
        if not all_documents:
            print("No documents collected")
            return False
        return self._create_vector_store(all_documents, faiss_index_path, kb_signature)
    
    
    def _load_from_cache(self, faiss_index_path: Path, kb_signature: str) -> bool:
        if not faiss_index_path.exists():
            return False
        try:
            print(f"Loading cached knowledge base...")
            self.global_vector_store = FAISS.load_local(
                str(faiss_index_path), 
                self.shared_embeddings,
                allow_dangerous_deserialization=True
            )
            self.global_retriever = self.global_vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={'k': self.config.get('retrieval_k', 3) * self.config.get('multi_k', 8), 'fetch_k': self.config.get('fetch_k', 50) }
            )
            self.knowledge_base_built = True
            self._kb_signature = kb_signature
            print("Knowledge base loaded from cache")
            return True
        except Exception as e:
            print(f"Cache load failed: {e}, rebuilding...")
            return False
    
    def _collect_documents(self, source_types: List[str]) -> List[Document]:
        all_documents = []
        text_splitter = self._get_medical_text_splitter()
        
        for source_type in source_types:
            if source_type not in self.medical_sources:
                print(f"Unknown source type: {source_type}")
                continue
            
            sources = self.medical_sources[source_type]
            print(f"Processing {source_type}: {len(sources)} sources")
            
            for source in sources:
                raw_text = self._fetch_raw_text(source)
                if not raw_text or not raw_text.strip():
                    print(f"No content from: {source}")
                    continue
                
                chunks = text_splitter.split_text(raw_text)
                for i, chunk in enumerate(chunks):
                    if chunk.strip():
                        doc = Document(
                            page_content=chunk.strip(),
                            metadata={
                                "source": source,
                                "source_type": source_type,
                                "chunk_id": i,
                                "total_chunks": len(chunks)
                            }
                        )
                        all_documents.append(doc)
        print(f"Collected {len(all_documents)} document chunks")
        return all_documents 
    
    def _create_vector_store(self, all_documents: List[Document], faiss_index_path: Path, kb_signature: str) -> bool:
        try:
            print(f"Creating vector store with {len(all_documents)} documents...")
            
            self.global_vector_store = FAISS.from_documents(all_documents, self.shared_embeddings)
            self.global_retriever = self.global_vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={'k': self.config.get('retrieval_k', 3) * self.config.get('multi_k', 8), 'fetch_k': self.config.get('fetch_k', 50)}
            )
            
            faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
            self.global_vector_store.save_local(str(faiss_index_path))
            
            self.knowledge_base_built = True
            self._kb_signature = kb_signature
            
            print(f"Knowledge base created and saved to {faiss_index_path}")
            return True
            
        except Exception as e:
            print(f"Vector store creation failed: {e}")
            self._cleanup_failed_state()
            return False

    def _cleanup_failed_state(self):
        self.global_vector_store = None
        self.global_retriever = None
        self.knowledge_base_built = False
        
    def unified_query(self, query: str, source_types: List[str] = None) -> str:
        if source_types is None:
            source_types = ['urls', 'guidelines']
        # add manual override for cache path
        cache_path="./rag_cache/*/faiss_index"
        if cache_path:
            print(f"Forcing load from provided cache path: {cache_path}")
            faiss_index_path = Path(cache_path)
            success = self._load_from_cache(faiss_index_path, "manual_override")
            if not success:
                print("Failed to load from provided cache path.")
                return None, None
        else:
            current_signature = self._get_kb_signature(source_types)
            needs_rebuild = (
                not self.knowledge_base_built or 
                not hasattr(self, '_kb_signature') or 
                self._kb_signature != current_signature or
                self.global_vector_store is None or
                self.global_retriever is None)
            
            if needs_rebuild:
                print("Building/loading knowledge base...")
                self._kb_signature = current_signature
                success = self._build_unified_knowledge_base(source_types)
                if not success:
                    return None, None
            else:
                print("Using existing cached knowledge base")
            
        # Use enhanced retrieval with keyword filtering
        retrieved_docs = self._enhanced_retrieval(query, keyword_filter=True)
        
        if not retrieved_docs:
            return None, None
        print(f"Retrieved {len(retrieved_docs)} relevant documents from unified knowledge base")
        
        # Show keyword matching information for top documents
        for i, doc in enumerate(retrieved_docs[:3]):  # Show info for top 3 documents
            if 'matched_keywords' in doc.metadata:
                print(f"Doc {i+1} matched keywords: {doc.metadata['matched_keywords'][:5]}...")
            if 'keyword_match_ratio' in doc.metadata:
                print(f"Doc {i+1} keyword match ratio: {doc.metadata['keyword_match_ratio']:.3f}")
        
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        return context, retrieved_docs
    
    def generate_answer(self, query: str, context: str, retrieved_docs: List[Document],custom_qa_prompt,system_prompt):
        # Generate answer using custom prompt
        try:
            user_prompt = custom_qa_prompt.format(context=context, question=query)
            response = self.agent.call_llm(system_prompt, user_prompt,[])
            answer = response if isinstance(response, str) else str(response)
        except Exception as e:
            print(f"LLM failed: {e}")
            answer = f"Based on medical sources:\n\n{context[:1000]}..."
                
        # Add source citation information and keyword matching info
        sources_cited = set()
        source_types_used = set()
        keyword_matches = []
        source = ''
        
        for doc in retrieved_docs:
            if "source" in doc.metadata:
                sources_cited.add(doc.metadata["source"])
            if "source_type" in doc.metadata:
                source_types_used.add(doc.metadata["source_type"])
            if "matched_keywords" in doc.metadata:
                keyword_matches.extend(doc.metadata["matched_keywords"])
        
        # Simple source citation
        if sources_cited:
            source_names = []
            for source_url in list(sources_cited)[:3]:  # Show only first 3 sources
                if "medlineplus.gov" in source_url:
                    source_names.append("MedlinePlus")
                elif "nhs.uk" in source_url:
                    source_names.append("NHS")
                elif "mayoclinic.org" in source_url:
                    source_names.append("Mayo Clinic")
                elif "clevelandclinic.org" in source_url:
                    source_names.append("Cleveland Clinic")
                elif "healthline.com" in source_url:
                    source_names.append("Healthline")
                elif "nhlbi.nih.gov" in source_url:
                    source_names.append("NHLBI")
                elif "escardio.org" in source_url or "eurheartj" in source_url:
                    source_names.append("ESC Guidelines")
                elif "ahajournals.org" in source_url:
                    source_names.append("AHA/ACC Guidelines")
                elif "hfsa.org" in source_url:
                    source_names.append("HFSA")
                elif "jacc.org" in source_url:
                    source_names.append("JACC")
                elif source_url.startswith("file://") or "/file" in source_url:
                    source_names.append("Local Medical File")
                else:
                    source_names.append("Medical Source")

            unique_sources = list(set(source_names))
            source += f"\n\nSources: {', '.join(unique_sources)}"
            if len(sources_cited) > 3:
                source += f" (and {len(sources_cited)-3} more)"
    
        # Add keyword matching information
        if keyword_matches:
            unique_keywords = list(set(keyword_matches))[:5]  # Show top 5 matched keywords
            source += f"\nKey medical terms matched: {', '.join(unique_keywords)}"
        return answer,source
        
def plan_RAG(rag,query_text,system_prompt):                       
    custom_qa_prompt = PromptTemplate(
                                    input_variables=["context", "question"],
                                    template="""
                                            You will be provided with clinical context and a specific cardiac-related task.
                                            Context:
                                            {context}
                                            Task:
                                            {question}
                                            Please output ONLY a single valid JSON object, without any additional explanation or text.
                                            """ )         
    context, retrieved_docs = rag.unified_query(query_text,source_types= ['urls', 'guidelines'])
    answer,source = rag.generate_answer(query_text, context, retrieved_docs,custom_qa_prompt,system_prompt)
    return answer,source


def safe_plan_RAG(rag, query_text,  max_attempts=5):
    default = [{"step": "default_step","tools_names": ["HFLabEcgEchoExpert"]}]
    planner_system_prompt = """
                    You are a task planner. Analyze cardiac-related task and generate your step-by-step plan.
                    For each step, include:
                    - "step": A clear description of the task to be performed.
                    - "tools_names": The tool must be from the list of the Available Resources/Tools.

                    Output ONLY a single valid JSON object describing the enter plan with step by step. Do NOT repeat steps or tool calls.  
                    "IMPORTANT: Return ONLY a valid JSON object. It must NOT contain nested JSON, arrays, repeated phrases, or markdown."
                    """
    for attempt in range(max_attempts):
        try:
            plan_result, _ = plan_RAG(rag=rag, query_text=query_text,system_prompt=planner_system_prompt)  
            parsed_result = json.loads(preprocess_response_string(plan_result))
            parsed_result = parsed_result['plan'] 
            if isinstance(parsed_result, list):
                if all(
                    isinstance(item, dict) and all(key in item for key in ["step", "tools_names"])
                    for item in parsed_result
                ):
                    return parsed_result
                else:
                    print(f"Attempt {attempt+1} missing keys. Retrying...")
        except Exception as e:
            print(f"Attempt {attempt+1} failed with exception: {e}. Retrying...")
    print("All attempts failed. Returning default plan.")
    return default


def check_plan_RAG(rag, query_text, system_prompt, max_attempts=5):
    default = { "conclusion": "Failed to get valid JSON after multiple attempts.",
                "answer": "0.493",
                "action": "stop",
                "next_step": {
                        "step": "default_step",
                        "tools_names": ["HFLabEcgEchoExpert"]} }
    for attempt in range(max_attempts):
        try:
            plan_result, _ = plan_RAG(rag=rag, query_text=query_text,system_prompt=system_prompt)  
            temp = preprocess_response_string(plan_result)
            parsed_result = json.loads(temp)
        
            if isinstance(parsed_result, dict):
                if all(key in parsed_result for key in ["conclusion", "answer", "action", "next_step"]):
                    return parsed_result, temp

            elif isinstance(parsed_result, list):
                if all(
                    isinstance(item, dict) and all(key in item for key in ["conclusion", "answer", "action", "next_step"])
                    for item in parsed_result
                ):
                    return parsed_result, temp
            print(f"Attempt {attempt+1} missing keys. Retrying...")
        except Exception as e:
            print(f"Attempt {attempt+1} failed with exception: {e}. Retrying...")
    print("All attempts failed. Returning default plan.")
    return default, json.dumps(default)

    
def check_plan_system(task_name, next_planned_step, tools_all):
    prompt = f"""
    You are the most authoritative cardiology expert.

    Your role:
    - After each step, carefully review **all previous steps** and **all tool results**.
    - Assess whether the current evidence is sufficient to provide a final, clear, and evidence-based diagnosis for the task.
    - If YES, provide the final diagnosis immediately. If NO, summarize what has been obtained so far and explain what additional information is still needed.
    - Make sure to integrate multiple sources** (labs, ECG, echocardiogram, HFLabEcgEchoExpert) for a balanced judgment. Never override prior assessments based solely on one source.

    Output requirements:
    Return a single valid JSON object in the following format:

    {{
        "conclusion": "<one or two sentences>",
        "answer": <a value between 0 and 1 representing the predicted probability of {task_name}>,
        "action": "stop" or "continue",
        "next_step": "<If continuing **with the original planned next step {next_planned_step}**, set 'next_step' to **null**. If proposing a new step or skipping to a different step in the original plan, provide it as a valid JSON object with: \n"
        "    - 'step': a clear description of the next task to be performed,\n"
        "    - 'tools_names': a list of tool names from the available resources/tools to be used in this step (choose from {tools_all}).>"
    }}
    IMPORTANT: Return "stop" only if you are absolutely certain the conclusion is definitive and no additional analysis is necessary.
    """
    return prompt