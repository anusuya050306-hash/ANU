# ============================================================================
# CELL 1: Install Required Packages
# Run this cell first in Google Colab
# ============================================================================

!pip install gradio PyMuPDF sentence-transformers faiss-cpu transformers torch accelerate bitsandbytes

# ============================================================================
# CELL 2: Import Libraries and Setup
# ============================================================================

import os
import gradio as gr
import fitz  # PyMuPDF
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import re
from typing import List, Tuple, Dict
import tempfile
import logging
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

print("✅ All libraries imported successfully!")

# ============================================================================
# CELL 3: StudyMate Class Definition
# ============================================================================

class StudyMate:
    def __init__(self, hf_token: str):
        """Initialize StudyMate with Hugging Face token for IBM Granite model."""
        self.hf_token = hf_token
        self.embeddings_model = None
        self.granite_model = None
        self.granite_tokenizer = None
        self.faiss_index = None
        self.text_chunks = []
        self.chunk_metadata = []
        
        # Initialize models
        self._load_models()
        
    def _load_models(self):
        """Load the embedding model and IBM Granite model from Hugging Face."""
        try:
            # Load sentence transformer for embeddings
            print("🔄 Loading embedding model...")
            self.embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("✅ Embedding model loaded!")
            
            # Load IBM Granite model from Hugging Face
            print("🔄 Loading IBM Granite model...")
            model_name = "ibm-granite/granite-3b-code-instruct"
            
            self.granite_tokenizer = AutoTokenizer.from_pretrained(
                model_name, 
                token=self.hf_token,
                trust_remote_code=True
            )
            
            self.granite_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                token=self.hf_token,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                load_in_8bit=True  # For memory efficiency in Colab
            )
            
            # Set padding token
            if self.granite_tokenizer.pad_token is None:
                self.granite_tokenizer.pad_token = self.granite_tokenizer.eos_token
                
            print("✅ IBM Granite model loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading models: {str(e)}")
            raise e
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text from PDF with metadata."""
        try:
            doc = fitz.open(pdf_path)
            text_chunks = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                if text.strip():  # Only add non-empty pages
                    # Clean the text
                    text = re.sub(r'\s+', ' ', text.strip())
                    text_chunks.append({
                        'text': text,
                        'page': page_num + 1,
                        'source': os.path.basename(pdf_path)
                    })
            
            doc.close()
            print(f"📄 Extracted {len(text_chunks)} pages from {os.path.basename(pdf_path)}")
            return text_chunks
            
        except Exception as e:
            print(f"❌ Error extracting text from PDF: {str(e)}")
            return []
    
    def chunk_text(self, text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
        """Split text into overlapping chunks."""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Find the last sentence ending before chunk_size
                last_period = text.rfind('.', start, end)
                last_newline = text.rfind('\n', start, end)
                last_space = text.rfind(' ', start, end)
                
                break_point = max(last_period, last_newline, last_space)
                
                if break_point > start + chunk_size // 3:
                    end = break_point + 1
            
            chunk = text[start:end].strip()
            if chunk and len(chunk) > 50:  # Only add substantial chunks
                chunks.append(chunk)
            
            start = end - overlap if end < len(text) else len(text)
            
        return chunks
    
    def preprocess_documents(self, pdf_files: List[str]) -> str:
        """Process uploaded PDFs and create searchable index."""
        try:
            self.text_chunks = []
            self.chunk_metadata = []
            
            if not pdf_files:
                return "❌ No PDF files provided."
            
            total_files = len(pdf_files)
            processed_files = 0
            
            for pdf_file in pdf_files:
                print(f"🔄 Processing: {os.path.basename(pdf_file)}")
                
                # Extract text from PDF
                pages = self.extract_text_from_pdf(pdf_file)
                
                if not pages:
                    continue
                
                for page_data in pages:
                    # Chunk the text from each page
                    chunks = self.chunk_text(page_data['text'])
                    
                    for i, chunk in enumerate(chunks):
                        self.text_chunks.append(chunk)
                        self.chunk_metadata.append({
                            'source': page_data['source'],
                            'page': page_data['page'],
                            'chunk_id': i
                        })
                
                processed_files += 1
            
            if not self.text_chunks:
                return "❌ No text found in the uploaded PDFs. Please check your files."
            
            # Create embeddings
            print("🔄 Creating embeddings...")
            embeddings = self.embeddings_model.encode(self.text_chunks, show_progress_bar=True)
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for similarity
            
            # Normalize embeddings for cosine similarity
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
            self.faiss_index.add(embeddings.astype('float32'))
            
            print(f"✅ Successfully created index with {len(self.text_chunks)} chunks")
            return f"✅ Successfully processed {processed_files}/{total_files} PDF(s) with {len(self.text_chunks)} text chunks ready for questions!"
            
        except Exception as e:
            print(f"❌ Error in preprocessing: {str(e)}")
            return f"❌ Error processing documents: {str(e)}"
    
    def retrieve_relevant_chunks(self, query: str, top_k: int = 5) -> List[Tuple[str, Dict, float]]:
        """Retrieve most relevant text chunks for a query."""
        if self.faiss_index is None:
            return []
        
        try:
            # Create query embedding
            query_embedding = self.embeddings_model.encode([query])
            query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
            
            # Search in FAISS index
            scores, indices = self.faiss_index.search(query_embedding.astype('float32'), top_k)
            
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self.text_chunks) and score > 0.1:  # Filter low relevance
                    results.append((
                        self.text_chunks[idx],
                        self.chunk_metadata[idx],
                        float(score)
                    ))
            
            return results
            
        except Exception as e:
            print(f"❌ Error in retrieval: {str(e)}")
            return []
    
    def generate_answer(self, query: str, context_chunks: List[Tuple[str, Dict, float]]) -> str:
        """Generate answer using IBM Granite model."""
        try:
            if not context_chunks:
                return "I couldn't find relevant information in the uploaded documents to answer your question. Please try rephrasing your question or check if the information exists in your documents."
            
            # Prepare context from top 3 most relevant chunks
            context_texts = [chunk[0] for chunk in context_chunks[:3]]
            context = "\n\n---\n\n".join(context_texts)
            
            # Create prompt for IBM Granite
            prompt = f"""You are an expert academic assistant. Based on the provided context from academic documents, answer the question comprehensively and accurately. Use only information from the context provided.

CONTEXT:
{context}

QUESTION: {query}

ANSWER (be detailed and comprehensive):"""

            # Tokenize input with proper truncation
            inputs = self.granite_tokenizer(
                prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=1800,
                padding=True
            )
            
            # Move to device
            if torch.cuda.is_available():
                inputs = {k: v.to(self.granite_model.device) for k, v in inputs.items()}
            
            # Generate response
            with torch.no_grad():
                outputs = self.granite_model.generate(
                    **inputs,
                    max_new_tokens=400,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.granite_tokenizer.pad_token_id,
                    eos_token_id=self.granite_tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            # Decode response
            full_response = self.granite_tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the answer part
            answer_start = full_response.find("ANSWER (be detailed and comprehensive):")
            if answer_start != -1:
                answer = full_response[answer_start + len("ANSWER (be detailed and comprehensive):"):].strip()
            else:
                answer = full_response[len(prompt):].strip()
            
            # Clean up the answer
            answer = answer.replace("ANSWER:", "").strip()
            
            if not answer or len(answer) < 20:
                answer = "I found relevant information but couldn't generate a complete answer. Please try rephrasing your question."
            
            # Add source information
            sources = []
            seen_sources = set()
            for _, metadata, score in context_chunks[:3]:
                source_key = f"{metadata['source']}_page_{metadata['page']}"
                if source_key not in seen_sources:
                    source_info = f"📄 **{metadata['source']}** (Page {metadata['page']}) - Relevance: {score:.3f}"
                    sources.append(source_info)
                    seen_sources.add(source_key)
            
            final_answer = f"{answer}\n\n---\n\n**📚 Sources:**\n" + "\n".join(sources)
            
            return final_answer
            
        except Exception as e:
            print(f"❌ Error generating answer: {str(e)}")
            return f"Error generating answer: {str(e)}"
    
    def answer_question(self, query: str) -> str:
        """Main function to answer a question."""
        if not query.strip():
            return "❓ Please enter a question."
        
        if self.faiss_index is None:
            return "📚 Please upload and process PDF documents first before asking questions."
        
        print(f"🔍 Searching for: {query}")
        
        # Retrieve relevant chunks
        relevant_chunks = self.retrieve_relevant_chunks(query)
        
        if not relevant_chunks:
            return "🔍 No relevant information found in the documents for your question. Try rephrasing or asking about different topics covered in your PDFs."
        
        print(f"📋 Found {len(relevant_chunks)} relevant chunks")
        
        # Generate answer
        answer = self.generate_answer(query, relevant_chunks)
        
        return answer

# ============================================================================
# CELL 4: Gradio Interface Setup
# ============================================================================

def create_studymate_interface(hf_token: str):
    """Create Gradio interface for StudyMate."""
    
    # Initialize StudyMate
    studymate = StudyMate(hf_token)
    
    def process_pdfs(files):
        """Process uploaded PDF files."""
        if not files:
            return "❌ Please upload at least one PDF file."
        
        # Get file paths
        file_paths = [file.name for file in files]
        print(f"📁 Processing {len(file_paths)} files...")
        
        return studymate.preprocess_documents(file_paths)
    
    def ask_question(question):
        """Answer a question based on processed documents."""
        if not question.strip():
            return "❓ Please enter a question."
        
        return studymate.answer_question(question)
    
    # Create Gradio interface with custom CSS
    css = """
    .gradio-container {
        max-width: 1200px !important;
        margin: auto !important;
    }
    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .feature-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    """
    
    with gr.Blocks(title="StudyMate - AI Academic Assistant", css=css, theme=gr.themes.Soft()) as demo:
        
        gr.HTML("""
        <div class="main-header">
            <h1>📚 StudyMate - AI Academic Assistant</h1>
            <p>Upload your academic PDFs and get intelligent answers powered by IBM Granite AI</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📁 Step 1: Upload Documents")
                
                pdf_files = gr.File(
                    label="Upload PDF Files (Multiple files supported)",
                    file_count="multiple",
                    file_types=[".pdf"],
                    height=120
                )
                
                process_btn = gr.Button(
                    "🔄 Process PDFs", 
                    variant="primary", 
                    size="lg",
                    scale=1
                )
                
                processing_status = gr.Textbox(
                    label="📊 Processing Status",
                    interactive=False,
                    lines=4,
                    placeholder="Upload PDFs and click 'Process PDFs' to begin..."
                )
            
            with gr.Column(scale=2):
                gr.Markdown("### 💬 Step 2: Ask Questions")
                
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="Example: What is the main research question? Explain the methodology used in this study...",
                    lines=3,
                    max_lines=5
                )
                
                ask_btn = gr.Button(
                    "🤔 Get Answer", 
                    variant="secondary", 
                    size="lg"
                )
                
                answer_output = gr.Textbox(
                    label="📝 Answer with Sources",
                    lines=12,
                    max_lines=20,
                    interactive=False,
                    placeholder="Your answers will appear here with source references..."
                )
        
        # Instructions and examples
        with gr.Row():
            with gr.Column():
                gr.Markdown("""
                <div class="feature-box">
                <h3>💡 Example Questions:</h3>
                <ul>
                <li><strong>Research Focus:</strong> "What is the main research question addressed in this paper?"</li>
                <li><strong>Methods:</strong> "Describe the methodology and experimental design used"</li>
                <li><strong>Results:</strong> "What are the key findings and statistical results?"</li>
                <li><strong>Analysis:</strong> "What conclusions do the authors draw from their data?"</li>
                <li><strong>Context:</strong> "How does this work relate to previous research in the field?"</li>
                </ul>
                </div>
                """)
            
            with gr.Column():
                gr.Markdown("""
                <div class="feature-box">
                <h3>🚀 Features:</h3>
                <ul>
                <li><strong>Multi-PDF Support:</strong> Process multiple documents simultaneously</li>
                <li><strong>Semantic Search:</strong> Advanced AI-powered content retrieval</li>
                <li><strong>Source Attribution:</strong> Every answer includes page references</li>
                <li><strong>IBM Granite AI:</strong> Powered by cutting-edge language models</li>
                <li><strong>Academic Focus:</strong> Optimized for research papers and textbooks</li>
                </ul>
                </div>
                """)
        
        # Event handlers
        process_btn.click(
            fn=process_pdfs,
            inputs=[pdf_files],
            outputs=[processing_status]
        )
        
        ask_btn.click(
            fn=ask_question,
            inputs=[question_input],
            outputs=[answer_output]
        )
        
        # Allow Enter key to submit question
        question_input.submit(
            fn=ask_question,
            inputs=[question_input],
            outputs=[answer_output]
        )
    
    return demo

# ============================================================================
# CELL 5: Launch StudyMate
# ============================================================================

# Your Hugging Face token
HF_TOKEN = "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"

# Create and launch the interface
try:
    print("🚀 Launching StudyMate...")
    demo = create_studymate_interface(HF_TOKEN)
    demo.launch(
        share=True,          # Creates public link
        debug=True,          # Enable debug mode
        show_error=True,     # Show errors in interface
        server_port=7860,    # Default Gradio port
        height=800           # Interface height
    )
    
except Exception as e:
    print(f"❌ Error launching StudyMate: {e}")
    print("\n🔧 Troubleshooting:")
    print("1. Make sure all packages are installed correctly")
    print("2. Check your Hugging Face token is valid")
    print("3. Ensure you have sufficient GPU/RAM in Colab")
    print("4. Try restarting the runtime if needed")
