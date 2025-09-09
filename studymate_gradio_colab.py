# StudyMate - AI Academic Assistant for Google Colab
# Uses IBM Granite models from Hugging Face with Gradio interface

# Install required packages (run this cell first in Colab)
"""
!pip install gradio pymupdf faiss-cpu sentence-transformers transformers torch accelerate huggingface_hub
"""

import gradio as gr
import fitz  # PyMuPDF
import faiss
import numpy as np
import os
import pickle
import json
import re
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from huggingface_hub import InferenceClient
import torch
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
import warnings
warnings.filterwarnings('ignore')

# Configuration
HUGGINGFACE_API_KEY = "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"
GRANITE_MODEL = "ibm-granite/granite-3.2-2b-instruct"  # IBM Granite model

@dataclass
class DocumentChunk:
    text: str
    source: str
    page: int
    chunk_id: int
    embedding: Optional[np.ndarray] = None

class StudyMateCore:
    def __init__(self):
        """Initialize StudyMate with IBM Granite model and embedding model"""
        print("🚀 Initializing StudyMate...")
        
        # Initialize embedding model (lightweight for Colab)
        print("📊 Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize IBM Granite model via Hugging Face API
        print("🧠 Connecting to IBM Granite model...")
        self.hf_client = InferenceClient(
            model=GRANITE_MODEL,
            token=HUGGINGFACE_API_KEY
        )
        
        # Initialize tokenizer for local processing
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                GRANITE_MODEL,
                token=HUGGINGFACE_API_KEY,
                trust_remote_code=True
            )
        except Exception as e:
            print(f"⚠️ Could not load tokenizer locally: {e}")
            self.tokenizer = None
        
        # Document storage
        self.chunks = []
        self.embeddings = None
        self.faiss_index = None
        self.document_metadata = {}
        
        print("✅ StudyMate initialized successfully!")
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text from PDF file using PyMuPDF"""
        try:
            doc = fitz.open(pdf_path)
            filename = os.path.basename(pdf_path)
            
            pages_text = []
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                # Clean and preprocess text
                text = self.clean_text(text)
                
                if text.strip() and len(text) > 50:  # Only add meaningful pages
                    pages_text.append({
                        'text': text,
                        'page': page_num + 1,
                        'source': filename
                    })
            
            doc.close()
            return pages_text
        
        except Exception as e:
            print(f"❌ Error extracting text from {pdf_path}: {str(e)}")
            return []
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess extracted text"""
        # Remove extra whitespace and line breaks
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page headers/footers (basic heuristic)
        lines = text.split('\n')
        if len(lines) > 3:
            # Remove very short lines that might be headers/footers
            lines = [line for line in lines if len(line.strip()) > 10]
        
        return '\n'.join(lines).strip()
    
    def chunk_text(self, text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks optimized for academic content"""
        # Try to split by paragraphs first
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            if len(current_chunk) + len(paragraph) <= chunk_size:
                current_chunk += paragraph + "\n\n"
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = paragraph + "\n\n"
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # If chunks are too large, split by sentences
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > chunk_size:
                sentences = re.split(r'(?<=[.!?])\s+', chunk)
                temp_chunk = ""
                
                for sentence in sentences:
                    if len(temp_chunk) + len(sentence) <= chunk_size:
                        temp_chunk += sentence + " "
                    else:
                        if temp_chunk.strip():
                            final_chunks.append(temp_chunk.strip())
                        temp_chunk = sentence + " "
                
                if temp_chunk.strip():
                    final_chunks.append(temp_chunk.strip())
            else:
                final_chunks.append(chunk)
        
        return [chunk for chunk in final_chunks if len(chunk.strip()) > 30]
    
    def process_documents(self, pdf_files: List[str]) -> Tuple[bool, str]:
        """Process uploaded PDFs and create searchable chunks"""
        if not pdf_files:
            return False, "No PDF files provided"
        
        self.chunks = []
        all_texts = []
        total_pages = 0
        
        status_messages = []
        
        for pdf_file in pdf_files:
            try:
                filename = os.path.basename(pdf_file)
                status_messages.append(f"📖 Processing {filename}...")
                
                pages_text = self.extract_text_from_pdf(pdf_file)
                
                if not pages_text:
                    status_messages.append(f"⚠️ No text extracted from {filename}")
                    continue
                
                doc_chunks = 0
                for page_info in pages_text:
                    text_chunks = self.chunk_text(page_info['text'])
                    
                    for chunk_idx, chunk in enumerate(text_chunks):
                        chunk_obj = DocumentChunk(
                            text=chunk,
                            source=page_info['source'],
                            page=page_info['page'],
                            chunk_id=len(self.chunks)
                        )
                        self.chunks.append(chunk_obj)
                        all_texts.append(chunk)
                        doc_chunks += 1
                
                total_pages += len(pages_text)
                status_messages.append(f"✅ {filename}: {doc_chunks} chunks from {len(pages_text)} pages")
                
            except Exception as e:
                status_messages.append(f"❌ Error processing {filename}: {str(e)}")
                continue
        
        if not all_texts:
            return False, "No text content found in the uploaded PDFs"
        
        # Generate embeddings
        status_messages.append("🔄 Generating embeddings...")
        try:
            self.embeddings = self.embedding_model.encode(
                all_texts, 
                show_progress_bar=True,
                batch_size=32
            )
        except Exception as e:
            return False, f"Error generating embeddings: {str(e)}"
        
        # Create FAISS index
        status_messages.append("🔍 Building search index...")
        try:
            dimension = self.embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for similarity
            
            # Normalize embeddings for cosine similarity
            embeddings_norm = self.embeddings.astype(np.float32)
            faiss.normalize_L2(embeddings_norm)
            self.faiss_index.add(embeddings_norm)
            
        except Exception as e:
            return False, f"Error building search index: {str(e)}"
        
        # Store metadata
        self.document_metadata = {
            'total_chunks': len(self.chunks),
            'total_documents': len(pdf_files),
            'total_pages': total_pages,
            'processed_files': [os.path.basename(f) for f in pdf_files]
        }
        
        final_message = f"""
📚 **Processing Complete!**
- Documents: {len(pdf_files)}
- Total pages: {total_pages}
- Text chunks: {len(self.chunks)}
- Ready for questions!

{chr(10).join(status_messages)}
        """
        
        return True, final_message
    
    def search_relevant_chunks(self, query: str, top_k: int = 5) -> List[Tuple[DocumentChunk, float]]:
        """Search for most relevant chunks using semantic similarity"""
        if self.faiss_index is None or not self.chunks:
            return []
        
        try:
            # Encode query
            query_embedding = self.embedding_model.encode([query])
            query_norm = query_embedding.astype(np.float32)
            faiss.normalize_L2(query_norm)
            
            # Search
            scores, indices = self.faiss_index.search(query_norm, min(top_k, len(self.chunks)))
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.chunks) and score > 0.1:  # Minimum relevance threshold
                    results.append((self.chunks[idx], float(score)))
            
            return results
        
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def generate_answer_granite(self, question: str, context_chunks: List[DocumentChunk]) -> str:
        """Generate answer using IBM Granite model via Hugging Face"""
        if not context_chunks:
            return "I couldn't find relevant information in the uploaded documents to answer your question. Please make sure you've uploaded relevant academic materials."
        
        # Prepare context (limit to avoid token limits)
        context_parts = []
        total_length = 0
        max_context_length = 2000  # Conservative limit for API
        
        for chunk in context_chunks[:3]:  # Use top 3 most relevant chunks
            chunk_text = f"[Source: {chunk.source}, Page {chunk.page}]\n{chunk.text}\n"
            if total_length + len(chunk_text) < max_context_length:
                context_parts.append(chunk_text)
                total_length += len(chunk_text)
            else:
                break
        
        context = "\n".join(context_parts)
        
        # Create optimized prompt for IBM Granite
        prompt = f"""You are StudyMate, an AI academic assistant helping students understand their study materials.

Context from student's documents:
{context}

Student Question: {question}

Instructions:
- Answer based strictly on the provided context
- Be clear, concise, and academically helpful
- Reference sources when possible (document name and page)
- If context is insufficient, say so clearly
- Focus on educational value

Answer:"""
        
        try:
            # Use Hugging Face Inference API
            response = self.hf_client.text_generation(
                prompt,
                max_new_tokens=400,
                temperature=0.1,
                do_sample=False,
                repetition_penalty=1.1,
                return_full_text=False
            )
            
            # Clean up the response
            answer = response.strip()
            
            # Add source references
            sources = list(set([f"{chunk.source} (p.{chunk.page})" for chunk in context_chunks]))
            if sources:
                answer += f"\n\n**Sources:** {', '.join(sources[:3])}"
            
            return answer
            
        except Exception as e:
            print(f"Granite API error: {e}")
            # Fallback response
            return self.generate_fallback_answer(question, context_chunks)
    
    def generate_fallback_answer(self, question: str, context_chunks: List[DocumentChunk]) -> str:
        """Generate a simple fallback answer when API fails"""
        if not context_chunks:
            return "No relevant information found in the uploaded documents."
        
        # Extract key information from context
        context_preview = "\n\n".join([
            f"**From {chunk.source} (Page {chunk.page}):**\n{chunk.text[:300]}..."
            for chunk in context_chunks[:2]
        ])
        
        sources = [f"{chunk.source} (p.{chunk.page})" for chunk in context_chunks]
        
        fallback_answer = f"""Based on your uploaded documents, here's the relevant information I found for: "{question}"

{context_preview}

**Sources:** {', '.join(sources[:3])}

*Note: This is a simplified response. The AI model may be temporarily unavailable.*"""
        
        return fallback_answer
    
    def ask_question(self, question: str) -> Tuple[str, List[Dict]]:
        """Main method to process questions and generate answers"""
        if not self.chunks:
            return ("Please upload and process PDF documents first before asking questions.", [])
        
        if not question.strip():
            return ("Please enter a question about your study materials.", [])
        
        # Search for relevant chunks
        relevant_chunks = self.search_relevant_chunks(question, top_k=5)
        
        if not relevant_chunks:
            return ("I couldn't find relevant information in your documents to answer this question. Try rephrasing or asking about different topics covered in your materials.", [])
        
        # Extract chunks for answer generation
        chunks = [chunk for chunk, score in relevant_chunks]
        
        # Generate answer using IBM Granite
        answer = self.generate_answer_granite(question, chunks)
        
        # Prepare source information for display
        sources = []
        for chunk, score in relevant_chunks:
            sources.append({
                'source': chunk.source,
                'page': chunk.page,
                'relevance_score': round(score, 3),
                'text_preview': chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            })
        
        return answer, sources

# Global StudyMate instance
studymate = StudyMateCore()

def process_pdfs(files):
    """Process uploaded PDF files"""
    if not files:
        return "Please upload at least one PDF file.", ""
    
    file_paths = [f.name for f in files]
    success, message = studymate.process_documents(file_paths)
    
    if success:
        return message, "✅ Documents processed successfully! You can now ask questions."
    else:
        return f"❌ Error processing documents: {message}", ""

def answer_question(question, history):
    """Handle question answering with chat history"""
    if not question.strip():
        return history, ""
    
    # Get answer from StudyMate
    answer, sources = studymate.ask_question(question)
    
    # Format sources for display
    if sources:
        source_text = "\n\n**📚 Sources:**\n"
        for source in sources[:3]:  # Show top 3 sources
            source_text += f"- {source['source']} (Page {source['page']}) - Relevance: {source['relevance_score']}\n"
        answer += source_text
    
    # Add to chat history
    history.append((question, answer))
    
    return history, ""

def clear_chat():
    """Clear chat history"""
    return []

def get_document_info():
    """Get information about processed documents"""
    if not studymate.chunks:
        return "No documents processed yet."
    
    info = f"""
📊 **Document Statistics:**
- Documents: {studymate.document_metadata.get('total_documents', 0)}
- Pages: {studymate.document_metadata.get('total_pages', 0)}
- Text chunks: {studymate.document_metadata.get('total_chunks', 0)}

📚 **Processed Files:**
{chr(10).join('- ' + f for f in studymate.document_metadata.get('processed_files', []))}
    """
    return info

# Gradio Interface
def create_interface():
    """Create the Gradio interface"""
    
    with gr.Blocks(
        theme=gr.themes.Soft(primary_hue="blue"),
        title="StudyMate - AI Academic Assistant"
    ) as demo:
        
        # Header
        gr.Markdown("""
        # 📚 StudyMate - AI Academic Assistant
        ### Upload your PDFs and chat with your study materials using IBM Granite AI!
        
        **Features:**
        - 🔍 Semantic search through your documents
        - 🤖 IBM Granite AI for intelligent responses  
        - 📖 Source referencing and page numbers
        - 💬 Conversational interface
        """)
        
        with gr.Tab("📁 Document Upload"):
            gr.Markdown("### Upload Your Academic PDFs")
            
            with gr.Row():
                with gr.Column():
                    file_upload = gr.File(
                        file_count="multiple",
                        file_types=[".pdf"],
                        label="Upload PDF Documents",
                        height=200
                    )
                    process_btn = gr.Button(
                        "🔄 Process Documents",
                        variant="primary",
                        size="lg"
                    )
                
                with gr.Column():
                    processing_output = gr.Textbox(
                        label="Processing Status",
                        lines=10,
                        interactive=False
                    )
                    processing_status = gr.Textbox(
                        label="Status",
                        interactive=False,
                        visible=False
                    )
            
            # Document info
            doc_info_btn = gr.Button("📊 Show Document Info")
            doc_info_output = gr.Textbox(
                label="Document Information",
                lines=8,
                interactive=False
            )
        
        with gr.Tab("💬 Chat with Your Documents"):
            gr.Markdown("### Ask Questions About Your Study Materials")
            
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="StudyMate Assistant",
                        height=500,
                        show_label=True,
                        bubble_full_width=False
                    )
                    
                    with gr.Row():
                        question_input = gr.Textbox(
                            label="Ask a question",
                            placeholder="e.g., What are the main concepts in Chapter 3?",
                            lines=2,
                            scale=4
                        )
                        ask_btn = gr.Button("🔍 Ask", variant="primary", scale=1)
                    
                    clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
                
                with gr.Column(scale=1):
                    gr.Markdown("### 💡 Tips for Better Results")
                    gr.Markdown("""
                    - **Be specific**: Ask about particular topics, chapters, or concepts
                    - **Use context**: Reference specific documents or sections
                    - **Ask follow-ups**: Build on previous answers
                    - **Try variations**: Rephrase if you don't get good results
                    
                    ### 🎯 Example Questions
                    - "What is the definition of X in document Y?"
                    - "Summarize the key points from Chapter 3"
                    - "What are the differences between A and B?"
                    - "Explain the methodology used in this research"
                    """)
        
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
            ## About StudyMate
            
            StudyMate is an AI-powered academic assistant that helps students interact with their study materials through natural language conversations.
            
            ### 🔧 Technical Details
            - **AI Model**: IBM Granite 3.2-2B-Instruct via Hugging Face
            - **Embedding Model**: SentenceTransformers all-MiniLM-L6-v2
            - **Search**: FAISS vector similarity search
            - **PDF Processing**: PyMuPDF for high-quality text extraction
            
            ### 🚀 Features
            - **Semantic Search**: Find relevant content using meaning, not just keywords
            - **Source Attribution**: Every answer includes page and document references
            - **Multi-document Support**: Upload and search across multiple PDFs
            - **Conversational Interface**: Ask follow-up questions naturally
            
            ### 📝 Usage Tips
            1. Upload clear, text-based PDFs (scanned images may not work well)
            2. Wait for processing to complete before asking questions
            3. Ask specific questions for better, more focused answers
            4. Use the source references to verify information
            
            ### 🔒 Privacy
            - Documents are processed locally in your session
            - No data is permanently stored
            - IBM Granite API is used only for answer generation
            """)
        
        # Event handlers
        process_btn.click(
            fn=process_pdfs,
            inputs=[file_upload],
            outputs=[processing_output, processing_status]
        )
        
        ask_btn.click(
            fn=answer_question,
            inputs=[question_input, chatbot],
            outputs=[chatbot, question_input]
        )
        
        question_input.submit(
            fn=answer_question,
            inputs=[question_input, chatbot],
            outputs=[chatbot, question_input]
        )
        
        clear_btn.click(
            fn=clear_chat,
            outputs=[chatbot]
        )
        
        doc_info_btn.click(
            fn=get_document_info,
            outputs=[doc_info_output]
        )
        
        return demo

# Launch the interface
if __name__ == "__main__":
    print("🚀 Starting StudyMate...")
    interface = create_interface()
    
    # Launch with public sharing for Colab
    interface.launch(
        share=True,  # Creates public URL for Colab
        server_name="0.0.0.0",  # Listen on all interfaces
        server_port=7860,  # Default Gradio port
        show_error=True,
        debug=True
    )