import streamlit as st
import pdfplumber
import re
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="AI Notes Summarizer & Flashcards",
    page_icon="📘",
    layout="wide"
)

# ============================================================
# LOAD LOCAL MODELS - FIXED VERSION
# ============================================================
@st.cache_resource
def load_models():
    try:
        # Model paths - using correct path format
        PEGASUS_PATH = r"G:\Python-AI-Projects\Notes-AI\models\pegasus-large"
        FLAN_PATH = r"G:\Python-AI-Projects\Notes-AI\models\flan-t5-large"
        
        # Check if paths exist
        if not os.path.exists(PEGASUS_PATH):
            st.error(f"❌ Pegasus model path not found: {PEGASUS_PATH}")
            return None, None
        if not os.path.exists(FLAN_PATH):
            st.error(f"❌ FLAN-T5 model path not found: {FLAN_PATH}")
            return None, None

        st.info("🔄 Loading Pegasus model for summarization...")
        
        # Load Pegasus model
        try:
            peg_tokenizer = AutoTokenizer.from_pretrained(PEGASUS_PATH, local_files_only=True)
            peg_model = AutoModelForSeq2SeqLM.from_pretrained(
                PEGASUS_PATH, 
                local_files_only=True,
                torch_dtype="auto"  # Add this for better compatibility
            )
            summarizer = pipeline(
                "summarization",
                model=peg_model,
                tokenizer=peg_tokenizer,
                device=-1  # Use CPU
            )
            st.success("✅ Pegasus model loaded successfully!")
        except Exception as e:
            st.error(f"❌ Error loading Pegasus model: {e}")
            return None, None

        st.info("🔄 Loading FLAN-T5 model for generation...")
        
        # Load FLAN-T5 model
        try:
            flan_tokenizer = AutoTokenizer.from_pretrained(FLAN_PATH, local_files_only=True)
            flan_model = AutoModelForSeq2SeqLM.from_pretrained(
                FLAN_PATH, 
                local_files_only=True,
                torch_dtype="auto"  # Add this for better compatibility
            )
            generator = pipeline(
                "text2text-generation",
                model=flan_model,
                tokenizer=flan_tokenizer,
                device=-1  # Use CPU
            )
            st.success("✅ FLAN-T5 model loaded successfully!")
        except Exception as e:
            st.error(f"❌ Error loading FLAN-T5 model: {e}")
            return None, None

        return summarizer, generator
        
    except Exception as e:
        st.error(f"❌ Unexpected error loading models: {str(e)}")
        return None, None

# ============================================================
# PDF TEXT EXTRACTION
# ============================================================
def extract_pdf_text(file):
    text = ""
    try:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                p = page.extract_text()
                if p:
                    text += p + "\n"
        return text.strip()
    except Exception as e:
        st.error(f"Error extracting PDF text: {str(e)}")
        return ""

# ============================================================
# TEXT PROCESSING FUNCTIONS
# ============================================================
def clean(text):
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\b\d{5,}\b", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def chunk_text(text, max_chars=1200):  # Reduced for better performance
    sentences = text.split('. ')
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) < max_chars:
            current_chunk += sentence + ". "
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence + ". "
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

# ============================================================
# GENERATION FUNCTIONS
# ============================================================
def generate_summary(text, summarizer):
    if not text.strip():
        return "No text available for summarization."
    
    try:
        chunks = chunk_text(text)
        if not chunks:
            return "Text too short for summarization."
            
        summary_parts = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, chunk in enumerate(chunks):
            status_text.text(f"📝 Summarizing chunk {i+1}/{len(chunks)}...")
            progress_bar.progress((i + 1) / len(chunks))
            
            # Summarize the chunk
            result = summarizer(
                chunk,
                max_length=150,
                min_length=50,
                do_sample=False,
                truncation=True
            )
            summary_text = result[0]['summary_text']
            summary_parts.append(f"### Part {i+1}\n{summary_text}")
        
        progress_bar.empty()
        status_text.empty()
        return "\n\n".join(summary_parts)
        
    except Exception as e:
        st.error(f"Error during summarization: {str(e)}")
        return f"Summary generation failed: {str(e)}"

def generate_flashcards(text, generator, num_cards=8):
    if not text.strip():
        return "No text available for flashcard generation."
    
    try:
        # Use a shorter text for flashcard generation
        short_text = text[:2500]
        
        prompt = f"""Based on the following text, create exactly {num_cards} educational flashcards.

Text: {short_text}

Format each flashcard as:
Q1: [clear question]
A1: [concise answer]
Q2: [clear question] 
A2: [concise answer]
... continue this pattern for all {num_cards} flashcards.

Make sure questions test understanding and answers are informative.
"""
        with st.spinner(f"🔄 Generating {num_cards} flashcards..."):
            result = generator(
                prompt,
                max_new_tokens=600,
                temperature=0.4,
                do_sample=True,
                truncation=True
            )
        generated_text = result[0]['generated_text']
        return clean(generated_text)
        
    except Exception as e:
        st.error(f"Error generating flashcards: {str(e)}")
        return f"Flashcard generation failed: {str(e)}"

# ============================================================
# DISPLAY FLASHCARDS NICELY
# ============================================================
def display_flashcards(card_text):
    """Parse and display flashcards in a nicer format"""
    cards = []
    lines = card_text.split('\n')
    
    current_q = ""
    current_a = ""
    
    for line in lines:
        line = line.strip()
        # Handle Q1:, Q2: format
        if re.match(r'^Q\d+:', line):
            if current_q and current_a:
                cards.append((current_q, current_a))
            parts = line.split(':', 1)
            if len(parts) > 1:
                current_q = parts[1].strip()
                current_a = ""
        # Handle A1:, A2: format
        elif re.match(r'^A\d+:', line):
            parts = line.split(':', 1)
            if len(parts) > 1:
                current_a = parts[1].strip()
    
    # Don't forget the last card
    if current_q and current_a:
        cards.append((current_q, current_a))
    
    # Display flashcards
    if cards:
        st.subheader("🎓 Interactive Flashcards")
        for i, (question, answer) in enumerate(cards):
            with st.expander(f"Card {i+1}: {question}"):
                st.write(f"**Answer:** {answer}")
        return len(cards)
    else:
        st.warning("Could not parse flashcards in the expected format.")
        return 0

# ============================================================
# MAIN APP
# ============================================================
def main():
    st.title("📘 AI Notes Summarizer & Flashcards Generator")
    st.markdown("Transform your PDF notes into concise summaries and interactive flashcards using AI!")
    
    # Sidebar settings
    st.sidebar.header("⚙️ Settings")
    max_summary_length = st.sidebar.slider("Max summary length", 80, 300, 150)
    min_summary_length = st.sidebar.slider("Min summary length", 30, 100, 50)
    num_flashcards = st.sidebar.slider("Number of flashcards", 4, 12, 8)
    
    # Load models
    if 'models_loaded' not in st.session_state:
        with st.spinner("🔄 Loading AI models from local storage... This may take a few minutes."):
            summarizer, generator = load_models()
            st.session_state.summarizer = summarizer
            st.session_state.generator = generator
            st.session_state.models_loaded = True
    
    # Show model status
    if st.session_state.summarizer is None or st.session_state.generator is None:
        st.error("""
        ❌ Models failed to load. 
        
        **Troubleshooting steps:**
        1. Make sure all model files are complete
        2. Check if you have enough RAM (these are large models)
        3. Try restarting the app
        """)
        
        if st.button("🔄 Retry Loading Models"):
            st.cache_resource.clear()
            st.session_state.models_loaded = False
            st.rerun()
        return
    else:
        st.sidebar.success("✅ Models loaded and ready!")

    # File upload
    uploaded_file = st.file_uploader("Upload PDF Notes", type=["pdf"])
    
    if uploaded_file:
        # Extract text
        with st.spinner("📄 Extracting text from PDF..."):
            text = extract_pdf_text(uploaded_file)
            text = clean(text)
        
        if not text:
            st.error("No text could be extracted from the PDF. Please try another file.")
            return
        
        # Show text preview
        st.subheader("📄 Extracted Text Preview")
        with st.expander("View extracted text"):
            preview_text = text[:1500] + "\n\n...(trimmed for preview)..." if len(text) > 1500 else text
            st.text_area("Extracted Text", preview_text, height=300, label_visibility="collapsed")
        
        # Generation buttons
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🚀 Generate Summary", use_container_width=True, type="primary"):
                with st.spinner("Creating summary... This may take a few minutes."):
                    summary = generate_summary(text, st.session_state.summarizer)
                    st.session_state.summary = summary
        
        with col2:
            if st.button("🎓 Generate Flashcards", use_container_width=True, type="secondary"):
                with st.spinner("Creating flashcards... This may take a minute."):
                    flashcards = generate_flashcards(text, st.session_state.generator, num_flashcards)
                    st.session_state.flashcards = flashcards
        
        # Display results
        if 'summary' in st.session_state and st.session_state.summary:
            st.subheader("📋 AI Summary")
            st.markdown(st.session_state.summary)
        
        if 'flashcards' in st.session_state and st.session_state.flashcards:
            st.subheader("🎓 Generated Flashcards")
            num_cards_displayed = display_flashcards(st.session_state.flashcards)
            
            # Show raw format too
            with st.expander("View raw flashcard text"):
                st.text(st.session_state.flashcards)
                
            if num_cards_displayed < num_flashcards:
                st.warning(f"Generated {num_cards_displayed} flashcards out of requested {num_flashcards}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**Models used:** Pegasus-Large (Summarization) + FLAN-T5-Large (Generation) | "
        "Built with Streamlit & Transformers"
    )

if __name__ == "__main__":
    main()