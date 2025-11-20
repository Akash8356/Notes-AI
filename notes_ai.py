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
# LOAD LOCAL MODELS
# ============================================================
@st.cache_resource
def load_models():
    try:
        # Model paths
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
                torch_dtype="auto"
            )
            summarizer = pipeline(
                "summarization",
                model=peg_model,
                tokenizer=peg_tokenizer,
                device=-1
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
                torch_dtype="auto"
            )
            generator = pipeline(
                "text2text-generation",
                model=flan_model,
                tokenizer=flan_tokenizer,
                device=-1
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

def chunk_text(text, max_chars=1200):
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
# IMPROVED FLASHCARD GENERATION WITH STEP-BY-STEP APPROACH
# ============================================================
def generate_flashcards_improved(text, generator, num_cards=8):
    if not text.strip():
        return "No text available for flashcard generation."
    
    try:
        # Use a shorter text for flashcard generation
        short_text = text[:1800]
        
        # SIMPLER, MORE DIRECT PROMPT
        prompt = f"""Create {num_cards} question-answer pairs from this text:

{short_text}

Format exactly like this for each pair:
Q1: [question here]
A1: [answer here]
Q2: [question here]
A2: [answer here]
Continue to Q{num_cards} and A{num_cards}.

Make questions clear and answers short."""
        
        with st.spinner(f"🔄 Generating {num_cards} flashcards..."):
            result = generator(
                prompt,
                max_new_tokens=1000,
                temperature=0.3,  # Lower temperature for more consistent output
                do_sample=True,
                truncation=True,
                num_beams=4,  # Use beam search for better quality
                early_stopping=True
            )
        generated_text = result[0]['generated_text']
        return clean(generated_text)
        
    except Exception as e:
        st.error(f"Error generating flashcards: {str(e)}")
        return f"Flashcard generation failed: {str(e)}"

# Alternative approach with multiple attempts
def generate_flashcards_with_fallback(text, generator, num_cards=8):
    """Try multiple prompt strategies"""
    strategies = [
        # Strategy 1: Simple direct format
        f"""Create {num_cards} flashcards from this text. Format: Q1: question A1: answer Q2: question A2: answer etc.

Text: {text[:1500]}

Flashcards:""",
        
        # Strategy 2: More structured
        f"""Based on the text below, generate {num_cards} educational question-answer pairs.

TEXT: {text[:1500]}

OUTPUT FORMAT:
Q1: [question]
A1: [answer]
Q2: [question] 
A2: [answer]
... up to Q{num_cards}

QUESTIONS:""",
        
        # Strategy 3: Even simpler
        f"""Make {num_cards} Q&A pairs from: {text[:1200]}

Q1:""",
    ]
    
    for i, prompt in enumerate(strategies):
        try:
            with st.spinner(f"🔄 Generating flashcards (attempt {i+1}/{len(strategies)})..."):
                result = generator(
                    prompt,
                    max_new_tokens=800,
                    temperature=0.4,
                    do_sample=True,
                    truncation=True
                )
            generated = result[0]['generated_text']
            
            # Check if we got any valid Q/A pairs
            if 'Q1:' in generated and 'A1:' in generated:
                return clean(generated)
                
        except Exception as e:
            continue
    
    return "Failed to generate proper flashcards after multiple attempts."

# ============================================================
# ROBUST FLASHCARD PARSING
# ============================================================
def parse_flashcards_robust(card_text):
    """Very robust parsing that handles various formats"""
    cards = []
    
    # Method 1: Look for Q1: ... A1: ... pattern
    q_pattern = r'Q(\d+):\s*(.*?)\s*(?=Q\d+:|A\d+:|$)'
    a_pattern = r'A(\d+):\s*(.*?)\s*(?=Q\d+:|A\d+:|$)'
    
    questions = re.findall(q_pattern, card_text, re.IGNORECASE | re.DOTALL)
    answers = re.findall(a_pattern, card_text, re.IGNORECASE | re.DOTALL)
    
    # Create dictionary for easy matching
    q_dict = {int(num): text.strip() for num, text in questions}
    a_dict = {int(num): text.strip() for num, text in answers}
    
    # Match questions with answers
    for num in sorted(set(q_dict.keys()) & set(a_dict.keys())):
        if q_dict[num] and a_dict[num]:
            cards.append((q_dict[num], a_dict[num]))
    
    if cards:
        return cards
    
    # Method 2: Line-by-line parsing with flexible patterns
    lines = [line.strip() for line in card_text.split('\n') if line.strip()]
    cards = []
    current_q = ""
    
    for line in lines:
        # Check if line is a question
        if (re.match(r'^(Q\d*|Question\s*\d*|\d+\.)\s*', line, re.IGNORECASE) and 
            not re.match(r'^(A|Answer)', line, re.IGNORECASE)):
            
            # Clean the question
            question = re.sub(r'^(Q\d*\s*|Question\s*\d*\s*|\d+\.\s*)', '', line, flags=re.IGNORECASE).strip()
            if question and len(question) > 5:  # Reasonable question length
                current_q = question
        
        # Check if line is an answer and we have a question
        elif current_q and (re.match(r'^(A\d*|Answer\s*\d*)', line, re.IGNORECASE) or 
                           (not re.match(r'^(Q|Question|\d+\.)', line, re.IGNORECASE) and len(line) < 200)):
            
            # Clean the answer
            answer = re.sub(r'^(A\d*\s*|Answer\s*\d*\s*)', '', line, flags=re.IGNORECASE).strip()
            if answer:
                cards.append((current_q, answer))
                current_q = ""
    
    return cards

# ============================================================
# MANUAL FLASHCARD GENERATION AS FALLBACK
# ============================================================
def generate_manual_flashcards(text, num_cards=8):
    """Generate flashcards manually if AI fails"""
    sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 20]
    
    if len(sentences) < num_cards:
        return []
    
    cards = []
    used_indices = set()
    
    for i in range(num_cards):
        # Find a suitable sentence
        for attempt in range(len(sentences)):
            idx = (i + attempt) % len(sentences)
            if idx not in used_indices:
                sentence = sentences[idx]
                words = sentence.split()
                
                if len(words) > 4:
                    # Create a simple question
                    if len(words) > 6:
                        question = f"What is {words[0]} {words[1]}...?"
                    else:
                        question = f"What is {sentence}?"
                    
                    answer = sentence
                    cards.append((question, answer))
                    used_indices.add(idx)
                    break
    
    return cards

# ============================================================
# DISPLAY FLASHCARDS
# ============================================================
def display_flashcards(card_text, original_text, num_requested):
    """Parse and display flashcards with multiple fallback methods"""
    
    # Try robust parsing first
    cards = parse_flashcards_robust(card_text)
    
    # If no cards found, try manual generation
    if not cards:
        st.warning("AI generation didn't produce proper format. Generating flashcards manually...")
        cards = generate_manual_flashcards(original_text, num_requested)
    
    if cards:
        st.subheader(f"🎓 Interactive Flashcards ({len(cards)} generated)")
        for i, (question, answer) in enumerate(cards):
            with st.expander(f"Card {i+1}: {question}"):
                st.write(f"**Answer:** {answer}")
        return len(cards)
    else:
        st.error("❌ Could not generate any flashcards.")
        st.text_area("Raw Model Output", card_text, height=200)
        return 0

# ============================================================
# GENERATE SUMMARY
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
    num_flashcards = st.sidebar.slider("Number of flashcards", 4, 12, 4)
    
    # Load models
    if 'models_loaded' not in st.session_state:
        with st.spinner("🔄 Loading AI models from local storage... This may take a few minutes."):
            summarizer, generator = load_models()
            st.session_state.summarizer = summarizer
            st.session_state.generator = generator
            st.session_state.models_loaded = True
    
    # Show model status
    if st.session_state.summarizer is None or st.session_state.generator is None:
        st.error("❌ Models failed to load.")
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
        
        # Store original text for fallback
        st.session_state.original_text = text
        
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
                    # Try improved generation first
                    flashcards = generate_flashcards_improved(text, st.session_state.generator, num_flashcards)
                    st.session_state.flashcards = flashcards
        
        # Display results
        if 'summary' in st.session_state and st.session_state.summary:
            st.subheader("📋 AI Summary")
            st.markdown(st.session_state.summary)
        
        if 'flashcards' in st.session_state and st.session_state.flashcards:
            num_cards_displayed = display_flashcards(
                st.session_state.flashcards, 
                st.session_state.original_text,
                num_flashcards
            )
            
    # Footer
    st.markdown("---")
    st.markdown(
    """
    <div style='text-align:center; font-size:18px; font-weight:bold;'>
        ✨ <span style="color:#ff0080;">𝓒𝓸𝓹𝔂𝓻𝓲𝓰𝓱𝓽 © 𝑲𝒉𝒂𝒏 𝑺𝒂𝒉𝒊𝒃𝒂</span> ✨  
        <br><br>
        <span style="color:#6a5acd;">🧠 Models Used:</span>  
        <b>Pegasus-Large</b> (Summarization) + <b>FLAN-T5-Large</b> (Generation)  
        <br>
        Built with ❤️ using <b>Streamlit</b> & <b>Transformers</b>
    </div>
    """,
    unsafe_allow_html=True
    )
if __name__ == "__main__":
    main()