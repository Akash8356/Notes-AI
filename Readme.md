
📘 AI Notes Summarizer & Flashcards
Transform PDF notes into smart study materials with AI-powered summarization and interactive flashcards.

Install python 3.10.11
 cd into models run below command
 python download_models.py 

 wait until model gets download loacally. 

🚀 Quick Start
bash
# 1. Create environment
python -m venv notes-ai
notes-ai\Scripts\activate

# 2. Install dependencies
pip install streamlit pdfplumber transformers torch  or pip install requirements.txt

# 3. Run the app
streamlit run notes_ai.py         or         streamlit run notes_ai_base.py
✨ Features
AI Summarization: Convert PDFs to concise summaries

Smart Flashcards: Generate interactive Q&A cards

Local Processing: Your data stays on your device

Export Results: Download summaries and flashcards

📖 Usage
Upload any PDF file

Click "Generate Summary" for AI-powered overview

Click "Generate Flashcards" for study cards

Download or study directly in the app

🛠️ Requirements
Python 3.8+

4GB RAM

PDF files (text-based, not scanned)