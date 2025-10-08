# Chatbot with RAG using Ollama

## 1. Project Overview
This project is a **Chatbot with Retrieval-Augmented Generation (RAG)** using **Ollama** and **LangChain** for farmer related queries.  
The chatbot allows you to query a database or documents intelligently using embeddings and the Llama 3.2 model.

---

## 2. Installation

1. Clone the repository:  
```bash
git clone https://github.com/prudvijamanne/chatbot.git
cd chatbot
```

2. Download Ollama and its tools from ollama.com

3. Install and run the required model and embeddings:
```bash
# Install and run Llama 3.2
ollama run llama3.2

# Pull embeddings
ollama pull mxbai-embed-large
```

4. Create a Virtual Environment
```bash
python -m venv venv
```

5. Activate the Virtual Environment
```bash
# On Windows
venv\Scripts\Activate

# On Mac/Linux
source venv/bin/activate
```

6. Install Required Libraries
```bash
pip install -r requirements.txt
```

7. **Set up the database (IMPORTANT - First time setup)**
```bash
# Add your PDF files to the 'data' folder first
python ingest_database.py
```

8. Execute the Chatbot
```bash
python chatbot.py
```

## 3. Important Notes
- The `chroma_db` folder is excluded from git (it's large)
- You MUST run `ingest_database.py` first to create your local database
- Add your PDF documents to the `data` folder before running the ingestion script
- Make sure Ollama is installed and running before executing the chatbot

## 4. Database Setup
This project uses **ChromaDB** as the vector database to store document embeddings. The database is created locally when you run `ingest_database.py`.