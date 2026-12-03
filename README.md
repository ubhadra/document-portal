# 🧠 DOCUMENT_PORTAL  
### An Intelligent Document Analysis, Comparison, and Chat System powered by LLMs  

---

## 📘 Overview

**Document Portal** is an AI-powered application built on **RAG (Retrieval-Augmented Generation)** architecture that allows users to:
1. **Analyze** documents to extract structured insights and metadata.  
2. **Compare** two documents (page-wise) to highlight differences.  
3. **Chat** interactively with documents to retrieve answers contextually.

This system combines **Large Language Models (LLMs)**, **FAISS vector databases**, and **LangChain** to deliver an intelligent and explainable document understanding workflow.

---

## 🚀 Key Features

| Module | Functionality | Description |
|---------|----------------|-------------|
| 🧩 **Document Analyzer** | Metadata Extraction | Reads documents and extracts structured info like Title, Author, Date, PageCount, etc. |
| 📄 **Document Comparator** | Page-by-page Comparison | Compares two PDF versions and highlights changes, additions, or deletions. |
| 💬 **Chat with Document** | Conversational RAG | Lets users ask natural-language questions on ingested documents with contextual answers. |

---

## 🧱 Architecture Summary

### ⚙️ **RAG (Retrieval-Augmented Generation) Pipeline**
1. **Document Ingestion** → Text chunks created using `RecursiveCharacterTextSplitter`.  
2. **Embeddings Creation** → Documents converted into vectors using **Google Generative AI embeddings** (`text-embedding-004`).  
3. **Vector Store** → Stored in a **FAISS** index for efficient semantic search.  
4. **Retriever** → Fetches relevant chunks based on query similarity.  
5. **Re-ranking** → Sorts and prioritizes retrieved chunks by semantic relevance.  
6. **LLM Response Generation** → Query + top chunks sent to **Gemini / Groq DeepSeek** model for a contextual response.  

---

## 🧰 Tech Stack

| Layer | Technology |
|-------|-------------|
| **Language** | Python 3.10 |
| **Framework** | FastAPI |
| **LLMs** | Google Gemini (`gemini-2.0-flash`), Groq (`deepseek-r1-distill-llama-70b`) |
| **Embeddings** | Google Generative AI (`text-embedding-004`) |
| **Vector Store** | FAISS |
| **Orchestration** | LangChain |
| **Containerization** | Docker |
| **Cloud Deployment** | AWS ECS Fargate + ECR |
| **Logging** | Structlog |
| **Testing** | Pytest |

---

## 📂 Folder Structure

```

DOCUMENT_PORTAL/
│
├── api/                     # FastAPI entrypoint
├── config/                  # YAML configurations (model, retriever, LLM)
│   └── config.yaml
│
├── exception/               # Custom exception handler for detailed tracebacks
│   └── custom_exception.py
│
├── logger/                  # JSON-based structured logging setup
│   └── custom_logger.py
│
├── model/                   # Pydantic models and enums
│   └── model.py
│
├── prompt/                  # Prompt templates for all 3 features
│   └── prompt_library.py
│
├── src/
│   ├── document_analyzer/   # Analyzes documents and extracts metadata
│   ├── document_compare/    # Compares PDF versions and identifies changes
│   ├── document_chat/       # RAG-based conversational module
│   └── document_ingestion/  # Handles file saving, ingestion, and FAISS indexing
│
├── utils/                   # Common utilities and helpers
│   ├── config_loader.py     # Loads YAML config dynamically
│   ├── document_ops.py      # Handles file loading, parsing, and concatenation
│   ├── file_io.py           # Session management and file saving utilities
│   └── model_loader.py      # Loads embedding & LLM models based on provider
│
├── tests/                   # Unit test cases
│   └── test_unit_cases.py
│
├── Dockerfile               # Builds container image for AWS ECS
├── setup.py                 # Python package installer metadata
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation (you’re reading this)

````

---

## 🧠 How It Works (End-to-End Flow)

### 🔹 Step 1: Document Upload
- User uploads one or more documents.  
- The system splits them into smaller text chunks for efficient vectorization.

### 🔹 Step 2: Embedding & Storage
- Each chunk is converted into a numeric vector using Google embeddings.  
- These vectors are stored in a FAISS database for **semantic search**.

### 🔹 Step 3: Retrieval
- When a user queries, the app retrieves the **most relevant chunks** based on meaning, not keywords.

### 🔹 Step 4: Re-ranking
- The retrieved results are **re-ranked** to bring the most contextually accurate information to the top.

### 🔹 Step 5: Response Generation
- The top results + query are sent to the LLM (Gemini or Groq) to generate a **final summarized, human-like response.**

---

## ⚙️ Installation & Setup

### 🔧 Prerequisites
- Python 3.10+
- Docker (for containerized run)
- API Keys for:
  - `GOOGLE_API_KEY`
  - `GROQ_API_KEY`

---

### 🪜 **Steps to Run Locally**

```bash
# 1️⃣ Clone the repository
git clone https://github.com/ubhadra/document-portal.git
cd document-portal

# 2️⃣ Create and activate virtual environment
python -m venv venv
source venv/bin/activate      # (Linux/Mac)
venv\Scripts\activate         # (Windows)

# 3️⃣ Install dependencies
pip install -r requirements.txt

# 4️⃣ Create .env file
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key

# 5️⃣ Run FastAPI app
uvicorn api.main:app --reload --port 8080
````

Access it at: 👉 **[http://127.0.0.1:8080](http://127.0.0.1:8080)**

---

### 🐳 **Run with Docker**

```bash
# Build Docker image
docker build -t document_portal .

# Run container
docker run -p 8080:8080 document_portal
```

Access via browser: 👉 **[http://localhost:8080](http://localhost:8080)**

---

## 🧪 Testing

Run the included unit tests:

```bash
pytest -v
```

---

## ☁️ Deployment

The system is **AWS-ready** using ECS Fargate and ECR:

* Dockerfile is optimized for production.
* Can be deployed via GitHub Actions or AWS CLI.

---

## 🧾 Example Use Cases

| Scenario              | Description                                    |
| --------------------- | ---------------------------------------------- |
| 🧩 Legal & Compliance | Compare clauses between two policy PDFs.       |
| 🧮 Finance            | Analyze annual reports to extract key metrics. |
| 🧑‍💻 Engineering     | Chat with technical specs or design docs.      |
| 📚 Academia           | Summarize or query long research papers.       |

---

## 👨‍💻 Author

**Developed by:** [Upahar Bhaddra](https://www.linkedin.com/in/upahar-bhaddra-141b5586)
**Role:** Senior Consultant | Data Scientist | AI & GenAI Developer

---

## 🏁 Version

**v0.1 — Upahar Version 1**

---

## 📜 License

This project is licensed under the **MIT License** – feel free to use and modify it.

---

## 💡 Future Enhancements

* Integration with **LangGraph** for multi-agent orchestration.
* **Reranker optimization** for domain-specific document retrieval.
* UI upgrade with **Streamlit** for interactive visualization.
* **Continuous retraining** of models for evolving document sets.

---

> 🧠 “Document Portal — Your AI companion for intelligent document understanding.”

```

