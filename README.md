# AI Regulatory Compliance Assistant

> Agentic AI system for validating regulatory documents against compliance rules using RAG + LLM-powered analysis.

Built for the **Cognizant Technoverse Hackathon** — Team Cloudtrails.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        FastAPI Server                           │
│  ┌──────────────────┐    ┌──────────────────────────────────┐  │
│  │ /upload-compliance│    │ /check-submission                │  │
│  │                  │    │                                  │  │
│  │ PDF → Extract →  │    │ PDF → Sections → Agent Loop:    │  │
│  │ Chunk → Embed →  │    │   ┌─ DECIDE (skip/analyze?)     │  │
│  │ Store in ChromaDB│    │   ├─ RETRIEVE (vector search)   │  │
│  └──────────────────┘    │   ├─ ANALYZE (LLM reasoning)    │  │
│                          │   ├─ REFLECT (retry if needed)  │  │
│                          │   └─ REPORT (aggregate scores)  │  │
│                          └──────────────────────────────────┘  │
│                                                                 │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │ ChromaDB    │  │ Sentence-    │  │ Ollama / Bedrock   │    │
│  │ (Vector DB) │  │ Transformers │  │ (LLM)              │    │
│  └─────────────┘  └──────────────┘  └────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
Cognizant/
├── main.py                  # FastAPI entry point + endpoints
├── .env                     # Environment configuration
├── requirements.txt         # Python dependencies
│
├── agent/
│   ├── agent.py             # 🤖 Agentic orchestrator (brain)
│   ├── tools.py             # 🔧 Agent tools (retrieve, analyze, report)
│   └── prompts.py           # 📝 LLM prompt templates
│
├── services/
│   ├── embedding.py         # Sentence-Transformers wrapper
│   ├── vector_db.py         # ChromaDB wrapper
│   ├── pdf_parser.py        # PDF extraction + smart chunking
│   └── llm.py               # Configurable LLM (Ollama / Bedrock)
│
├── models/
│   └── schemas.py           # Pydantic request/response models
│
├── utils/
│   └── config.py            # Centralized configuration
│
└── data/                    # Auto-created at runtime
    ├── chroma_db/           # Persistent vector storage
    └── uploads/             # Uploaded PDF files
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Ollama (for local LLM) **OR** AWS credentials (for Bedrock)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start Ollama (Local LLM)
```bash
# Install Ollama: https://ollama.ai
ollama pull llama3
ollama serve
```

### 3. Run the Server
```bash
python main.py
```

### 4. Access the API
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

---

## 📡 API Usage

### Step 1: Upload Compliance Rules
```bash
curl -X POST http://localhost:8000/upload-compliance \
  -F "file=@compliance_rules.pdf"
```

**Response:**
```json
{
  "status": "success",
  "message": "Successfully processed and embedded 42 chunks from 'compliance_rules.pdf'",
  "filename": "compliance_rules.pdf",
  "total_chunks": 42,
  "sections_detected": ["SECTION 1 INTRODUCTION", "2.1 Safety Data", ...]
}
```

### Step 2: Check a Submission
```bash
curl -X POST http://localhost:8000/check-submission \
  -F "file=@my_submission.pdf"
```

**Response:**
```json
{
  "filename": "my_submission.pdf",
  "total_sections": 8,
  "compliance_score": 72.5,
  "summary": "The submission has significant compliance gaps...",
  "sections": [
    {
      "section": "2.1 Safety Data",
      "is_compliant": false,
      "issues": [
        {
          "type": "missing",
          "description": "Required adverse event summary table is absent",
          "severity": "high"
        }
      ],
      "suggestions": ["Add a tabulated summary of adverse events..."],
      "compliance_score": 45
    }
  ]
}
```

---

## 🧠 Agentic Architecture

This is **NOT** a simple RAG system. The agent dynamically:

| Step      | What Happens                                              |
|-----------|----------------------------------------------------------|
| DECIDE    | Agent evaluates if a section needs analysis (skips ToC)  |
| RETRIEVE  | Semantic search against compliance knowledge base        |
| ANALYZE   | LLM-powered analysis with structured reasoning          |
| REFLECT   | If results are ambiguous, agent retries with more rules  |
| REPORT    | Aggregates all results with executive summary            |

---

## ☁️ AWS Deployment

### Switch to AWS Bedrock
Edit `.env`:
```
LLM_PROVIDER=bedrock
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=anthropic.claude-3-sonnet-20240229-v1:0
```

Ensure AWS credentials are configured (`aws configure` or IAM role).

### Production Deployment
- **Compute**: EC2 / App Runner / Lambda (with Mangum adapter)
- **Storage**: S3 for uploaded PDFs
- **Vector DB**: Amazon OpenSearch (production) or keep ChromaDB on EBS
- **LLM**: Amazon Bedrock (Claude)

---

## 🛠️ Configuration

All settings can be overridden via `.env` or environment variables:

| Setting             | Default                  | Description                    |
|---------------------|--------------------------|--------------------------------|
| `LLM_PROVIDER`      | `ollama`                 | `ollama` or `bedrock`          |
| `OLLAMA_MODEL`      | `llama3`                 | Local LLM model name           |
| `EMBEDDING_MODEL`   | `all-MiniLM-L6-v2`      | Sentence-Transformers model    |
| `CHUNK_SIZE`        | `800`                    | Characters per chunk            |
| `MAX_RETRIEVAL_RESULTS` | `5`                  | Top-K rules to retrieve        |
| `LLM_TEMPERATURE`   | `0.1`                   | LLM creativity (lower=precise) |

---

## 📜 License

Built for Cognizant Technoverse Hackathon 2026.
