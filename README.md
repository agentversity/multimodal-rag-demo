# Multimodal RAG – Local Demo (CLI + Streamlit)

This is a **self-contained, local-first** Multimodal RAG demo. It retrieves **text and images** from a local corpus using **CLIP** embeddings and serves the results to a **vision-capable LLM** for grounded answers. It supports two backends:

- **Local Ollama** (e.g., `llama3.2-vision` or `llava`) — _no external API required_
- **OpenAI-compatible API** (e.g., `gpt-4o` / `gpt-4o-mini`) via an API key

> You can switch providers at runtime. Retrieval stays local; only the final generation step goes to the model provider you choose.

---

## Quickstart

### 0) Create & activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

> If `torch` wheels fail to resolve automatically on your platform, follow the CPU-only instructions from pytorch.org and re-run `pip install -r requirements.txt`.

### 2) (Optional) Pull a local vision model with Ollama
```bash
# Install Ollama: https://ollama.com/download
# Start the server (usually auto-starts): ollama serve
# Pull any vision-capable model you like, e.g.:
ollama pull llama3.2-vision   # or: ollama pull llava
```

### 3) Prepare your data
Put your files under `data/`. This repo already includes a tiny sample:
```
data/
  images/
    sample_diagram.png
  text/
    solar_notes.txt
  pdfs/
    sample_report.pdf
```

Supported inputs: **.txt, .md, .pdf, .png, .jpg, .jpeg, .webp**

### 4) Build the local index (embeddings + ANN)
```bash
python cli.py ingest --data ./data --index ./index
```

### 5) Ask questions (CLI)
- Text-only:
```bash
python cli.py query --text "Explain the solar panel diagram" --index ./index --provider ollama --model llama3.2-vision
```
- With an image prompt:
```bash
python cli.py query --text "What does this diagram show?" --image ./data/images/sample_diagram.png --index ./index --provider ollama --model llama3.2-vision
```

Use `--provider openai` to route final generation to an OpenAI-compatible API (set `OPENAI_API_KEY` in your environment or `.env`).

### 6) Try the Streamlit UI
```bash
streamlit run app_streamlit.py
```
Upload a query image (optional), type a question, select provider & model, and click **Run**.

---

## How it works

**Ingest**
1. We traverse your `data/` folder.
2. For text: we chunk documents and embed with **CLIP (ViT-B/32)** text encoder.
3. For images: we embed with CLIP image encoder.
4. Vectors are indexed with **hnswlib** (fast approximate nearest neighbors).

**Query**
- You can query by **text**, **image**, or **both** (the embeddings are averaged in CLIP space).
- We fetch the top-k nearest neighbors (text chunks & images) and build a **RAG context**.

**Generation**
- The context (text snippets + top images) is passed to a **vision LLM**:
  - **Local** via **Ollama** REST API: `http://localhost:11434/api/chat`
  - **Remote** via **OpenAI-compatible** API: `https://api.openai.com/v1/chat/completions`
- The answer includes lightweight citations `[file:line]` produced from the retrieved items.

---

## Environment Variables

Create a `.env` by copying `.env.example`:

```bash
cp .env.example .env
```

- `PROVIDER` = `ollama` or `openai` (default: `ollama`)
- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OLLAMA_MODEL` (e.g., `llama3.2-vision`)
- `OPENAI_API_BASE` (default: `https://api.openai.com/v1`)
- `OPENAI_API_KEY` (required if using `openai` provider)
- `OPENAI_MODEL` (e.g., `gpt-4o-mini`)

You can also override the provider & model via CLI flags and in the Streamlit UI.

---

## Notes & Tips

- **No GPU required.** Everything runs on CPU by default, though a GPU will speed up CLIP embeddings substantially.
- If you ingest **scanned PDFs**, you may want to OCR first; this demo extracts text via `pymupdf` (native text layer). For OCR, consider `pytesseract` or `surya-ocr`.
- The **index** is fully local. Only the final LLM generation may call a provider (depending on your choice).
- The CLIP encoder provides a **shared embedding space** for images and text, enabling true **multimodal retrieval**.
- This code is intentionally compact and well-commented to make customization easy.

---

## License
MIT
