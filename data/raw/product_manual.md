# Product Manual — EKA Platform v2.4

## 1. System Requirements

The EKA Platform requires the following minimum specifications:

- **Operating System**: Windows 10 / macOS 12 / Ubuntu 20.04 or later
- **RAM**: minimum **8 GB**, recommended **16 GB** for large document corpora
- **Disk space**: minimum **10 GB** free for application and model storage
- **CPU**: 4-core processor, 2.5 GHz or faster
- **GPU** (optional): NVIDIA GPU with CUDA 11.8+ for accelerated embedding generation
- **Network**: internet access required only for initial model download (~90 MB)

Browser requirements for the web interface:
- Chrome 110+, Firefox 115+, Safari 16+, or Edge 110+
- JavaScript must be enabled
- Cookies must be allowed for session management

## 2. Installation

Download the installer from the customer portal at portal.eka-platform.com.
Run the installer with administrator privileges. The installation wizard will:

1. Install the application to `C:\Program Files\EKA Platform` (Windows) or
   `/Applications/EKA Platform` (macOS)
2. Download the default embedding model (**all-MiniLM-L6-v2**, ~90 MB)
3. Create a default configuration at `~/.eka/config.yaml`
4. Register the `eka` CLI command in the system PATH

Installation typically takes **3–5 minutes** on a standard connection.
Silent installation for enterprise deployment is supported via the `--silent` flag.
A reboot is **not required** after installation.

## 3. Ingestion

Documents can be ingested via the web interface, REST API, or CLI:

```bash
# Ingest a single file
eka ingest --file /path/to/document.pdf

# Ingest a directory
eka ingest --dir /path/to/documents/

# Reset and re-ingest
eka ingest --dir /path/to/documents/ --reset
```

Supported file formats: **PDF**, **Markdown (.md)**, **Plain text (.txt)**.
Maximum file size: **50 MB** per file.
Maximum corpus size: **10,000 documents** in the standard tier.

Ingestion performance benchmarks on recommended hardware:
- Small corpus (< 100 documents): under **30 seconds**
- Medium corpus (100–1,000 documents): **2–10 minutes**
- Large corpus (1,000–10,000 documents): **30–90 minutes**

## 4. Querying

The query API accepts natural-language questions and returns cited answers:

```bash
eka query "What is the maximum file size for ingestion?"
```

The `--top-k` flag controls how many source chunks are retrieved (default: **4**).
The `--model` flag overrides the LLM used for generation.
Response time depends on the LLM: local models average **5–30 seconds** per query.

Advanced query options:
- `--format json` — return structured JSON instead of plain text
- `--no-llm` — return retrieved chunks only, skip generation
- `--threshold 0.7` — filter out chunks with relevance score below the threshold

## 5. Troubleshooting

**"No documents found in knowledge base"**
The vector store is empty. Run `eka ingest` before querying.

**"Could not connect to Ollama"**
Ollama is not running. Start it with `ollama serve` in a separate terminal.
Verify it is accessible at `http://localhost:11434/api/version`.

**"Embedding model not found"**
The model weights have not been downloaded. Run `eka models pull all-MiniLM-L6-v2`.

**"Request timed out"**
Increase the timeout: set `LLM_TIMEOUT=300` in your `.env` file.
Consider switching to a smaller model: `LLM_MODEL=tinyllama:1.1b`.

**Slow ingestion performance**
Ensure no antivirus software is scanning the `data/vectordb/` directory.
For large corpora, increase chunk size to reduce the number of embeddings:
set `CHUNK_SIZE=1024` in `.env`.
