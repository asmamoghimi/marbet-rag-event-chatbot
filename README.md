# Marbet Event Guest Chatbot (RAG)

A retrieval-augmented-generation (RAG) chatbot built for **Marbet**, a German event and incentive-travel agency (~150 employees, one of the top 5 event agencies in Germany), as a real-client challenge during BUas Year 2. The brief: guests on a Marbet-organized trip get a flood of PDFs (WiFi setup, packing lists, SPA menus, visa/entry guides, emergency procedures) — build an AI assistant that lets them just ask a question instead of digging through documents.

> 2-person team project (Asma Moghimi, Erfan Salour) at Breda University of Applied Sciences. This README is framed around my contribution: I built the original end-to-end pipeline (image/text extraction, chunking, embeddings, vector store, prompt design, retrieval loop) and wrote the final report; Erfan later refactored the same pipeline into a more modular, FAISS-backed version (see "Later Iteration" below).

## Business Case

Marbet's guests receive event documentation as a stack of separate PDFs — WiFi instructions, a packing checklist, SPA service menus, ESTA/eTA visa guides, an A-Z information listing, emergency procedures. Finding a specific answer ("where's the gym?", "how do I alert the medical team?") means searching through all of them manually. The goal was a chatbot that answers guest questions directly from this document set, in Marbet's tone, without inventing information — and that visibly falls back to Marbet's real contact details rather than guessing when the answer isn't in the documents.

## Source Documents

Six PDFs supplied for the challenge, covering a Marbet-organized cruise-style trip:

| File | Content |
|---|---|
| Guest WiFi access guide | Connecting to the "Scenic Guest" shipboard WLAN |
| A-Z information listing | 13-page guest reference (facilities, services, contacts, deck locations) |
| Packing checklist | Travel documents, finances, clothing |
| SPA & wellness services | Treatment menu, fitness center, medical center |
| ESTA visa guide | US entry authorization, 13 pages |
| eTA visa guide | Canada entry authorization, 13 pages |

> These are the real client's internal/guest-facing documents (not my own public dataset), so they're excluded from the repo — see Repository Structure.

## Methodology

### 1. Image Extraction (PyMuPDF / `fitz`)

Looped through each PDF page with `get_images(full=True)` to pull out embedded images (maps, diagrams, pictograms) that the text-only pipeline would otherwise miss — layout-based instructions and visual-only details wouldn't reach the chatbot's knowledge base without this step.

### 2. Text Extraction & Cleaning (LangChain `PyPDFLoader`)

Chose `PyPDFLoader` over basic readers like `PyPDF2`/`pdfminer` because it returns LangChain-ready document objects. Each PDF's cleaned text was saved as its own `.txt` file, keeping sources independent so individual sections could be reviewed or swapped before merging.

### 3. Selective Merging (`combined_txt.txt`)

Manually chose the files guests would actually ask about (WiFi access, A-Z listing, checklist, SPA services, entry-to-Canada) and merged them into one file, with a `--- filename ---` header before each section to preserve topic boundaries ahead of chunking.

### 4. Chunking (`RecursiveCharacterTextSplitter`)

`chunk_size=500`, `chunk_overlap=50`. The overlap protects against splitting a key sentence across two chunks and losing the connective context — a real risk in chunk-based retrieval.

### 5. Embeddings & Vector Store

Embedded each chunk with `OllamaEmbeddings` (`mxbai-embed-large:latest`) and indexed them in `DocArrayInMemorySearch` — an in-memory store chosen deliberately over FAISS/Pinecone for fast, dependency-free iteration during development.

### 6. Prompt Design

A custom `PromptTemplate` constrains the model to answer **only** from retrieved context, stay concise, and never guess — with an explicit fallback to Marbet's real contact channel (`+49 791 49380 100` / `info@marbet.com`) when the answer isn't in the documents. This is the project's main hallucination-mitigation mechanism.

### 7. Retrieval + Response Loop

Final `LLMChain` wired the retriever and prompt together: retrieve top chunks for a question, check if any context came back, and either run the chain or trigger the fallback.

## Example Interactions

Real output from the working chatbot — including one case that shows the retrieval limits honestly:

> **Q: How to alert the medical team?**
> A: To alert a medical team, please use the alarm button on your suite's phone. This will activate the alarm system which alerts the crew and medical center staff of any medical emergencies.

> **Q: Where is the gym?**
> A: The fitness center, including both PURE (yoga and Pilates) and POWER gyms, can be found on deck 7 in the middle of the ship.

> **Q: Where is the pool?**
> A: The pool location could not be found within the provided context, but it was mentioned that there are two Jacuzzis on deck 10 and a plunge pool in one of the spa areas. However, the exact name or description of this area as "pool" is missing from the text.

The first two show the RAG pipeline working as intended — correct, grounded, concise answers. The third is an honest miss: the retriever pulled adjacent-but-incomplete context (Jacuzzis, plunge pool) and the model hedged rather than confidently naming "the pool," which is a fair illustration of chunk-boundary retrieval limits rather than a scripted success story.

## Later Iteration (FAISS refactor)

After the initial pipeline was working, Erfan restructured it into three sequential notebooks (`1_Load_and_Split_Documents`, `2_Create_Vectorstore`, `3_Chatbot_App`) and swapped the in-memory store for a **persisted FAISS index**, so the vector store only needs to be built once instead of every run. The retrieval chain was also switched from a manual `PromptTemplate` + `LLMChain` to LangChain's built-in `RetrievalQA`, and the generation model moved to `llama3.1:8b` via `ChatOllama`. Same core RAG design, packaged for reuse.

## Limitations

- No retrieval-quality evaluation (no held-out question set, no precision/recall on retrieved chunks) — correctness was checked by manually reading sample answers, not measured systematically.
- The "where is the pool?" example above shows the chunking/retrieval setup doesn't always surface the single most relevant passage when information is split across adjacent topics.
- `chromadb` was installed and imported early on as an alternative vector-store option but was never actually used to build an index — the working pipeline runs entirely on `DocArrayInMemorySearch` (prototype) / FAISS (refactor).
- No automated hallucination check beyond the prompt-level fallback instruction.

## Future Work

Build a small labeled question set to measure retrieval precision/recall and catch cases like the pool-location miss systematically; extract and link the images recovered in Step 1 to their source passages so visual instructions (maps, diagrams) can be surfaced alongside text answers; add a lightweight chat UI (Streamlit/Gradio) instead of a notebook test loop.

## Repository Structure

```
.
├── README.md
├── notebooks/
│   ├── 1_rag_pipeline_prototype.ipynb        # original pipeline: extraction, chunking, embeddings, prompt, retrieval loop
│   ├── 2_load_and_split_documents.ipynb      # refactor step 1 (Erfan)
│   ├── 3_create_vectorstore.ipynb            # refactor step 2 — FAISS index (Erfan)
│   └── 4_chatbot_app.ipynb                   # refactor step 3 — RetrievalQA chat loop (Erfan)
├── final_report.pdf                          # methodology write-up
└── requirements.txt
```

> The source PDFs, extracted text/images, the merged `combined_txt.txt`, and the FAISS index files are all excluded — they're built directly from Marbet's internal guest documents (real WiFi credentials, real ship/event operational details), not data I'm free to redistribute. Only the code and the report (which describes the method, not the document contents) are included. `requirements.txt` is currently empty in the original project — worth filling in with the real dependencies (`langchain`, `langchain-community`, `langchain-ollama`, `pymupdf`, `pypdf`, `faiss-cpu`) before publishing.

## Tech Stack

`LangChain` (`PyPDFLoader`, `RecursiveCharacterTextSplitter`, `TextLoader`, `PromptTemplate`, `LLMChain`, `RetrievalQA`) · `PyMuPDF` (`fitz`) · `Ollama` (`mxbai-embed-large` embeddings, `llama3.2` / `llama3.1:8b` generation, remote-hosted) · `DocArrayInMemorySearch` · `FAISS`

## Skills Demonstrated

End-to-end RAG pipeline design: multi-modal document extraction (text + images), deliberate chunking-strategy choices with overlap reasoning, embedding generation and vector store selection (in-memory prototype → persisted FAISS), prompt engineering for groundedness and hallucination fallback, and honest evaluation of retrieval failure cases rather than only showcasing successes. Collaborative handoff on a 2-person team — built the working prototype and report, then a teammate iterated it into a more production-shaped structure.

## Acknowledgments

Real-client challenge project for **Marbet** (event and incentive-travel agency, marbet.com), completed as part of the curriculum at Breda University of Applied Sciences, with teammate Erfan Salour.
