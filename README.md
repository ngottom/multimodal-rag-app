# Multimodal RAG

A Django web app that answers questions about your own PDFs, images and text files. It retrieves the most relevant passages with CLIP embeddings and FAISS, then passes them to a language model of your choice: Gemini, OpenAI, or TinyLlama running locally.

## Features

- **Document Q&A:** upload PDF, TXT, JPG or PNG files and ask questions about them. Each answer is shown with the passages it was based on.
- **Image understanding:** images, including those embedded in PDFs, are captioned with BLIP so they can be searched alongside text. You can also attach an image to a question when using Gemini or OpenAI.
- **Choice of model:** Gemini 2.5 Flash, GPT-4.1 nano, or TinyLlama 1.1B, which needs no API key.
- **Market Terminal:** enter a stock ticker to get a structured summary of sentiment, storylines, risks and opportunities. It draws on Gemini's training knowledge, not a live news feed.
- **LLM Playground:** try prompts on Gemini with adjustable temperature and output length.

## How it works

```mermaid
flowchart LR
    A[PDF / text] --> B[Extract and chunk text]
    A --> C[Extract PDF images]
    I[Image files] --> D[BLIP captions]
    C --> D
    B --> E[CLIP text embeddings]
    D --> E
    E --> F[(FAISS index)]
    Q[Question] --> G[CLIP text embedding]
    G --> H[Top 4 matches]
    F --> H
    H --> L[Gemini / OpenAI / TinyLlama]
    L --> R[Answer and sources]
```

1. Text is split into 500-character chunks with a 100-character overlap. Images are turned into captions.
2. Chunks and captions are embedded with CLIP (`clip-vit-base-patch32`) and stored in a local FAISS index.
3. A question is embedded the same way, and the four closest matches become the model's context.
4. The model is told to answer only from that context, or to say it doesn't know.

## Tech stack

Django, PyTorch, Hugging Face Transformers (CLIP, BLIP, TinyLlama), LangChain, FAISS, PyMuPDF, Bootstrap

## Getting started

Requires Python 3.12. A CUDA GPU is optional.

```bash
git clone https://github.com/ngottom/multimodal-rag-app.git
cd multimodal-rag-app
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in:

| Variable | Purpose |
| --- | --- |
| `DJANGO_SECRET_KEY` | Required. The file includes a command to generate one. |
| `DJANGO_DEBUG` | Set to `True` for local development. |
| `GEMINI_API_KEY` | Needed for Gemini answers, the Market Terminal and the Playground. |
| `OPENAI_API_KEY` | Needed for OpenAI answers. |

Then start the app:

```bash
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000. The first start downloads the CLIP and BLIP models, and TinyLlama downloads the first time you select it, so expect a few gigabytes in total.

For GPU support on Windows, install the CUDA build of PyTorch first:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

## Project structure

```
core/
  services.py        Embedding, indexing, retrieval and model calls
  views.py           Page handlers
  templates/core/    Q&A, Market Terminal and Playground pages
multimodal_rag/      Django settings and URLs
```

## Limitations

- There is no login, so run it locally rather than exposing it to the internet.
- CLIP reads at most 77 tokens, so the end of a long chunk may not influence search results.
- TinyLlama is text-only and ignores attached images.
