import os
import io
import shutil
import base64
import torch
import numpy as np
import fitz  # PyMuPDF

import json
from PIL import Image
from django.conf import settings

# AI & Processing Libraries
from transformers import (
    CLIPProcessor, CLIPModel, 
    BlipProcessor, BlipForConditionalGeneration, 
    pipeline, AutoTokenizer, AutoModelForCausalLM
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFacePipeline
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
import google.generativeai as genai
# Load Env (for API Keys)
load_dotenv()

# -------------------------------
# 1. Configuration & Initialization
# -------------------------------
VECTOR_STORE_PATH = os.path.join(settings.BASE_DIR, "vector_store")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"⚙️ Initializing models on {DEVICE}... (This may take a moment)")

# --- Load CLIP (Embeddings) ---
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# --- Load BLIP (Image Captioning) ---
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(DEVICE)
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

# --- Text Splitter ---
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

TINY_LLAMA_PIPELINE = None
def get_tinyllama():
    """Singleton pattern to load model only once"""
    global TINY_LLAMA_PIPELINE
    if TINY_LLAMA_PIPELINE is None:
        print("🦙 Loading TinyLlama... (One time only)")
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if DEVICE == "cuda" else -1, max_new_tokens=512)
        TINY_LLAMA_PIPELINE = HuggingFacePipeline(pipeline=pipe)
    return TINY_LLAMA_PIPELINE
# -------------------------------
# 2. Helper Classes & Functions
# -------------------------------

class CLIPTextEmbeddings:
    """Wrapper to make CLIP compatible with LangChain's embedding interface."""
    def embed_query(self, text):
        return embed_text_clip(text)
    def embed_documents(self, texts):
        return [embed_text_clip(t) for t in texts]
    def __call__(self, text):
        return embed_text_clip(text)

clip_embedder = CLIPTextEmbeddings()

def embed_text_clip(text: str):
    """Generate normalized embeddings using CLIP."""
    inputs = clip_processor(text=text, return_tensors="pt", padding=True, truncation=True, max_length=77).to(DEVICE)
    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().squeeze().numpy()

def generate_image_caption(image_input):
    """Generate a text caption for an image using BLIP."""
    # Handle file path vs PIL Image object
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    else:
        image = image_input

    inputs = blip_processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = blip_model.generate(**inputs, max_new_tokens=50)
    caption = blip_processor.decode(output[0], skip_special_tokens=True)
    return caption.strip()

# -------------------------------
# 3. File Processing Logic
# -------------------------------

def process_file_content(file_path, file_type):
    """Extracts content and generates embeddings based on file type."""
    docs = []
    embeddings = []
    file_name = os.path.basename(file_path)

    try:
        if file_type == 'text':
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            temp_doc = Document(page_content=text, metadata={"type": "text", "source": file_name})
            chunks = splitter.split_documents([temp_doc])
            for chunk in chunks:
                docs.append(chunk)
                embeddings.append(embed_text_clip(chunk.page_content))

        elif file_type == 'image':
            caption = generate_image_caption(file_path)
            emb = embed_text_clip(caption)
            doc = Document(
                page_content=f"[Image: {file_name}] {caption}",
                metadata={"type": "image", "source": file_name, "caption": caption, "path": file_path}
            )
            docs.append(doc)
            embeddings.append(emb)

        elif file_type == 'pdf':
            pdf_doc = fitz.open(file_path)
            for page_idx, page in enumerate(pdf_doc):
                # 1. Extract Text
                text = page.get_text()
                if text.strip():
                    temp_doc = Document(page_content=text, metadata={"type": "text", "page": page_idx, "source": file_name})
                    chunks = splitter.split_documents([temp_doc])
                    for chunk in chunks:
                        docs.append(chunk)
                        embeddings.append(embed_text_clip(chunk.page_content))
                
                # 2. Extract Images
                for img_index, img in enumerate(page.get_images(full=True)):
                    try:
                        xref = img[0]
                        base_image = pdf_doc.extract_image(xref)
                        pil_image = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                        
                        caption = generate_image_caption(pil_image)
                        emb = embed_text_clip(caption)
                        
                        img_doc = Document(
                            page_content=f"[Image in {file_name} p{page_idx}] {caption}",
                            metadata={"type": "image", "source": file_name, "page": page_idx, "caption": caption}
                        )
                        docs.append(img_doc)
                        embeddings.append(emb)
                    except Exception as e:
                        print(f"⚠️ Error extracting image on page {page_idx}: {e}")

    except Exception as e:
        print(f"❌ Error processing {file_name}: {e}")

    return docs, embeddings

# -------------------------------
# 4. Main Service Functions
# -------------------------------

def handle_file_upload(uploaded_file):
    """Handles saving file and updating the vector store."""
    # 1. Save to Media Root
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    file_path = os.path.join(settings.MEDIA_ROOT, uploaded_file.name)
    
    with open(file_path, 'wb+') as destination:
        for chunk in uploaded_file.chunks():
            destination.write(chunk)

    # 2. Identify Type
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    file_type = None
    if ext == '.txt': file_type = 'text'
    elif ext in ['.jpg', '.jpeg', '.png']: file_type = 'image'
    elif ext == '.pdf': file_type = 'pdf'

    if not file_type:
        print(f"Skipping unsupported file: {uploaded_file.name}")
        return

    # 3. Process Content
    new_docs, new_embeddings = process_file_content(file_path, file_type)

    if not new_docs:
        return

    # 4. Update FAISS Index (Load -> Add -> Save)
    if os.path.exists(VECTOR_STORE_PATH) and os.path.exists(os.path.join(VECTOR_STORE_PATH, "index.faiss")):
        vector_store = FAISS.load_local(VECTOR_STORE_PATH, embeddings=clip_embedder, allow_dangerous_deserialization=True)
        # Add new embeddings to existing index
        vector_store.add_embeddings(
            text_embeddings=[(doc.page_content, emb) for doc, emb in zip(new_docs, new_embeddings)],
            metadatas=[doc.metadata for doc in new_docs]
        )
    else:
        # Create new index
        vector_store = FAISS.from_embeddings(
            text_embeddings=[(doc.page_content, emb) for doc, emb in zip(new_docs, new_embeddings)],
            embedding=clip_embedder,
            metadatas=[doc.metadata for doc in new_docs]
        )
    
    vector_store.save_local(VECTOR_STORE_PATH)
    print(f"✅ Indexed {len(new_docs)} chunks from {uploaded_file.name}")


def query_rag(query_text, model_choice, image_file=None):
    """Performs retrieval and generation."""
    if not os.path.exists(VECTOR_STORE_PATH):
        return "⚠️ Vector store is empty. Please upload documents first.", []

    # 1. Retrieve Context
    vector_store = FAISS.load_local(VECTOR_STORE_PATH, embeddings=clip_embedder, allow_dangerous_deserialization=True)
    results = vector_store.similarity_search_with_score(query_text, k=4)
    retrieved_docs = [doc for doc, _ in results]
    
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # 2. Build Prompt
    prompt = f"""
    You are a helpful assistant. Answer the question based ONLY on the context below.
    If the answer is not in the context, say "I don't know".
    
    Context:
    {context_text}
    
    Question: {query_text}
    
    Answer:
    """

    answer = "Error generating response."

    # 3. Model Inference
    if model_choice == 'tinyllama':
        # Load TinyLlama (Lazy load to save memory if not selected)
        llm = get_tinyllama() # Use the helper function
        # Text-only model: it takes a plain string and can't use attached images.
        # skip_prompt keeps the prompt itself out of the returned answer.
        answer = llm.invoke(prompt, skip_prompt=True).strip()
        return answer, [{"content": d.page_content, "metadata": d.metadata} for d in retrieved_docs]

    elif model_choice == 'gemini':
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return "❌ Error: GEMINI_API_KEY not found in environment.", []

        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)
        
        # Build multimodal message
        message_content = [{"type": "text", "text": prompt}]
    elif model_choice == 'chatgpt':
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "❌ Error: OPENAI_API_KEY not found in environment.", []

        # We map 'chatgpt' to a real model like 'gpt-4o'
        llm = ChatOpenAI(model="gpt-4.1-nano", openai_api_key=api_key, temperature=0)
        
        # Build multimodal message
        message_content = [{"type": "text", "text": prompt}]
    
        
    # A. Attach User Uploaded Image (if any)
    if image_file:
        img_bytes = image_file.read()
        img_b64 = base64.b64encode(img_bytes).decode()
        message_content.append({
            "type": "image_url", 
            "image_url": f"data:image/jpeg;base64,{img_b64}"
        })
        
    # B. Attach Retrieved Images (from Vector Store context)
    # This allows Gemini to "see" the images found in your PDFs/Uploads
    for doc in retrieved_docs:
        if doc.metadata.get("type") == "image" and doc.metadata.get("path"):
            # We need to resolve the path relative to our server
            # (Assuming paths stored are absolute or relative to media root)
            img_path = doc.metadata["path"] 
            if os.path.exists(img_path):
                try:
                    with open(img_path, "rb") as f:
                        b64_str = base64.b64encode(f.read()).decode()
                        message_content.append({
                            "type": "image_url",
                            "image_url": f"data:image/jpeg;base64,{b64_str}"
                        })
                except Exception as e:
                    print(f"Failed to attach retrieved image: {e}")

    response = llm.invoke([HumanMessage(content=message_content)])
    answer = response.content

    return answer, [{"content": d.page_content, "metadata": d.metadata} for d in retrieved_docs]

def reset_vector_store():
    """Deletes the FAISS index to clear memory."""
    if os.path.exists(VECTOR_STORE_PATH):
        shutil.rmtree(VECTOR_STORE_PATH)
        # Re-create empty dir
        os.makedirs(VECTOR_STORE_PATH, exist_ok=True)


#AI NEWS PAGE
def analyze_ticker_news(ticker):
    """
    Directly queries Gemini for structured financial data about a ticker.
    Returns a Python dictionary parsed from JSON.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"error": "❌ Error: GEMINI_API_KEY not found."}

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)
    
    prompt = f"""
    You are a senior financial analyst. Analyze the provided ticker symbol: {ticker}.
    
    Provide a detailed news analysis based on your internal knowledge. 
    You MUST return the result as a valid JSON object with the exact following structure:
    {{
        "ticker": "{ticker}",
        "company_name": "Full Company Name",
        "overall_sentiment": "Positive/Neutral/Mixed/Negative",
        "overall_summary": "A 2-sentence summary of the current situation.",
        "storylines": [
            {{
                "title": "Headline of story 1",
                "sentiment": "Positive/Negative",
                "summary": "Short explanation of this specific story."
            }},
             {{
                "title": "Headline of story 2",
                "sentiment": "Neutral",
                "summary": "Short explanation of this specific story."
            }}
        ],
        "risks": ["Risk point 1", "Risk point 2", "Risk point 3"],
        "opportunities": ["Opp point 1", "Opp point 2", "Opp point 3"]
    }}
    
    Do not use Markdown formatting (like ```json). Just return the raw JSON string.
    """

    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        
        # clean potential markdown code blocks
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
            
        data = json.loads(content)
        return data
    except Exception as e:
        return {"error": f"Failed to analyze {ticker}: {str(e)}"}

# ------------------------------- Section 3 LLM Playground -------------------------------

def generate_raw_response(prompt, model_name, temperature, max_tokens):
    """
    Directly calls the LLM with specific hyperparameters.
    Useful for testing prompt engineering and model behavior.
    """
    try:
        # 1. Map frontend model names to API model names
        if model_name == 'gemini':
            api_model = "gemini-2.5-flash"
        elif model_name == 'gemini-pro':
            api_model = "gemini-2.5-pro" 
        else:
            api_model = "gemini-2.5-flash" # Default fallback

        # 2. Configure Generation Parameters
        generation_config = genai.GenerationConfig(
            temperature=float(temperature),
            max_output_tokens=int(max_tokens),
        )

        # 3. Initialize and Generate
        model = genai.GenerativeModel(api_model)
        response = model.generate_content(
            prompt,
            generation_config=generation_config
        )
        
        return response.text

    except Exception as e:
        return f"Error generating response: {str(e)}"