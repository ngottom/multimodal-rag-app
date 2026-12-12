from django.shortcuts import render

# from .forms import UploadForm, QueryForm # You'll need to create these standard Django Forms
from .services import handle_file_upload, query_rag, reset_vector_store, analyze_ticker_news
from .services import generate_raw_response

def index(request):
    """Combines Upload and Query interfaces into one page, similar to the Streamlit app."""
    context = {}
    
    if request.method == 'POST':
        if 'upload_btn' in request.POST:
            files = request.FILES.getlist('files')
            for f in files:
                handle_file_upload(f) # Adapts logic from backend/main.py
            context['message'] = f"Uploaded {len(files)} files successfully."
            
        elif 'query_btn' in request.POST:
            query = request.POST.get('query')
            model_choice = request.POST.get('model_choice')
            image = request.FILES.get('query_image')
            
            # Adapts logic from backend/main.py query_documents function
            answer, docs = query_rag(query, model_choice, image)
            
            context['answer'] = answer
            context['documents'] = docs
            context['last_query'] = query

        elif 'reset_btn' in request.POST:
            reset_vector_store() # Adapts /reset-faiss/ endpoint
            context['message'] = "Memory cleared."

    return render(request, 'core/index.html', context)
def news_view(request):
    """Separate page for AI Stock News."""
    context = {}
    if request.method == 'POST':
        ticker = request.POST.get('ticker')
        if ticker:
            news_data = analyze_ticker_news(ticker)
            context['news_data'] = news_data
            context['last_ticker'] = ticker
    
    return render(request, 'core/news.html', context)

##Sec3 LLM Playground View 
def playground_view(request):
    """
    A sandbox environment for testing LLM prompts with adjustable parameters.
    """
    context = {}
    
    # Defaults for the form
    context['default_temp'] = 0.7
    context['default_tokens'] = 1024

    if request.method == 'POST':
        prompt = request.POST.get('prompt')
        model_choice = request.POST.get('model_choice')
        
        # Get parameters with safe fallbacks
        temperature = request.POST.get('temperature', 0.7)
        max_tokens = request.POST.get('max_tokens', 1024)

        if prompt:
            response_text = generate_raw_response(
                prompt=prompt,
                model_name=model_choice,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            context['response'] = response_text
            context['last_prompt'] = prompt
            context['last_temp'] = temperature
            context['last_tokens'] = max_tokens
            context['last_model'] = model_choice

    return render(request, 'core/playground.html', context)