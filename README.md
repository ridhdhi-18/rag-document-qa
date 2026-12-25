# Document Q&A with RAG

Upload PDFs, ask questions and get answers with page citations. If the documents
do not contain the answer, the app says so.

**Stack:** Python, Hugging Face embeddings, FAISS, Groq LLM, Streamlit

## How it works
1. Each PDF page is split into small overlapping chunks.
2. Each chunk becomes a vector (a list of numbers that captures meaning).
3. FAISS finds the chunks closest to your question.
4. The LLM answers using only those chunks and cites their pages.

## Run
Get a free key at https://console.groq.com/keys

    pip install -r requirements.txt
    streamlit run app.py

## Deploy
On https://share.streamlit.io choose this repo and `app.py`. Under Advanced
settings, add this to Secrets (never commit your key):

    GROQ_API_KEY = "your-key"

Anyone using a public app with your saved key uses your quota.

## Evaluation
`python evaluate.py` compares chunk size and number of retrieved chunks on 8
questions about `sample.pdf`. This is a very small test and checks retrieval
only, not the LLM's answers or citations.

## Limitations
Scanned PDFs are not supported. Citations are written by the LLM, so check them.
