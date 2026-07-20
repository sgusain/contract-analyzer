"""
Contract Analyzer — RAG Demo
Upload a PDF → ask questions → AI answers from the document only.
Teaches: PDF parsing, chunking, embeddings, vector DB, retrieval-augmented generation.
"""

import json
import time
import streamlit as st
import requests
from datetime import datetime

# ─── Page Config ───
st.set_page_config(page_title="Contract Analyzer", page_icon="📄", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .stApp { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
    h1, h2, h3 { color: #f1f5f9 !important; }
    p, li, span { color: #cbd5e1 !important; }
    .result-card {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(14, 165, 233, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .source-card {
        background: rgba(14, 165, 233, 0.08);
        border-left: 3px solid rgba(14, 165, 233, 0.5);
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }
    [data-testid="stMetricValue"] { color: #0ea5e9 !important; font-size: 1.5rem !important; }
    [data-testid="stMetricLabel"] { color: #94a3b8 !important; }
    section[data-testid="stSidebar"] { background: #0f172a !important; }
    .stButton > button {
        background: linear-gradient(135deg, #0ea5e9, #0284c7) !important;
        color: white !important; border: none !important;
        padding: 0.6rem 2rem !important; font-weight: 600 !important;
        border-radius: 8px !important; width: 100%;
    }
    .stButton > button:hover { background: linear-gradient(135deg, #0284c7, #0369a1) !important; }
    .chat-user {
        background: rgba(99, 102, 241, 0.15);
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        text-align: right;
    }
    .chat-ai {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(14, 165, 233, 0.2);
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


def get_key(name, sidebar_value):
    if sidebar_value:
        return sidebar_value
    try:
        return st.secrets[name]
    except Exception:
        return ""


# ─── BLOCK 1: PDF Parsing ─────────────────────────────────────────────────────
# This extracts readable text from a PDF file.
# PyPDF2 reads each page and pulls out the text content.

def extract_text_from_pdf(uploaded_file):
    """Read a PDF and return all text as a string."""
    import PyPDF2
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += f"\n--- Page {page_num + 1} ---\n"
            text += page_text
    return text


# ─── BLOCK 2: Chunking ────────────────────────────────────────────────────────
# Why chunk? Claude has a context limit. A 50-page contract won't fit.
# Also, searching small chunks is more precise than searching the whole doc.
# Overlap ensures no sentence gets cut in half between chunks.

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into chunks of ~chunk_size words with overlap."""
    words = text.split()
    chunks = []
    start = 0
    
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append({
            "text": chunk,
            "start_word": start,
            "end_word": min(end, len(words)),
            "chunk_id": f"chunk_{len(chunks)}"
        })
        start += chunk_size - overlap  # Move forward, but keep overlap
    
    return chunks


# ─── BLOCK 3: Embeddings + Vector Store ────────────────────────────────────────
# Embeddings: turn text into numbers (vectors) so we can search by meaning.
# ChromaDB does this automatically — you just give it text, it handles the math.
# When you search, it finds chunks with similar MEANING, not just matching words.

def create_vector_store(chunks):
    """Store all chunks in ChromaDB for semantic search."""
    import chromadb
    
    # Create an in-memory database (no files, no server)
    client = chromadb.Client()
    
    # Delete old collection if it exists (for re-uploads)
    try:
        client.delete_collection("contract")
    except Exception:
        pass
    
    # Create a new collection
    collection = client.create_collection(
        name="contract",
        metadata={"hnsw:space": "cosine"}  # cosine similarity = standard for text
    )
    
    # Add all chunks — ChromaDB automatically creates embeddings
    collection.add(
        documents=[c["text"] for c in chunks],
        ids=[c["chunk_id"] for c in chunks],
        metadatas=[{"start_word": c["start_word"], "end_word": c["end_word"]} for c in chunks]
    )
    
    return collection


# ─── BLOCK 4: Retrieval ───────────────────────────────────────────────────────
# When user asks a question, we search the vector store for relevant chunks.
# ChromaDB returns the most similar chunks ranked by relevance.

def search_relevant_chunks(collection, query, top_k=5):
    """Find the top_k most relevant chunks for the user's question."""
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    
    # Extract the chunks and their distances (lower = more relevant)
    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "text": doc,
            "relevance": 1 - results["distances"][0][i],  # Convert distance to similarity
            "chunk_id": results["ids"][0][i],
        })
    
    return chunks


# ─── BLOCK 5: Generation (Claude) ─────────────────────────────────────────────
# Send the relevant chunks + question to Claude.
# Key: Tell Claude to ONLY use the provided context, not its own knowledge.
# This prevents hallucination — Claude can't make stuff up.

def generate_answer(question, relevant_chunks, api_key, chat_history=None):
    """Claude answers the question using ONLY the provided document chunks."""
    url = "https://api.anthropic.com/v1/messages"
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    
    # Build context from relevant chunks
    context = "\n\n".join([
        f"[Source: {c['chunk_id']}]\n{c['text']}" 
        for c in relevant_chunks
    ])
    
    # Build chat history for follow-up questions
    history_text = ""
    if chat_history:
        for msg in chat_history[-4:]:  # Keep last 4 exchanges for context
            history_text += f"\nPrevious Q: {msg['question']}\nPrevious A: {msg['answer']}\n"
    
    prompt = f"""You are a document analysis assistant. Answer the user's question using ONLY the provided document excerpts below.

RULES:
- ONLY use information from the DOCUMENT CONTEXT below
- If the answer is not in the context, say "I couldn't find this information in the uploaded document"
- Quote relevant sections when possible
- Reference which source chunk contains the answer
- Be specific — cite section numbers, dates, amounts when they appear in the context

DOCUMENT CONTEXT:
{context}

{f"CONVERSATION HISTORY:{history_text}" if history_text else ""}

USER QUESTION: {question}

Provide a clear, specific answer based solely on the document."""

    payload = {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1  # Low temperature = more precise, less creative
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]
    except Exception as e:
        return f"Error generating answer: {str(e)}"


# ─── Demo Data ─────────────────────────────────────────────────────────────────

DEMO_CONTRACT = """
SERVICES AGREEMENT

This Services Agreement ("Agreement") is entered into as of January 15, 2026 ("Effective Date") 
by and between TechCorp Solutions Inc., a Delaware corporation ("Client"), and CloudBuild LLC, 
a California limited liability company ("Service Provider").

--- Page 1 ---

1. SERVICES AND DELIVERABLES

1.1 Scope of Work. Service Provider shall provide software development services including 
design, development, testing, and deployment of a cloud-based inventory management system 
("the Platform") as described in Exhibit A.

1.2 Timeline. The project shall be completed in three phases:
- Phase 1 (Discovery & Design): January 15 - March 15, 2026
- Phase 2 (Development): March 16 - July 31, 2026
- Phase 3 (Testing & Deployment): August 1 - September 30, 2026

1.3 Acceptance. Client shall have 30 days from delivery of each phase to review and accept 
the deliverables. If Client does not provide written objection within 30 days, the deliverables 
shall be deemed accepted.

--- Page 2 ---

2. COMPENSATION AND PAYMENT

2.1 Total Fee. The total fee for all services under this Agreement is $450,000 USD.

2.2 Payment Schedule:
- Phase 1: $100,000 due upon execution of this Agreement
- Phase 2: $200,000 due upon completion and acceptance of Phase 1
- Phase 3: $150,000 due upon completion and acceptance of Phase 2

2.3 Late Payment. Any payment not received within 15 days of the due date shall accrue 
interest at a rate of 1.5% per month.

2.4 Expenses. Client shall reimburse Service Provider for pre-approved travel and 
third-party software costs up to $25,000 total.

--- Page 3 ---

3. INTELLECTUAL PROPERTY

3.1 Work Product. All code, documentation, and materials created by Service Provider 
specifically for Client under this Agreement ("Work Product") shall be owned by Client 
upon full payment.

3.2 Pre-existing IP. Service Provider retains ownership of all tools, libraries, frameworks, 
and methodologies that existed prior to this Agreement ("Pre-existing IP"). Service Provider 
grants Client a perpetual, non-exclusive license to use any Pre-existing IP incorporated 
into the Work Product.

3.3 Open Source. Service Provider shall not incorporate any open source software with 
copyleft licenses (GPL, AGPL) without prior written approval from Client.

--- Page 4 ---

4. CONFIDENTIALITY

4.1 Definition. "Confidential Information" includes all non-public business information, 
technical data, trade secrets, and customer data disclosed by either party.

4.2 Duration. Confidentiality obligations shall survive for 3 years after termination 
of this Agreement, except for trade secrets which shall remain confidential indefinitely.

4.3 Exceptions. Confidentiality obligations do not apply to information that:
(a) is or becomes publicly available through no fault of the receiving party
(b) was known to the receiving party prior to disclosure
(c) is independently developed without reference to the Confidential Information
(d) is required to be disclosed by law or court order

--- Page 5 ---

5. TERMINATION

5.1 Termination for Convenience. Either party may terminate this Agreement with 30 days 
written notice. In such case, Client shall pay for all work completed through the 
termination date.

5.2 Termination for Cause. Either party may terminate immediately if the other party:
(a) materially breaches this Agreement and fails to cure within 15 days of written notice
(b) becomes insolvent or files for bankruptcy
(c) fails to make payment within 45 days of the due date

5.3 Effect of Termination. Upon termination, Service Provider shall deliver all completed 
Work Product and Client shall pay all amounts due for work performed.

--- Page 6 ---

6. LIABILITY AND INDEMNIFICATION

6.1 Limitation of Liability. Neither party's total liability shall exceed the total fees 
paid or payable under this Agreement ($450,000).

6.2 Exclusion. Neither party shall be liable for indirect, consequential, special, or 
punitive damages, loss of revenue, or loss of data.

6.3 Indemnification. Service Provider shall indemnify Client against any third-party claims 
arising from (a) infringement of intellectual property rights or (b) negligence or willful 
misconduct of Service Provider.

7. NON-COMPETE AND NON-SOLICITATION

7.1 Non-compete. During the term of this Agreement and for 12 months after termination, 
Service Provider shall not provide substantially similar services to Client's direct 
competitors as listed in Exhibit B.

7.2 Non-solicitation. Neither party shall solicit or hire the other party's employees 
for 18 months after termination without prior written consent.

--- Page 7 ---

8. GENERAL PROVISIONS

8.1 Governing Law. This Agreement shall be governed by the laws of the State of California.

8.2 Dispute Resolution. Any disputes shall first be submitted to mediation. If mediation 
fails within 30 days, disputes shall be resolved by binding arbitration under JAMS rules 
in San Francisco, California.

8.3 Force Majeure. Neither party shall be liable for delays caused by circumstances beyond 
reasonable control, including natural disasters, pandemics, or government actions.

8.4 Assignment. Neither party may assign this Agreement without prior written consent, 
except in connection with a merger or acquisition.

8.5 Entire Agreement. This Agreement, including all Exhibits, constitutes the entire 
agreement between the parties and supersedes all prior negotiations and agreements.

8.6 Amendments. This Agreement may only be modified by a written instrument signed by 
both parties.

IN WITNESS WHEREOF, the parties have executed this Agreement as of the Effective Date.

TechCorp Solutions Inc.          CloudBuild LLC
By: Sarah Chen, CEO              By: Michael Torres, Managing Partner
Date: January 15, 2026           Date: January 15, 2026
"""

DEMO_QUESTIONS = [
    "What is the total project fee?",
    "When does the contract expire?",
    "Are there any non-compete clauses?",
    "What happens if a payment is late?",
    "Who owns the code after the project?",
    "What are the termination conditions?",
    "What is the confidentiality duration?",
    "Which state's laws govern this contract?",
]


# ─── Sidebar ───
with st.sidebar:
    st.markdown("## 📄 Contract Analyzer")
    st.markdown("---")

    has_secrets = False
    try:
        has_secrets = bool(st.secrets["CLAUDE_API_KEY"])
    except Exception:
        pass

    if has_secrets:
        sidebar_claude = ""
    else:
        sidebar_claude = st.text_input("Claude API Key", type="password")

    st.markdown("---")
    st.markdown("### 🧠 How RAG Works")
    st.caption("1. Upload PDF → extract text")
    st.caption("2. Split into small chunks (500 words)")
    st.caption("3. Store chunks in vector database")
    st.caption("4. You ask a question")
    st.caption("5. Vector DB finds relevant chunks")
    st.caption("6. Claude answers using ONLY those chunks")
    st.markdown("---")
    st.caption("This is Retrieval-Augmented Generation (RAG) — AI answers from YOUR documents, not its training data.")
    st.markdown("---")
    st.markdown("<div style='text-align:center;color:#475569;font-size:0.8rem;'>Powered by ChromaDB + Claude AI</div>", unsafe_allow_html=True)


# ─── Main ───
st.markdown(
    "<h1 style='text-align:center;margin-bottom:0;'>📄 Contract Analyzer</h1>"
    "<p style='text-align:center;color:#0ea5e9 !important;font-size:1.1rem;margin-top:0.25rem;'>"
    "Upload a contract → ask questions → AI answers from the document only</p>",
    unsafe_allow_html=True)

st.markdown("")

# Upload or demo
col_upload, col_demo = st.columns([3, 1])
with col_upload:
    uploaded_file = st.file_uploader("Upload a PDF contract", type=["pdf"], label_visibility="collapsed")
with col_demo:
    st.markdown("<div style='height:0.1rem'></div>", unsafe_allow_html=True)
    use_demo = st.button("📋 Use Demo Contract")

# Handle demo
if use_demo:
    st.session_state["demo_mode"] = True
    st.session_state.pop("collection", None)  # Reset collection
    st.session_state.pop("chat_history", None)

# Process document
if uploaded_file or st.session_state.get("demo_mode"):
    
    # Check if we need to process a new document
    if "collection" not in st.session_state:
        claude_key = get_key("CLAUDE_API_KEY", sidebar_claude)
        
        with st.status("📄 Processing document...", expanded=True) as status:
            # BLOCK 1: Extract text
            st.write("📄 Extracting text from document...")
            if uploaded_file:
                doc_text = extract_text_from_pdf(uploaded_file)
                doc_name = uploaded_file.name
            else:
                doc_text = DEMO_CONTRACT
                doc_name = "Demo: Services Agreement (TechCorp ↔ CloudBuild)"
            
            if not doc_text.strip():
                st.error("Could not extract text from this PDF. It might be scanned/image-based.")
                st.stop()
            
            # BLOCK 2: Chunk the text
            st.write("✂️ Splitting into searchable chunks...")
            chunks = chunk_text(doc_text, chunk_size=300, overlap=50)
            
            # BLOCK 3: Store in vector database
            st.write("🧠 Building vector database...")
            collection = create_vector_store(chunks)
            
            # Save to session state
            st.session_state["collection"] = collection
            st.session_state["chunks"] = chunks
            st.session_state["doc_text"] = doc_text
            st.session_state["doc_name"] = doc_name
            st.session_state["chat_history"] = []
            
            word_count = len(doc_text.split())
            status.update(
                label=f"✅ Document processed — {word_count} words, {len(chunks)} chunks indexed",
                state="complete", expanded=False
            )
    
    # Show document info
    doc_name = st.session_state.get("doc_name", "Unknown")
    chunks = st.session_state.get("chunks", [])
    doc_text = st.session_state.get("doc_text", "")
    
    st.markdown("")
    m1, m2, m3 = st.columns(3)
    m1.metric("📄 Document", doc_name[:30])
    m2.metric("📝 Words", f"{len(doc_text.split()):,}")
    m3.metric("🧩 Chunks", len(chunks))
    
    # Show document preview
    with st.expander("📄 Document Preview"):
        st.text(doc_text[:2000] + ("..." if len(doc_text) > 2000 else ""))
    
    st.markdown("")
    
    # Suggested questions
    st.markdown("### 💡 Try asking:")
    question_cols = st.columns(4)
    for i, q in enumerate(DEMO_QUESTIONS):
        with question_cols[i % 4]:
            if st.button(q, key=f"q_{i}"):
                st.session_state["pending_question"] = q
    
    st.markdown("")
    st.markdown("---")
    
    # Chat input
    user_question = st.text_input(
        "Ask a question about the document",
        placeholder="e.g. What are the payment terms?",
    )
    
    ask_btn = st.button("🔍 Ask")
    
    # Use button question or typed question
    pending = st.session_state.pop("pending_question", None)
    active_question = pending or (user_question.strip() if ask_btn else None)
    
    # Process question
    if active_question:
        claude_key = get_key("CLAUDE_API_KEY", sidebar_claude)
        collection = st.session_state.get("collection")
        
        if not claude_key:
            st.error("Claude API key required.")
            st.stop()
        
        if not collection:
            st.error("Please upload a document first.")
            st.stop()
        
        start_time = time.time()
        
        # BLOCK 4: Retrieve relevant chunks
        relevant_chunks = search_relevant_chunks(collection, active_question, top_k=5)
        
        # BLOCK 5: Generate answer with Claude
        chat_history = st.session_state.get("chat_history", [])
        answer = generate_answer(active_question, relevant_chunks, claude_key, chat_history)
        
        elapsed = time.time() - start_time
        
        # Save to chat history
        chat_history.append({
            "question": active_question,
            "answer": answer,
            "sources": relevant_chunks,
            "time": elapsed,
        })
        st.session_state["chat_history"] = chat_history
    
    # Display chat history
    chat_history = st.session_state.get("chat_history", [])
    
    if chat_history:
        st.markdown("")
        st.markdown("### 💬 Conversation")
        
        for msg in chat_history:
            # User question
            st.markdown(f"<div class='chat-user'>🧑 <strong>{msg['question']}</strong></div>", unsafe_allow_html=True)
            
            # AI answer
            st.markdown(f"<div class='chat-ai'>🤖 {msg['answer']}</div>", unsafe_allow_html=True)
            
            # Source chunks used
            with st.expander(f"📚 Sources used ({len(msg['sources'])} chunks, {msg['time']:.1f}s)"):
                for src in msg["sources"]:
                    relevance_pct = int(src["relevance"] * 100)
                    st.markdown(
                        f"<div class='source-card'>"
                        f"<strong>{src['chunk_id']}</strong> — {relevance_pct}% relevant<br>"
                        f"<span style='color:#94a3b8 !important;font-size:0.8rem;'>{src['text'][:200]}...</span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
        
        # Download conversation
        st.markdown("---")
        report = {
            "document": st.session_state.get("doc_name", ""),
            "total_chunks": len(st.session_state.get("chunks", [])),
            "conversation": [
                {"question": m["question"], "answer": m["answer"], "time": m["time"]}
                for m in chat_history
            ],
            "analyzed_at": datetime.now().isoformat(),
        }
        st.download_button(
            "📥 Download Conversation (JSON)",
            data=json.dumps(report, indent=2),
            file_name=f"contract_analysis_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json",
        )
    
    st.markdown(
        "<p style='text-align:center;margin-top:2rem;color:#64748b !important;font-size:0.8rem;'>"
        "RAG: Retrieval-Augmented Generation — AI answers from your document, not training data"
        "<br>⚠️ Always verify AI-generated analysis against the original document.</p>",
        unsafe_allow_html=True)
