import streamlit as st
from pypdf import PdfReader  # Fixed: Modern, maintained package
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# === Page Config & Custom Styling ===
st.set_page_config(page_title="Info Genie 🌀", layout="wide")

st.markdown("""
    <style>
        .title h1 {
            font-size: 5em;
            color: #ff1493;
            font-family: 'Comic Sans MS', cursive, sans-serif;
            text-align: center;
            text-shadow: 3px 3px #ff69b4;
        }
        .title h2 {
            font-size: 2.5em;
            color: #ff69b4;
            font-family: 'Comic Sans MS', cursive, sans-serif;
            text-align: center;
            margin-top: -20px;
        }
        .chatbot {
            background-color: transparent;
            color: #ffffff;
            border-radius: 15px;
            padding: 20px;
            font-size: 1.3em;
            font-family: 'Comic Sans MS', cursive, sans-serif;
            animation: bounce 1.5s infinite;
            text-align: center;
        }
        @keyframes bounce {
            0% { transform: translateY(0); }
            50% { transform: translateY(-10px); }
            100% { transform: translateY(0); }
        }
        .sidebar .stButton button {
            background-color: #ff1493;
            color: white;
            font-size: 1.2em;
            border-radius: 10px;
        }
        /* BEAUTIFUL FIXED FOOTER - Dark frosted glass style */
        .footer {
            position: fixed;
            bottom: 0;
            left: 0;
            width: 100%;
            text-align: center;
            color: #ff69b4;
            padding: 1rem;
            background: rgba(0, 0, 0, 0.7);
            backdrop-filter: blur(10px);
            border-top: 2px solid #ff1493;
            font-family: 'Comic Sans MS', cursive, sans-serif;
            font-size: 1.1em;
            z-index: 1000;
            text-shadow: 0 0 10px #ff1493;
        }
        .prompt, .response {
            border: 2px solid #ff69b4;
            border-radius: 10px;
            padding: 15px;
            margin: 10px 0;
            background-color: rgba(255, 105, 180, 0.2);
            font-family: 'Arial', sans-serif;
            font-size: 1.2em;
        }
        .prompt {
            color: #ff1493;
            font-weight: bold;
        }
        .response {
            color: #000000;
        }
    </style>
""", unsafe_allow_html=True)

# === Header ===
st.markdown("""
    <div class="title">
        <h1>Info Genie 🌀</h1>
        <h2>Your Crazy Smart Document Wizard!</h2>
    </div>
    <div class="chatbot">
        <p>Heyyy! I'm Info Genie, and I'm here to make your PDFs spill all their juicy secrets! Drop in your files, ask me anything, and I'll give you answers faster than a lightning bolt ⚡!</p>
    </div>
""", unsafe_allow_html=True)

# === Helper Functions ===
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except:
        st.error("🔑 Google API Key not found! Please add it to .streamlit/secrets.toml")
        st.stop()

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    st.success(f"✅ Magic complete! Processed {len(text_chunks)} chunks. Ask away!")

def get_rag_chain():
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except:
        st.error("🔑 API Key missing!")
        st.stop()

    prompt_template = """
    Answer the question as comprehensively as possible using only the provided context.
    If the answer is not available in the context, say "Answer is not available in the documents."

    Context:\n{context}\n
    Question:\n{question}\n

    Answer:
    """
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3,
        google_api_key=api_key
    )
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)

# Initialize chat history
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

def user_input(user_question):
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
        vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        docs = vector_store.similarity_search(user_question)

        if not docs:
            answer = "No relevant information found in the documents."
        else:
            chain = get_rag_chain()
            response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
            answer = response["output_text"]

    except Exception as e:
        answer = "Oops! Please make sure you've uploaded and processed your PDFs first. 🌀"

    st.session_state.conversation_history.append(f"User: {user_question}")
    st.session_state.conversation_history.append(f"Genie: {answer}")

# === Main App ===
def main():
    st.sidebar.title("🎉 Info Genie Settings")
    with st.sidebar:
        st.subheader("📄 Upload your PDFs")
        pdf_docs = st.file_uploader("Drag and Drop your PDF files here", accept_multiple_files=True, type="pdf")

        if st.button("🎉 Let the Magic Happen!"):
            if pdf_docs:
                with st.spinner("🌀 Unleashing Genie Powers... Hold tight!"):
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_text_chunks(raw_text)
                    get_vector_store(text_chunks)
            else:
                st.warning("⚠️ Please upload at least one PDF to begin!")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='chat-container'>", unsafe_allow_html=True)

    for entry in st.session_state.conversation_history:
        if entry.startswith("User:"):
            question = entry[6:]
            st.markdown(f"<div class='prompt'>💬 {question}</div>", unsafe_allow_html=True)
        elif entry.startswith("Genie:"):
            answer = entry[7:]
            st.markdown(f"<div class='response'>🌀 {answer}</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='text-input-container'>", unsafe_allow_html=True)

    user_question = st.text_input(
        "Ask a question",
        key="user_question",
        placeholder="Enter a prompt here...",
        label_visibility="collapsed"
    )

    st.markdown("""
        <div class="input-icons">
            <span class="icon">💡</span>
            <span class="icon">🌙</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if user_question:
        with st.spinner("🌀 Genie is thinking..."):
            user_input(user_question)
        st.rerun()

    # === Magical Footer ===
    st.markdown("""
    <div class="footer">
        <p>🎉 Built with Fun by the 🌀 Info Genie Team 🤪</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()