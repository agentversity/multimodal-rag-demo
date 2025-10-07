import os, io, base64, tempfile
import streamlit as st
from mm_rag.settings import Settings
from mm_rag.pipeline import MMRAGPipeline

st.set_page_config(page_title="Multimodal RAG (Local)", layout="wide")
st.title("🔎📷 Multimodal RAG – Local Demo")

with st.sidebar:
    st.header("Provider & Model")
    provider = st.selectbox("Provider", ["ollama", "openai"], index=0)
    ollama_model = st.text_input("Ollama model (vision)", value=os.getenv("OLLAMA_MODEL", "llama3.2-vision"))
    openai_model = st.text_input("OpenAI model (vision)", value=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    st.caption("Switch providers/models here or via .env")

st.write("This app performs **local retrieval** over your `data/` folder using CLIP embeddings, then sends the context to a **vision LLM** for grounded answers.")

col1, col2 = st.columns([2,1])

with col1:
    st.subheader("Query")
    question = st.text_area("Ask a question", "Explain the solar panel diagram")
    uploaded_images = st.file_uploader("Optional: add a query image", type=["png","jpg","jpeg","webp"], accept_multiple_files=True)

with col2:
    st.subheader("Index")
    data_dir = st.text_input("Data folder", value="data")
    index_dir = st.text_input("Index folder", value="index")
    if st.button("Build / Rebuild Index"):
        st.info("Building embeddings and ANN index...")
        st.session_state["status"] = "Building"
        try:
            pipe = MMRAGPipeline(Settings())
            pipe.ingest(data_dir, index_dir)
            st.success(f"Index built at: {index_dir}")
        except Exception as e:
            st.error(f"Failed to build index: {e}")

run = st.button("Run RAG")
if run:
    imgs_tmp_paths = []
    if uploaded_images:
        for f in uploaded_images:
            # Persist uploaded files to temp
            suffix = os.path.splitext(f.name)[1]
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tf.write(f.read())
            tf.flush(); tf.close()
            imgs_tmp_paths.append(tf.name)

    try:
        st.info("Retrieving and generating…")
        st.session_state["status"] = "Running"
        # Create settings on-the-fly to allow UI provider selection
        st_env_provider = os.environ.get("PROVIDER", "ollama")
        os.environ["PROVIDER"] = provider  # override for this run
        if provider == "ollama":
            if ollama_model:
                os.environ["OLLAMA_MODEL"] = ollama_model
        else:
            if openai_model:
                os.environ["OPENAI_MODEL"] = openai_model
        pipe = MMRAGPipeline(Settings())
        ans = pipe.answer(index_dir=index_dir, question=question, query_images=imgs_tmp_paths or None, top_k=6, provider=provider, model=(ollama_model if provider=="ollama" else openai_model))
        st.success("Done")
        st.subheader("Answer")
        st.write(ans)
    except Exception as e:
        st.error(f"Failed to run RAG: {e}")
