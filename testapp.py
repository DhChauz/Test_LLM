import streamlit as st
import os
import fitz  # PyMuPDF for PDF
import docx
import numpy as np
from textblob import TextBlob
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import Dataset
import torch

# LangChain + ChromaDB
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate

# Configure Gemini API
import google.generativeai as genai
GEMINI_API_Key = "AIzaSyDf-WLs4A80-LLzQ1t0wLlQazZBrEZGPWQ"
genai.configure(api_key=GEMINI_API_Key)

# Session state initialization
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
if "show_login_form" not in st.session_state:
    st.session_state.show_login_form = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "use_local_model" not in st.session_state:
    st.session_state.use_local_model = False
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

# Apply theme CSS globally
def apply_theme():
    if st.session_state.theme == "Dark":
        st.markdown("""
            <style>
            body, .stApp { background-color: #121212; color: #FFFFFF; }
            .stButton>button { background-color: #333333; color: #FFFFFF; }
            .stTextInput>div>input, .stSelectbox>div>div>input { background-color: #1E1E1E; color: #FFFFFF; }
            </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <style>
            body, .stApp { background-color: #FFFFFF; color: #000000; }
            .stButton>button { background-color: #F0F0F0; color: #000000; }
            </style>
        """, unsafe_allow_html=True)

apply_theme()

# Top bar with Admin Login button
col1, col2 = st.columns([8, 2])
with col2:
    if st.button("🔐 Admin Login"):
        st.session_state.show_login_form = True

# Admin login form
if st.session_state.show_login_form and not st.session_state.is_admin:
    st.subheader("Admin Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username == "admin" and password == "admin123":
            st.session_state.is_admin = True
            st.session_state.show_login_form = False
            st.success("Login successful! Redirecting to Admin Page...")
            st.experimental_rerun()
        else:
            st.error("Invalid credentials")

# Admin Dashboard
if st.session_state.is_admin:
    st.markdown("<h2 style='text-align:center;'>Admin Dashboard</h2>", unsafe_allow_html=True)
    st.write("Manage chatbot settings and documents here:")

    # Theme toggle
    st.session_state.theme = st.radio("Select Theme", ["Light", "Dark"], index=0)
    apply_theme()

    # Logout button
    if st.button("🚪 Logout"):
        st.session_state.is_admin = False
        st.success("Logged out successfully! Redirecting to Home Page...")
        st.experimental_rerun()

    # Admin controls
    model_choice = st.selectbox("Choose Gemini Model", [
            "embedding-gecko-001",
            "gemini-1.5-pro-latest",
            "gemini-1.5-pro-002",
            "gemini-1.5-pro",
            "gemini-1.5-flash-latest",
            "gemini-1.5-flash",
            "gemini-1.5-flash-002",
            "gemini-1.5-flash-8b",
            "gemini-1.5-flash-8b-001",
            "gemini-1.5-flash-8b-latest",
            "gemini-2.5-pro-preview-03-25",
            "gemini-2.5-flash-preview-05-20",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite-preview-06-17",
            "gemini-2.5-pro-preview-05-06",
            "gemini-2.5-pro-preview-06-05",
            "gemini-2.5-pro",
            "gemini-2.0-flash-exp",
            "gemini-2.0-flash",
            "gemini-2.0-flash-001",
            "gemini-2.0-flash-exp-image-generation",
            "gemini-2.0-flash-lite-001",
            "gemini-2.0-flash-lite",
            "gemini-2.0-flash-preview-image-generation",
            "gemini-2.0-flash-lite-preview-02-05",
            "gemini-2.0-flash-lite-preview",
            "gemini-2.0-pro-exp",
            "gemini-2.0-pro-exp-02-05",
            "gemini-exp-1206",
            "gemini-2.0-flash-thinking-exp-01-21",
            "gemini-2.0-flash-thinking-exp",
            "gemini-2.0-flash-thinking-exp-1219",
            "gemini-2.5-flash-preview-tts",
            "gemini-2.5-pro-preview-tts",
            "learnlm-2.0-flash-experimental",
            "gemma-3-1b-it",
            "gemma-3-4b-it",
            "gemma-3-12b-it",
            "gemma-3-27b-it",
            "gemma-3n-e4b-it",
            "gemma-3n-e2b-it",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash-image-preview",
            "embedding-001",
            "text-embedding-004",
            "gemini-embedding-exp-03-07",
            "gemini-embedding-exp",
            "gemini-embedding-001",
            "aqa",
            "imagen-3.0-generate-002",
            "imagen-4.0-generate-preview-06-06",
            "imagen-4.0-ultra-generate-preview-06-06",
            "imagen-4.0-generate-001",
            "imagen-4.0-ultra-generate-001",
            "imagen-4.0-fast-generate-001",
            "veo-2.0-generate-001",
            "veo-3.0-generate-preview",
            "veo-3.0-fast-generate-preview",
            "veo-3.0-generate-001",
            "veo-3.0-fast-generate-001",
            "gemini-2.5-flash-preview-native-audio-dialog",
            "gemini-2.5-flash-exp-native-audio-thinking-dialog",
            "gemini-2.0-flash-live-001",
            "gemini-live-2.5-flash-preview",
            "gemini-2.5-flash-live-preview",
            "gemini-2.5-flash-native-audio-latest",
            "gemini-2.5-flash-native-audio-preview-09-2025"
        ])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)
    max_output_tokens = st.slider("Max Tokens", 50, 1000, 256)
    rag_enabled = st.checkbox("Enable RAG", value=True)
    chunk_size = st.slider("Chunk Size (characters)", 500, 2000, 1000)
    top_k = st.slider("Top-K Chunks for Retrieval", 1, 10, 3)
    similarity_threshold = st.slider("Similarity Score Threshold", 0.0, 1.0, 0.5)
    st.session_state.use_local_model = st.checkbox("Use Local Fine-Tuned Model", value=False)

    uploaded_file = st.file_uploader("Upload PDF or Word Document", type=["pdf", "docx"])

    if uploaded_file and rag_enabled:
        st.write("Processing document...")
        text = ""
        if uploaded_file.name.endswith(".pdf"):
            doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            for page in doc:
                text += page.get_text()
        elif uploaded_file.name.endswith(".docx"):
            doc = docx.Document(uploaded_file)
            for para in doc.paragraphs:
                text += para.text + "\n"

        st.session_state.chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

        # Create ChromaDB vector store
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.session_state.vectorstore = Chroma(collection_name="docs", embedding_function=embedding_model, persist_directory="./chroma_db")
        st.session_state.vectorstore.add_texts(st.session_state.chunks)
        st.session_state.vectorstore.persist()
        st.success(f"Document indexed successfully with chunk size {chunk_size}!")

        # Train Model Button
        if st.button("✅ Train Model"):
            st.write("Starting fine-tuning process...")
            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                # Step 1: Prepare dataset
                status_text.text("Preparing dataset...")
                progress_bar.progress(10)
                dataset = Dataset.from_dict({"text": st.session_state.chunks})

                # Step 2: Load tokenizer and model
                status_text.text("Loading base model...")
                progress_bar.progress(30)
                model_name = "gpt2"
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                tokenizer.pad_token = tokenizer.eos_token

                def tokenize(batch):
                    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=512)

                tokenized_dataset = dataset.map(tokenize, batched=True)

                # Step 3: Load model
                model = AutoModelForCausalLM.from_pretrained(model_name)

                # Step 4: Training arguments
                status_text.text("Configuring training...")
                progress_bar.progress(50)
                training_args = TrainingArguments(
                    output_dir="./fine_tuned_model",
                    overwrite_output_dir=True,
                    num_train_epochs=1,
                    per_device_train_batch_size=2,
                    save_steps=10_000,
                    save_total_limit=2,
                    logging_dir="./logs",
                    logging_steps=100,
                )

                # Step 5: Trainer
                status_text.text("Training in progress...")
                progress_bar.progress(70)
                trainer = Trainer(
                    model=model,
                    args=training_args,
                    train_dataset=tokenized_dataset,
                )

                trainer.train()

                # Step 6: Save model
                status_text.text("Saving fine-tuned model...")
                progress_bar.progress(90)
                model.save_pretrained("./fine_tuned_model")
                tokenizer.save_pretrained("./fine_tuned_model")

                progress_bar.progress(100)
                status_text.text("✅ Training completed successfully!")
                st.success("Model fine-tuned and saved at ./fine_tuned_model")

            except Exception as e:
                st.error(f"Error during training: {e}")

    st.info("Admin settings applied globally.")
    st.stop()  # Stop rendering normal UI when admin page is active

# Home Page (Normal User)
st.markdown("<h1 style='text-align:center;'>📚 Gemini Chatbot</h1>", unsafe_allow_html=True)

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div style='background:#DCF8C6;padding:10px;border-radius:10px;margin:5px;float:right;max-width:70%;'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div style='background:#E8E8E8;padding:10px;border-radius:10px;margin:5px;float:left;max-width:70%;'>{msg['content']}</div>", unsafe_allow_html=True)

# User input
if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.markdown(f"<div style='background:#DCF8C6;padding:10px;border-radius:10px;margin:5px;float:right;max-width:70%;'>{prompt}</div>", unsafe_allow_html=True)

    # Retrieve context using LangChain
    context = ""
    sources = []
    if st.session_state.vectorstore:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": top_k})
        docs = retriever.get_relevant_documents(prompt)

        for doc in docs:
            sources.append(doc.page_content[:200] + "...")
        context = "\n".join([doc.page_content for doc in docs])

    # Display sources only
    if sources:
        st.markdown("**Sources used:**")
        for src in sources:
            st.markdown(f"- {src}")

    # Prepare prompt
    full_prompt = (
        f"You are a helpful assistant. Use ONLY the following context to answer the question. "
        f"If the answer is not in the context, say 'I don't know'.\n\nContext:\n{context}\n\nQuestion: {prompt}"
    ) if context else prompt

    # Generate response
    if st.session_state.use_local_model:
        tokenizer = AutoTokenizer.from_pretrained("./fine_tuned_model")
        model = AutoModelForCausalLM.from_pretrained("./fine_tuned_model")
        inputs = tokenizer(full_prompt, return_tensors="pt")
        outputs = model.generate(**inputs, max_length=256)
        bot_reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
    else:
        response = genai.GenerativeModel(model_choice).generate_content(
            full_prompt,
            generation_config={"temperature": temperature, "max_output_tokens": max_output_tokens}
        )
        bot_reply = response.text

    # Confidence score
    confidence_score = 1.0
    if hasattr(response, "candidates") and response.candidates:
        candidate = response.candidates[0]
        if getattr(candidate, "finish_reason", "") != "STOP":
            confidence_score -= 0.3
        safety_ratings = getattr(candidate, "safety_ratings", [])
        if safety_ratings:
            avg_risk = sum(getattr(r, "probability", 0.0) for r in safety_ratings) / len(safety_ratings)
            confidence_score -= avg_risk * 0.5
    confidence_score = max(0.0, min(confidence_score, 1.0))

    # Sentiment analysis
    sentiment = TextBlob(bot_reply).sentiment.polarity
    sentiment_label = "😊 Positive" if sentiment > 0.2 else "😠 Negative" if sentiment < -0.2 else "😐 Neutral"
    sentiment_color = "green" if sentiment > 0.2 else "red" if sentiment < -0.2 else "orange"

    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    st.markdown(f"<div style='background:#E8E8E8;padding:10px;border-radius:10px;margin:5px;float:left;max-width:70%;'>{bot_reply}</div>", unsafe_allow_html=True)

    st.markdown(f"<div style='background-color:green;color:white;padding:5px;border-radius:8px;'>Confidence: {confidence_score:.2f}</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='background-color:{sentiment_color};color:white;padding:5px;border-radius:8px;'>Sentiment: {sentiment_label}</div>", unsafe_allow_html=True)
    st.progress(confidence_score)
