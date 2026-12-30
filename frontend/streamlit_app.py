import os

import streamlit as st
import requests
import json
import time
from auth import is_authenticated, logout
from login import render_login
from register import render_register

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="",
    layout="wide"
)

if not is_authenticated():
    st.title("Document Assistant")
    login_tab, register_tab = st.tabs(["Login", "Register"])
    with login_tab:
        render_login()
    with register_tab:
        render_register()
    if not is_authenticated():
        st.stop()

# Initialize session state
if "document_id" not in st.session_state:
    st.session_state.document_id = None
    st.session_state.messages = []
    st.session_state.processing = False
    st.session_state.chat_history = []  # NEW: For memory
    st.session_state.use_memory = False  # NEW: Toggle memory

st.title("RAG Document Q&A System")
st.markdown("Upload a PDF and ask questions about its content")

# Sidebar
with st.sidebar:
    if st.button("Logout"):
        logout()
        st.rerun()

    st.header("Upload Document")
    
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        disabled=st.session_state.processing
    )
    
    if uploaded_file and not st.session_state.document_id:
        if st.button("Process Document", type="primary"):
            st.session_state.processing = True
            with st.spinner("Processing PDF... This may take a moment."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
                    response = requests.post(f"{API_URL}/upload", files=files)
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state.document_id = data["document_id"]
                        st.session_state.messages = []
                        st.session_state.chat_history = []  # Clear memory
                        st.success(f"Document processed!")
                    else:
                        st.error(f"Upload failed: {response.text}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
            st.session_state.processing = False
            st.rerun()
    
    st.divider()
    
    # NEW: Feature toggles
    st.header("Settings")
    
    use_streaming = st.checkbox("Enable Streaming", value=True)
    use_memory = st.checkbox("Enable Conversation Memory", value=False)
    
    if use_memory and st.button("Clear Memory"):
        st.session_state.chat_history = []
        try:
            requests.post(f"{API_URL}/memory/clear")
            st.success("Memory cleared!")
        except:
            pass
        st.rerun()
    
    st.divider()
    
    st.header("Existing Documents")
    try:
        docs_res = requests.get(f"{API_URL}/documents")
        if docs_res.status_code == 200:
            docs = docs_res.json()
            if docs:
                options = {d["id"]: d["filename"] for d in docs}
                current_index = 0
                if st.session_state.document_id in options:
                    current_index = list(options.keys()).index(st.session_state.document_id)
                
                selected_doc_id = st.selectbox(
                    "Select a document",
                    options=list(options.keys()),
                    format_func=lambda x: options[x],
                    index=current_index if current_index < len(options) else 0
                )
                
                if selected_doc_id != st.session_state.document_id:
                    st.session_state.document_id = selected_doc_id
                    st.session_state.messages = []
                    st.session_state.chat_history = []
                    st.rerun()
                
                if st.session_state.document_id:
                    st.success(f"Active: {options.get(st.session_state.document_id, 'Unknown')}")
                    if st.button("Delete Document"):
                        with st.spinner("Deleting..."):
                            del_res = requests.delete(f"{API_URL}/documents/{st.session_state.document_id}")
                            if del_res.status_code == 200:
                                st.session_state.document_id = None
                                st.session_state.messages = []
                                st.session_state.chat_history = []
                                st.rerun()
                            else:
                                st.error(f"Failed to delete: {del_res.text}")
            else:
                st.info("No documents found.")
    except Exception as e:
        st.error(f"Failed to load documents: {str(e)}")
    
    st.divider()
    
    st.header("Status")
    try:
        health = requests.get(f"{API_URL}/health")
        if health.status_code == 200:
            st.success("Backend: Online")
            st.caption(f"Version: {health.json().get('version', 'Unknown')}")
        else:
            st.warning("Backend: Issues")
    except:
        st.error("Backend: Offline")

# Main chat area
if st.session_state.document_id:
    st.markdown("### Ask Questions About Your Document")
    
    # NEW: Display memory status
    if use_memory and st.session_state.chat_history:
        st.info(f"Memory active - {len(st.session_state.chat_history)//2} exchanges")
    
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("View Sources"):
                    for i, src in enumerate(msg["sources"], 1):
                        similarity = src.get("similarity")
                        score = f"{similarity:.3f}" if similarity is not None else "N/A"
                        st.markdown(f"**Source {i}** - Page {src.get('page', '?')} (Similarity: {score})")
                        st.caption(src["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your document..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get response
        with st.chat_message("assistant"):
            try:
                if use_streaming:
                    # NEW: Streaming
                    st.write("**Response:**")
                    answer_placeholder = st.empty()
                    full_answer = ""
                    sources = []
                    
                    response = requests.post(
                        f"{API_URL}/ask/stream",
                        json={
                            "question": prompt,
                            "document_id": st.session_state.document_id,
                            "chat_history": st.session_state.chat_history,
                            "use_memory": use_memory
                        },
                        stream=True
                    )
                    
                    for line in response.iter_lines():
                        if line:
                            try:
                                data = json.loads(line.decode('utf-8'))
                                if data.get("type") == "token":
                                    full_answer += data["content"]
                                    answer_placeholder.markdown(full_answer)
                                elif data.get("type") == "sources":
                                    sources = data["sources"]
                                elif data.get("type") == "error":
                                    st.error(data["content"])
                            except json.JSONDecodeError:
                                continue
                    
                    # Show sources after streaming
                    if sources:
                        with st.expander("View Sources"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**Source {i}** - Page {src.get('page', '?')}")
                                st.caption(src["content"])
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_answer,
                        "sources": sources
                    })

                    if use_memory:
                        st.session_state.chat_history.append({"role": "user", "content": prompt})
                        st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
                    
                elif use_memory:
                    # NEW: With memory
                    response = requests.post(
                        f"{API_URL}/ask/memory",
                        json={
                            "question": prompt,
                            "document_id": st.session_state.document_id,
                            "chat_history": st.session_state.chat_history
                        }
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        st.markdown(data["answer"])
                        
                        # Update chat history
                        st.session_state.chat_history.append({"role": "user", "content": prompt})
                        st.session_state.chat_history.append({"role": "assistant", "content": data["answer"]})
                        
                        if data["sources"]:
                            with st.expander("View Sources"):
                                for i, src in enumerate(data["sources"], 1):
                                    st.markdown(f"**Source {i}** - Page {src.get('page', '?')}")
                                    st.caption(src["content"])
                        
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": data["answer"],
                            "sources": data["sources"]
                        })
                    else:
                        st.error(f"Error: {response.text}")
                
                else:
                    # Standard (your existing code)
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": prompt,
                            "document_id": st.session_state.document_id
                        }
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        st.markdown(data["answer"])
                        
                        if data["sources"]:
                            with st.expander("View Sources"):
                                for i, src in enumerate(data["sources"], 1):
                                    similarity = src.get("similarity")
                                    score = f"{similarity:.3f}" if similarity is not None else "N/A"
                                    st.markdown(f"**Source {i}** - Page {src.get('page', '?')} (Similarity: {score})")
                                    st.caption(src["content"])
                        
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": data["answer"],
                            "sources": data["sources"]

                        })
                    else:
                        st.error(f"Error: {response.text}")
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
else:
    st.info("Upload a PDF to get started!")
    st.markdown("""
    ### How it works:
    1. Upload a PDF document
    2. The system extracts text and creates embeddings
    3. Ask questions about the document
    4. Get answers with source citations
    """)