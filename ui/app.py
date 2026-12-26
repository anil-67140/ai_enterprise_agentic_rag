import uuid

import requests
import streamlit as st

st.set_page_config(page_title="Local Agentic RAG")
st.title("Local Agentic RAG")
st.session_state.setdefault("thread", str(uuid.uuid4()))
st.session_state.setdefault("chat", [])
if st.sidebar.button("New chat"):
    st.session_state.thread, st.session_state.chat = str(uuid.uuid4()), []
for role, text in st.session_state.chat:
    st.chat_message(role).markdown(text)

if q := st.chat_input("Ask about the documents"):
    st.chat_message("user").markdown(q)
    with st.chat_message("assistant"), st.spinner("Thinking (slower on CPU)..."):
        try:
            r = requests.post("http://localhost:8000/query",
                              json={"q": q, "thread_id": st.session_state.thread}, timeout=600)
            r.raise_for_status()
            data = r.json()
        except requests.RequestException as e:
            st.error(f"Backend error: {getattr(e.response, 'text', e)}")
            st.stop()
        st.markdown(data["answer"])
        st.caption(f"{data['seconds']}s | " + " → ".join(data["steps"]))
        for i, d in enumerate(data["sources"], 1):
            with st.expander(f"[{i}] {d['source']}"):
                st.text(d["text"])
    st.session_state.chat += [("user", q), ("assistant", data["answer"])]
