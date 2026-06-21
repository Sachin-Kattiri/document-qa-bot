import streamlit as st
from query import query_rag_pipeline

st.set_page_config(page_title="Document Q&A Bot", page_icon="📄")

st.title("📄 Document Q&A Bot")
st.caption("Ask questions about the documents in your data/ folder. Answers are grounded with source citations.")

query = st.text_input("Ask a question about your documents:")

if query:
    with st.spinner("Searching documents..."):
        result = query_rag_pipeline(query)

    st.markdown("### Answer")
    st.write(result["answer"])

    if result["citations"]:
        st.markdown("### Citations")
        for c in result["citations"]:
            st.markdown(f"- {c}")
