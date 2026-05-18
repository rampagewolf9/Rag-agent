import streamlit as st
import requests

st.set_page_config(page_title="Mirobs Chatbot")
st.title("AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about doc.pdf..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Stream the response
        response = requests.post(
            "http://127.0.0.1:8000/ask",
            json={"question": prompt},
            stream=True # Tell requests to stream
        )
        
        # Generator for Streamlit's write_stream
        def get_content():
            for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                yield chunk

        full_response = st.write_stream(get_content())
        st.session_state.messages.append({"role": "assistant", "content": full_response})