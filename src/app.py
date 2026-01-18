import streamlit as st
import os
import time
from scraper import WebScraper
from database import VectorStoreManager
from model import ChatBot, FineTunedChatBot
from dotenv import load_dotenv

load_dotenv()

def main():
    st.set_page_config(page_title="Legal Chatbot - Escrow Regulations", layout="wide")
    st.title("⚖️ Legal Chatbot - Escrow Regulations")
    st.markdown("---")

    # Initialize managers
    db_manager = VectorStoreManager(persist_directory="./chroma_db")
    
    # Check if data exists, if not scrape
    json_path = "data/parsed_regulation.json"
    if not os.path.exists(json_path):
        with st.spinner("Scraping regulatory data..."):
            scraper = WebScraper("https://www.consumerfinance.gov/rules-policy/regulations/1024/17/#d")
            scraper.run()
        st.success("Data scraped and saved!")

    # Load or create vector DB
    if not os.path.exists("./chroma_db"):
        with st.spinner("Initializing Vector Database..."):
            db_manager.create_vector_db(json_path)
        st.success("Vector database created!")

    retriever = db_manager.get_retriever()
    
    # Initialize models
    # Note: In a real app, you might want to cache these
    if 'chatbot' not in st.session_state:
        st.session_state.chatbot = ChatBot()
    
    if 'ft_chatbot' not in st.session_state:
        # Only load if the model path exists to save memory/time
        if os.path.exists("target_model_path"):
            st.session_state.ft_chatbot = FineTunedChatBot(model_path="target_model_path")
        else:
            st.session_state.ft_chatbot = None

    user_input = st.text_input("Ask a question about escrow account rules:")

    if user_input and retriever:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Base Model (Llama 3.1)")
            with st.spinner("Generating response..."):
                base_response = st.session_state.chatbot.get_base_response(user_input, retriever)
                st.write(base_response)

        with col2:
            st.subheader("Fine-Tuned Model")
            if st.session_state.ft_chatbot:
                with st.spinner("Generating response..."):
                    ft_response = st.session_state.ft_chatbot.generate_response(user_input, retriever)
                    st.write(ft_response)
            else:
                st.info("Fine-tuned model path not found. Showing simulated response.")
                time.sleep(1)
                st.write("This is where the fine-tuned model's response would appear if the weights were present in `target_model_path`.")

if __name__ == "__main__":
    main()
