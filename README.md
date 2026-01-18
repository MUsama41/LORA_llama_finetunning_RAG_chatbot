# Legal Chatbot - Escrow Regulations

A complete POC for a legal expert chatbot specializing in escrow regulations. This project uses web scraping to collect regulatory data, stores it in a ChromaDB vector database, and provides answers using both a base LLM (via Groq) and a fine-tuned local model.

## 📁 Project Structure

```
.
├── src/
│   ├── scraper.py       # WebScraper class for data extraction
│   ├── database.py      # VectorStoreManager for ChromaDB operations
│   ├── model.py         # ChatBot and FineTunedChatBot classes
│   └── app.py           # Streamlit user interface
├── data/
│   └── parsed_regulation.json  # Scraped regulatory data
├── notebooks/
│   └── LORA_tunning.ipynb     # Fine-tuning logic
├── Dockerfile           # Containerization setup
├── docker-compose.yml   # Multi-container orchestration
├── requirement.txt     # Python dependencies
└── .gitignore          # Version control exclusions
```

## 🚀 Getting Started

### Using Docker (Recommended)

1. **Clone the repository.**
2. **Set your API keys** in `docker-compose.yml` or a `.env` file.
3. **Run the application:**
   ```bash
   docker-compose up --build
   ```
4. Access the UI at `http://localhost:8501`.

### Manual Installation

1. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirement.txt
   ```
3. **Run the Streamlit app:**
   ```bash
   streamlit run src/app.py
   ```

## 🛠 Features

- **Automated Web Scraping**: Extracts data from CFPB regulations.
- **RAG Pipeline**: Uses LangChain and ChromaDB for Retrieval-Augmented Generation.
- **Dual Model Support**:
    - **Base Model**: Llama 3.1 8B via Groq API for speed.
    - **Fine-Tuned Model**: Local LoRA-adapted Llama model for specialized legal reasoning.
- **Class-Based Architecture**: Clean, modular, and maintainable code.
- **Dockerized**: Easy to deploy and scale.

## 📝 Notes

- The fine-tuned model expects weights in the `target_model_path` directory.
- Ensure you have a valid Groq API key set in your environment.
