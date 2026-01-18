import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

class ChatBot:
    def __init__(self, groq_api_key=None):
        if groq_api_key:
            os.environ["GROQ_API_KEY"] = groq_api_key
        
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0,
            max_tokens=512,
            timeout=None,
            max_retries=2,
        )
        self.prompt_template = PromptTemplate(
            template="""
            You are a legal expert chatbot specializing in escrow regulations.
            Use the following retrieved context to answer the question:
            
            Context:
            {context}
            
            Question:
            {question}
            
            Provide a concise, clear, and legally accurate response.
            """,
            input_variables=["context", "question"]
        )

    def get_base_response(self, user_query, retriever):
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt_template},
        )
        result = qa_chain({"query": user_query})
        return result["result"]

class FineTunedChatBot:
    def __init__(self, model_path="target_model_path"):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, 
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model.eval()

    def generate_response(self, user_query, retriever):
        if not self.model or not self.tokenizer:
            return "Fine-tuned model not loaded or path does not exist."

        relevant_docs = retriever.get_relevant_documents(user_query)
        context = " ".join([doc.page_content for doc in relevant_docs])
        combined_input = f"Context: {context} \n\n Question: {user_query}"

        inputs = self.tokenizer(combined_input, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(inputs["input_ids"], max_length=800, num_return_sequences=1)
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Simple extraction logic
        answer_start = generated_text.find(user_query) + len(user_query)
        if answer_start > len(user_query):
            return generated_text[answer_start:].strip()
        return generated_text
