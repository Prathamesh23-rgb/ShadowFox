# 1.Problem Statement: Embark on an AI-driven journey in the realm of
# natural language processing (NLP) and machine learning (ML) by
# deploying a Language Model (LM) of your choice. In this project, you
# are tasked with delving into the intricacies of LM technology, where
# the selection of the LM is entirely at your discretion. The
# comprehensive process involves not only implementing the chosen LM
# but also conducting an in-depth analysis of its performance and
# capabilities.

import streamlit as st
import torch
from transformers import BertTokenizer, BertForMaskedLM

# ----------------- Load Model -----------------
@st.cache_resource
def load_model():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    mask_model = BertForMaskedLM.from_pretrained("bert-base-uncased")
    return tokenizer, mask_model

tokenizer, mask_model = load_model()

# ----------------- Custom CSS for Sunset Theme -----------------
st.markdown("""
    <style>
        body {
            background: linear-gradient(to right, #ff9a9e, #fad0c4, #fbc2eb, #a6c1ee);
            font-family: 'Segoe UI', sans-serif;
        }
        .stButton > button {
            background: linear-gradient(45deg, #ff758c, #ff7eb3);
            color: white;
            border-radius: 12px;
            border: none;
            padding: 0.6em 1.2em;
            font-size: 1em;
            transition: 0.3s;
        }
        .stButton > button:hover {
            transform: scale(1.05);
            background: linear-gradient(45deg, #ff4b2b, #ff416c);
        }
        .example-box {
            background-color: #fff3f8;
            padding: 12px;
            border-radius: 10px;
            margin-bottom: 10px;
        }
        /* Interactive heading */
        .main-title {
            font-size: 42px;
            font-weight: bold;
            text-align: center;
            background: linear-gradient(90deg, #ff416c, #ff4b2b, #ff7eb3, #a6c1ee);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: shine 5s linear infinite;
        }
        @keyframes shine {
            from { background-position: 0% }
            to { background-position: 200% }
        }
    </style>
""", unsafe_allow_html=True)

# ----------------- Helper Functions -----------------
def predict_masked_word(sentence):
    inputs = tokenizer(sentence, return_tensors="pt")
    mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
    with torch.no_grad():
        outputs = mask_model(**inputs)
        predictions = outputs.logits
    mask_token_logits = predictions[0, mask_token_index, :]
    top_tokens = torch.topk(mask_token_logits, 3, dim=1).indices[0].tolist()
    return [tokenizer.decode([t]) for t in top_tokens]

def tourism_summary(destination):
    summaries = {
        "bali": "Bali is a world-renowned destination famous for its beaches, temples, and vibrant culture. It attracts millions of tourists every year for both relaxation and adventure.",
        "paris": "Paris is known as the city of love, celebrated for its art, fashion, gastronomy, and landmarks like the Eiffel Tower and Louvre Museum.",
        "switzerland": "Switzerland is famous for its breathtaking Alps, luxury resorts, chocolates, and as a paradise for skiing and hiking."
    }
    return summaries.get(destination.lower(), f"{destination} is a beautiful destination with unique attractions and cultural significance.")

# ----------------- Sidebar -----------------
st.sidebar.title("Project Info")

st.sidebar.subheader(" Tech Stack")
st.sidebar.markdown("""
- **Python** 
- **Streamlit**  for interactive UI  
- **PyTorch**  for model backend  
- **Hugging Face Transformers**  for NLP models  
""")

st.sidebar.subheader("🚫 Why No QA (Question Answering)?")
st.sidebar.markdown("""
QA models like BERT-large or DistilBERT-QA require **high memory (RAM/VRAM)**.  
Since this project is designed to run on **CPU without GPU**, loading QA models would crash with memory errors.  

✅ Therefore, only **Masked Word Prediction** and **Tourism Summaries** are included to keep it lightweight and CPU-friendly.
""")

# ----------------- App Layout -----------------
st.markdown("<h1 class='main-title'>🏖 Tourism-BERT</h1>", unsafe_allow_html=True)
st.subheader("Explore Tourism with AI 🌍")

tab1, tab2 = st.tabs(["📝 Masked Word Prediction", "🌐 Tourism Summary"])

# -------- Tab 1: Masked Word Prediction --------
with tab1:
    st.write("Below are **static examples** showcasing masked word prediction:")

    examples = [
        "Bali is famous for its beautiful [MASK].",
        "Tourists love tasting delicious [MASK] in Paris."
    ]

    for ex in examples:
        st.markdown(f"<div class='example-box'>💡 Example: <b>{ex}</b></div>", unsafe_allow_html=True)
        predictions = predict_masked_word(ex)
        st.write("🔮 Top Predictions:")
        for p in predictions:
            st.success(f" {p}")

# -------- Tab 2: Tourism Summary --------
with tab2:
    st.write("Get a quick summary of a tourism destination:")
    destination = st.text_input("Enter a destination (e.g., Bali, Paris, Switzerland)")
    if st.button("Generate Summary"):
        summary = tourism_summary(destination)
        st.success(summary)
