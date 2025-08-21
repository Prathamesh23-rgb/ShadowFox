import pandas as pd
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel

# -----------------------
# Settings
# -----------------------
model_path = "./tourism-bert-mlm"  # Path to your fine-tuned MLM model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Load tokenizer and BERT model
# -----------------------
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertModel.from_pretrained(model_path)
model.to(device)
model.eval()

# -----------------------
# Data loading and preprocessing
# -----------------------
bali_df = pd.read_csv("bali_tourist_attractions.csv", encoding="utf-8")
tourism_df = pd.read_csv("tourism_dataset.csv", encoding="utf-8")

# Combine and clean relevant text columns similar to your earlier approach
def clean_text(text):
    import re
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

bali_df['combined_text'] = (
    bali_df['nama'].astype(str) + " - " +
    bali_df['kategori'].astype(str) + " - " +
    bali_df['kabupaten_kota'].astype(str)
).apply(clean_text)

tourism_df['combined_text'] = tourism_df.apply(
    lambda row: f"{row['Location']} in {row['Country']} is a {row['Category']} destination visited by {row['Visitors']} people, rated {row['Rating']}.",
    axis=1
).apply(clean_text)

# Remove empty entries
bali_texts = bali_df[bali_df['combined_text'] != ""]['combined_text'].tolist()
tourism_texts = tourism_df[tourism_df['combined_text'] != ""]['combined_text'].tolist()

# Create full corpus
corpus = bali_texts + tourism_texts
print(f"Total corpus size: {len(corpus)}")

# -----------------------
# Encoding function
# -----------------------
def encode_texts(texts):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        embeddings = outputs.last_hidden_state.mean(dim=1)

    return embeddings.cpu()

# Generate embeddings for the corpus (consider saving to disk if large)
corpus_embeddings = encode_texts(corpus)
print(f"Embeddings shape: {corpus_embeddings.shape}")

# -----------------------
# Recommendation function
# -----------------------
def recommend_similar(text_query, corpus, corpus_embeddings, top_k=5):
    top_k = min(top_k, len(corpus))

    query_embedding = encode_texts([text_query])
    similarities = F.cosine_similarity(query_embedding, corpus_embeddings)
    top_k_indices = similarities.topk(top_k).indices

    recommendations = [(corpus[i], similarities[i].item()) for i in top_k_indices]
    return recommendations

# -----------------------
# Interactive example query
# -----------------------
if __name__ == "__main__":
    example_query = "looking for beaches and adventurous mountain tours"
    print(f"\nQuery: {example_query}")
    recommendations = recommend_similar(example_query, corpus, corpus_embeddings, top_k=5)

    print("\nTop Recommendations:")
    for text, score in recommendations:
        print(f"Score: {score:.4f} | Destination: {text}")
