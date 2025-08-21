# 1.Problem Statement: Embark on an AI-driven journey in the realm of
# natural language processing (NLP) and machine learning (ML) by
# deploying a Language Model (LM) of your choice. In this project, you
# are tasked with delving into the intricacies of LM technology, where
# the selection of the LM is entirely at your discretion. The
# comprehensive process involves not only implementing the chosen LM
# but also conducting an in-depth analysis of its performance and
# capabilities.

import torch
from transformers import BertTokenizer, BertForMaskedLM

# Load the fine-tuned model and tokenizer
model_path = "./tourism-bert-mlm"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForMaskedLM.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Sample tourism-related text with a masked token
text = "Bali is a beautiful [MASK] destination."

# Tokenize input and convert to tensors
inputs = tokenizer(text, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}

# Predict masked tokens
with torch.no_grad():
    outputs = model(**inputs)
    predictions = outputs.logits

# Get the predicted token for the [MASK]
masked_index = torch.where(inputs['input_ids'][0] == tokenizer.mask_token_id)[0].item()
predicted_token_id = predictions[0, masked_index].argmax(dim=-1).item()
predicted_token = tokenizer.decode([predicted_token_id])

print(f"Prediction for [MASK]: {predicted_token}")
