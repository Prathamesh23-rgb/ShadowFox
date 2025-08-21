# Quick check for domain-specific vocabulary
vocab_file = "./tourism-bert-mlm/vocab.txt"

with open(vocab_file, "r", encoding="utf-8") as f:
    vocab = [line.strip() for line in f.readlines()]

# Show total vocab size
print(f"Total vocab size: {len(vocab)}")

# Show a small sample (first 50 tokens)
print("\nSample tokens from vocab:")
print(vocab[:50])

# Check for tourism-related words in vocab
keywords = ["bali", "temple", "beach", "resort", "island", "tour", "travel", "hotel", "culture", "museum"]
found = [word for word in vocab if word.lower() in keywords]

print("\nTourism-related keywords found in vocab:")
print(found if found else "No direct matches found, but it may still be domain-specific.")
