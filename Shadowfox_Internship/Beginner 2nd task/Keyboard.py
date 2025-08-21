# Develop an autocorrect keyboard system that anticipates the next
# word in a sentence by leveraging the contextual information
# provided by preceding words. This task involves the implementation
# of ngrams or recurrent neural networks to enhance predictive
# capabilities. The goal is to create an intuitive keyboard that
# improves user experience by accurately anticipating and suggesting
# the next word, thereby facilitating efficient and errorfree text input.
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import nltk
nltk.download('words')
from nltk.corpus import words
from spellchecker import SpellChecker
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import gradio as gr

# Setup
common_words = set(w.lower() for w in words.words())
spell = SpellChecker()

tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained("distilgpt2")
model.eval()

# Core Logic
def correct_text(text):
    corrected_words = []
    for word in text.split():
        if word.lower() not in common_words:
            correction = spell.correction(word)
            if correction:
                if word.isupper():
                    correction = correction.upper()
                elif word.istitle():
                    correction = correction.title()
                corrected_words.append(correction)
            else:
                corrected_words.append(word)
        else:
            corrected_words.append(word)
    return ' '.join(corrected_words)

def predict_next_word(prompt):
    inputs = tokenizer(prompt, return_tensors='pt')
    outputs = model.generate(
        inputs['input_ids'],
        max_length=inputs['input_ids'].shape[1] + 5,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        pad_token_id=tokenizer.pad_token_id
    )
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    next_part = generated[len(prompt):].strip().split()
    return next_part[0] if next_part else ""

def autocorrect_and_predict(text):
    corrected = correct_text(text)
    prediction = predict_next_word(corrected)
    return corrected, prediction

def handle_keypress(current_text, caps, key):
    if key == "CAPS":
        return current_text, not caps, "🔠 ON" if not caps else "🔡 OFF"
    elif key == "SPACE":
        return current_text + " ", caps, "🔠 ON" if caps else "🔡 OFF"
    elif key == "DELETE":
        return current_text[:-1], caps, "🔠 ON" if caps else "🔡 OFF"
    else:
        char = key.upper() if caps else key.lower()
        return current_text + char, caps, "🔠 ON" if caps else "🔡 OFF"

# UI
with gr.Blocks(css="""
    .keyboard-container {
        border: 2px solid #b2bec3;
        border-radius: 12px;
        padding: 16px;
        margin-top: 10px;
        background: linear-gradient(to bottom right, #f1f2f6, #dfe6e9);
        box-shadow: 0 4px 10px rgba(0,0,0,0.15);
        width: fit-content;
        margin-left: auto;
        margin-right: auto;
    }
    .key-btn {
        min-width: 38px;
        height: 38px;
        margin: 4px;
        padding: 4px;
        font-size: 14px;
        font-weight: 600;
        border-radius: 10px;
        background: linear-gradient(to bottom, #f0f0f0, #dcdde1);
        color: #2d3436;
        border: 1px solid #b2bec3;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.12);
        transition: all 0.15s ease-in-out;
    }
    .key-btn:hover {
        background: #74b9ff;
        color: white;
        transform: scale(1.05);
        box-shadow: 0 3px 6px rgba(0, 0, 0, 0.15);
    }
    .key-btn:active {
        transform: scale(0.97);
        background: #0984e3;
        color: white;
        box-shadow: inset 0 2px 2px rgba(0,0,0,0.2);
    }
    .key-row {
        display: flex;
        justify-content: center;
        flex-wrap: nowrap;
        margin-bottom: 6px;
    }
    .special-key {
        min-width: 70px !important;
    }
    .space-key {
        min-width: 140px !important;
    }
    textarea, input[type="text"] {
        background: #ecf0f1 !important;
        border: 1.5px solid #b2bec3 !important;
        border-radius: 10px !important;
        padding: 10px !important;
        font-size: 15px !important;
        box-shadow: 0 2px 5px rgba(0,0,0,0.08) !important;
    }
    .gr-button {
        cursor: pointer;
    }
""") as demo:
    gr.Markdown("⌨️ Virtual Keyboard with Autocorrect & Prediction ")

    caps_state = gr.State(value=False)
    input_text = gr.Textbox(label=" Typed Sentence", interactive=False)
    corrected_text = gr.Textbox(label="✅ Autocorrected Text", interactive=False)
    predicted_word = gr.Textbox(label=" Predicted Next Word", interactive=False)
    caps_display = gr.Textbox(value="🔡 OFF", label="Caps Lock Status", interactive=False)

    input_text.change(autocorrect_and_predict, inputs=input_text, outputs=[corrected_text, predicted_word])

    with gr.Column(elem_classes="keyboard-container"):
        keyboard_layout = [
            list("QWERTYUIOP"),
            list("ASDFGHJKL"),
            list("ZXCVBNM"),
            ['CAPS', 'SPACE', 'DELETE']
        ]

        for row in keyboard_layout:
            with gr.Row(elem_classes="key-row"):
                for key in row:
                    key_class = "key-btn"
                    if key in ["CAPS", "DELETE"]:
                        key_class += " special-key"
                    elif key == "SPACE":
                        key_class += " space-key"

                    btn = gr.Button(value=key, elem_classes=key_class)
                    btn.click(
                        handle_keypress,
                        inputs=[input_text, caps_state, gr.Textbox(value=key, visible=False)],
                        outputs=[input_text, caps_state, caps_display]
                    )

demo.launch()
#  python "Beginner 2nd task\Keyboard.py"