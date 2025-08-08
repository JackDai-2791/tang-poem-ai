from flask import Flask, request, jsonify, send_from_directory
import torch
from gpt_model_improved import GPTModel
import pickle
from flask_cors import CORS
import json

# Optional: googletrans for translation (gracefully degrades if missing)
try:
    from googletrans import Translator
    translator = Translator()
except Exception:
    translator = None

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)  # your index.html calls from file:// or another port

@app.route('/')
def serve_html():
    return send_from_directory('.', 'index.html')

# --- Load tokenizer meta ---
meta_path = "tang_large_meta.pkl"
with open(meta_path, "rb") as f:
    meta = pickle.load(f)
    stoi = meta["stoi"]
    itos = meta["itos"]
    vocab_size = meta["vocab_size"]

# --- Load model (CPU ok) ---
model_path = "gpt_tang_large_model.pt"
model = GPTModel(
    vocab_size=vocab_size,
    n_embd=768,
    n_head=12,
    n_layer=12,
    block_size=384,
    dropout=0.1
)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

def translate_chinese(text: str) -> str:
    if translator is None:
        return "[Translation unavailable]"
    try:
        return translator.translate(text, src="zh-cn", dest="en").text
    except Exception:
        return "[Translation error]"

@app.route("/generate", methods=["POST"])
def generate_poem():
    import json

    data = request.get_json()
    prompt_text = data.get("prompt", "").strip()
    sentiment = data.get("sentiment", "neutral").strip().lower()
    translate_flag = data.get("translate", False)
    num_poems = int(data.get("num_poems", 1))

    if not prompt_text:
        return jsonify({"error": "Prompt is required."}), 400

    # Just take first char for char-based model
    prompt_chars = list(prompt_text)
    for ch in prompt_chars:
        if ch not in stoi:
            return jsonify({"error": f"Character '{ch}' not in vocabulary."}), 400

    context = torch.tensor([[stoi[ch] for ch in prompt_chars]], dtype=torch.long)

    poems = []
    translations = []

    with torch.no_grad():
        for _ in range(num_poems):
            generated = model.generate(
                context,
                max_new_tokens=150,
                temperature=0.8,
                top_k=50
            )
            poem = "".join([itos[i.item()] for i in generated[0]])
            poems.append(poem)

            if translate_flag:
                translations.append(translate_chinese(poem))

    output = {
        "poems": poems,
        "translations": translations if translate_flag else []
    }

    resp = app.response_class(
        response=json.dumps(output, ensure_ascii=False),
        mimetype='application/json'
    )
    return resp

if __name__ == "__main__":
    # Run locally; index.html can hit http://127.0.0.1:5000/generate
    app.run(debug=True, host="127.0.0.1", port=5000)





