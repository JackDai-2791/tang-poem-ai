# 📜 AI 写唐诗  
### *Tang Poem Generator*

---

## 🎯 Overview
A GPT-style Transformer model for generating Tang dynasty poems in Chinese, trained on a large dataset and served via a Flask web interface.

**Key Features**
- 🧠 GPT-style Transformer with **pre-layer normalization**
- 📚 Large dataset training with **GPU acceleration** on Google Colab
- 💾 **Checkpoint saving every 200 steps** to preserve progress
- 🔍 **Sampling during training** to track poem quality improvement
- 🌐 Interactive **Flask web app** with English translation option

---

## 📁 File Structure
tang-poem-ai/
├── app.py # Flask backend
├── gpt_model_improved.py # GPT model implementation
├── templates/
│ └── index.html # Frontend interface
├── tang_large_meta.pkl # Model metadata (not in Git)
├── gpt_tang_large_model.pt # Trained model weights (not in Git)
├── README.md # Project documentation
└── requirements.txt # Python dependencies
> Dataset `.bin` and `.pkl` files are **not** stored in Git — keep them locally.

---

## 🚀 Training Summary
- **Dataset**: 5,000 poems (~336K tokens) from *全唐诗*
- **Model**: 12 layers, 768 embedding dim, 12 heads (~85M parameters)
- **Training Steps**: 5,000  
- **Final Loss**: ~4.97  
- **Sampling**: Poems generated every 200 steps for visual quality tracking

---

## 🌐 Web Application
Run locally:
```bash
python app.py
Then open http://127.0.0.1:5000 in your browser.

Web App Features

🎯 Choose starting character from predefined prompt list

📝 Generates original Tang-style Chinese poem

🌎 Optional side-by-side English translation

⚡ Instant generation with clear, modern UI

🔮 Future Plans
🧮 Reasoning-enhanced poem generation

🎯 Reinforcement Learning with Human Feedback (RLHF / RLFT)

🎭 Sentiment-controlled generation

📚 Training on full Tang poem dataset

☁ Deployment to public demo site

📄 License
This project is licensed under the MIT License.

💡 Happy poem-making!
