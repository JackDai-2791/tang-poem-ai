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

```
tang-poem-ai/
├── 📄 Model Architecture
│   └── gpt_model_improved.py     # Improved GPT model with pre-layer norm
│
├── 🎯 Training Scripts
│   ├── train_gpt_large.py        # Large model training
│   └── generate_gpt_large.py     # Large model generation
│
├── 📊 Dataset Preparation
│   ├── extract_tang_poems.py     # Extract from 全唐诗 repository
│   ├── create_large_dataset.py   # Create 5,000-poem subset
│   └── prepare_large_dataset.py  # Prepare large dataset
│
├── 🚀 Colab Setup
│   ├── COLAB_SETUP.md            # Comprehensive Colab guide
│   ├── colab_setup.py            # Colab setup script
│   └── tang_poem_ai_colab.ipynb  # Colab notebook template
│
├── 🌐 Web Application
│   ├── app.py # Flask backend
│   └── templates/
│     └── index.html # Frontend interface
│
└── 📖 Documentation
    ├── README.md                 # This file
    └── requirements.txt # Python dependencie
```

---

## 🚀 Training Summary
- **Dataset**: 5,000 poems (~336K tokens) from *全唐诗*
- **Model**: 12 layers, 768 embedding dim, 12 heads (~85M parameters)
- **Training Steps**: 5,000  
- **Final Loss**: ~4.97  
- **Sampling**: Poems generated every 200 steps for visual quality tracking

---

## 🌐 Web Application
### Run locally:
   - python app.py  
   - Then open http://127.0.0.1:5000 in your browser.

### Web App Features:
- 🎯 Choose starting character from predefined prompt list
- 📝 Generates original Tang-style Chinese poem
- 🌎 Optional side-by-side English translation
- ⚡ Instant generation with clear, modern UI

## 🔮 Future Plans
- 🧮 Reasoning-enhanced poem generation

- 🎯 Reinforcement Learning with Human Feedback (RLHF / RLFT)

- 🎭 Sentiment-controlled generation

- 📚 Training on full Tang poem dataset

- ☁ Deployment to public demo site

## 📚 Dataset Information

### Source
- **Repository**: [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)
- **Content**: Complete Tang dynasty poems (全唐诗)
- **Format**: Traditional Chinese characters
- **Size**: 100,706 poems total

### Processing
- **Character-level tokenization**: Each character = one token
- **Vocabulary size**: 5,618 unique characters
- **Encoding**: UTF-8 with proper Chinese character handling


## 📄 License
- This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **Dataset**: [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) repository
- **Architecture**: Inspired by GPT and transformer research
- **Implementation**: Built with PyTorch


**💡 Happy poem-making!**
