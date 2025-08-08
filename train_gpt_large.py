#!/usr/bin/env python3
"""
Training script for large Tang poem dataset with improved GPT model.
Optimized for Colab GPU training.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
import pickle
import math
import time
import argparse
import csv
import os
import random
import glob
import re
import shutil
from googletrans import Translator

# Import the improved model classes
from gpt_model_improved import GPTModel

# Configuration for large dataset (optimized for GPU)
CONFIG = {
    'dataset': 'tang_large',
    'batch_size': 16,
    'block_size': 384,
    'max_iters': 5000,
    'eval_interval': 200,
    'learning_rate': 1e-4,
    'eval_iters': 100,
    'n_embd': 768,
    'n_head': 12,
    'n_layer': 12,
    'dropout': 0.1,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, eval_iters, device):
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        X, Y = get_batch(data, block_size, batch_size, device)
        logits, loss = model(X, Y)
        losses[k] = loss.item()
    model.train()
    return losses.mean()

def backup_loss_log():
    src = '/content/tang-poem-ai/loss_log.csv'
    dst = '/content/drive/MyDrive/tang-poem-ai-backup/loss_log_backup.csv'
    try:
        shutil.copy(src, dst)
        print("loss_log.csv backed up to Google Drive successfully.")
    except Exception as e:
        print("Backup failed:", e)

def translate_to_english(chinese_text):
    try:
        translator = Translator()
        translated = translator.translate(chinese_text, src='zh-cn', dest='en')
        return translated.text
    except Exception as e:
        print("Translation failed:", e)
        return "[Translation unavailable]"


def main():
    ckpt_path = "ckpt.pt"
    start_iter = 0

    print(f"Using device: {CONFIG['device']}")
    print(f"Configuration: {CONFIG}")

    # Load the dataset
    print(f"Loading {CONFIG['dataset']} dataset...")
    data = torch.load(f'{CONFIG["dataset"]}_train.bin')
    meta = pickle.load(open(f'{CONFIG["dataset"]}_meta.pkl', 'rb'))

    vocab_size = meta['vocab_size']
    itos = meta['itos']
    stoi = meta['stoi']

    # Predefined prompts for sampling
    prompt_chars = ['春', '夜', '山', '風', '月', '花', '君', '江']

    print(f"Dataset size: {len(data):,} tokens")
    print(f"Vocabulary size: {vocab_size}")

    # Create model
    model = GPTModel(
        vocab_size=vocab_size,
        n_embd=CONFIG['n_embd'],
        n_head=CONFIG['n_head'],
        n_layer=CONFIG['n_layer'],
        block_size=CONFIG['block_size'],
        dropout=CONFIG['dropout']
    ).to(CONFIG['device'])

    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['max_iters'])

    # Detect latest checkpoint (supports ckpt.pt, ckpt_step800.pt, etc.)
    def extract_step(filename):
        match = re.search(r"ckpt(?:_step)?(\\d*)\\.pt", filename)
        return int(match.group(1)) if match and match.group(1).isdigit() else 0

    ckpt_files = glob.glob("ckpt*.pt")
    if ckpt_files:
        latest_ckpt = max(ckpt_files, key=extract_step)
        print(f"Loading checkpoint from {latest_ckpt}...")
        checkpoint = torch.load(latest_ckpt, map_location=CONFIG['device'])
        try:
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                start_iter = checkpoint.get('iter', 0)
                print(f"Checkpoint fully loaded (model, optimizer, scheduler). Resuming from step {start_iter}")
            else:
                model.load_state_dict(checkpoint)
                print("Only model weights loaded. Starting training from scratch.")
                start_iter = 0
        except Exception as e:
            print("Failed to load checkpoint completely. Starting from scratch.")
            print(e)
            start_iter = 0
    else:
        print("No checkpoint found. Starting from scratch.")
        start_iter = 0

    model_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {model_params:,}")

    if start_iter == 0:
        with open("loss_log.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss"])

    print("Starting training...")
    start_time = time.time()

    # Training loop
    for iter in range(start_iter, CONFIG['max_iters']):
        if iter % CONFIG['eval_interval'] == 0 or iter == CONFIG['max_iters'] - 1:
            losses = estimate_loss(model, data, CONFIG['block_size'], CONFIG['batch_size'], CONFIG['eval_iters'], CONFIG['device'])
            current_lr = scheduler.get_last_lr()[0]
            print(f"Step {iter}: train loss {losses:.4f}, lr {current_lr:.6f}")
            with open("loss_log.csv", "a") as f:
                writer = csv.writer(f)
                writer.writerow([iter, losses.item()])
            backup_loss_log()

            ckpt_name = f"ckpt_step{iter}.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'iter': iter
            }, ckpt_name)

            os.system(f"cp {ckpt_name} /content/drive/MyDrive/tang-poem-checkpoints/")

            # Generate mid-training sample
            print(f"Sampling poem at step {iter}...")
            model.eval()
            context = torch.zeros((1, 1), dtype=torch.long, device=CONFIG['device'])
            prompt_char = random.choice(prompt_chars)
            context[0, 0] = stoi.get(prompt_char, 0)
            print(f"Prompt: {prompt_char}")
            with torch.no_grad():
                generated = model.generate(context, max_new_tokens=150, temperature=0.8, top_k=50)
            sample_text = ''.join([itos[i.item()] for i in generated[0]])
            print("Sample poem:\n", sample_text)
            print("Translation:\n", translate_to_english(sample_text))
            model.train()

        xb, yb = get_batch(data, CONFIG['block_size'], CONFIG['batch_size'], CONFIG['device'])
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds!")

    model_path = f'gpt_tang_large_model.pt'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved as '{model_path}'")

    print("Generating a sample poem...")
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=CONFIG['device'])
    prompt_char = random.choice(prompt_chars)
    context[0, 0] = stoi.get(prompt_char, 0)
    print(f"Prompt: {prompt_char}")

    with torch.no_grad():
        generated = model.generate(context, max_new_tokens=150, temperature=0.8, top_k=50)

    generated_text = ''.join([itos[i.item()] for i in generated[0]])
    print("Generated poem:")
    print(generated_text)

if __name__ == "__main__":
    main()
