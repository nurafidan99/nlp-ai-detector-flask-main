print("🚀 [START] Script mulai berjalan... Sedang memuat library...")

import os
import sys
import re
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# KONFIGURASI PATH OTOMATIS
# ==========================================
BASE_PROJECT_DIR = os.getcwd()
MODEL_DIR = os.path.join(BASE_PROJECT_DIR, 'models')
TRANSFORMER_DIR = os.path.join(MODEL_DIR, "transformer_model")

print(f"📂 Lokasi Proyek: {BASE_PROJECT_DIR}")

if not os.path.exists(MODEL_DIR):
    print(f"❌ ERROR: Folder '{MODEL_DIR}' tidak ditemukan!")
    sys.exit()

# ==========================================
# 1. PERSIAPAN DATA UJI
# ==========================================
print("⏳ Mengambil dataset uji dari Hugging Face...")
try:
    dataset = load_dataset("papluca/language-identification", split='test')
    df_test = pd.DataFrame(dataset).sample(n=500, random_state=42)
    print(f"✅ Data uji siap: {len(df_test)} sampel.")
except Exception as e:
    print(f"❌ Gagal download dataset: {e}")
    sys.exit()

def text_preprocessing(text):
    text = text.lower()
    text = re.sub(r'[!@#$(),\n"%^*?\:;~`0-9]', ' ', text) 
    text = re.sub(r'[\[\]]', '', text)
    return text.strip()

print("🧹 Membersihkan data...")
df_test['text_clean'] = df_test['text'].apply(text_preprocessing)
X_test_text = df_test['text_clean'].tolist()
y_true = df_test['labels'].tolist()
labels_unique = sorted(list(set(y_true)))

# ==========================================
# 2. EVALUASI MODEL
# ==========================================
results = {} 
pkl_files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pkl') and 'model_' in f]

if not pkl_files:
    print("⚠️  TIDAK ADA file .pkl ditemukan.")
else:
    print(f"🔍 Mengevaluasi {len(pkl_files)} Model Klasik...")

for pkl_name in pkl_files:
    model_path = os.path.join(MODEL_DIR, pkl_name)
    model_name = pkl_name.replace("model_", "").replace(".pkl", "").replace("_", " ")
    try:
        clf = joblib.load(model_path)
        y_pred = clf.predict(X_test_text)
        acc = accuracy_score(y_true, y_pred)
        results[model_name] = {'acc': acc, 'cm': confusion_matrix(y_true, y_pred, labels=labels_unique)}
        print(f"   👉 {model_name}: {acc:.2%}")
    except Exception as e:
        print(f"   ❌ Error {model_name}: {e}")

if os.path.exists(TRANSFORMER_DIR):
    print(f"🧠 Mengevaluasi Deep Learning (DistilBERT)...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_DIR)
        model_dl = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_DIR)
        inputs = tokenizer(df_test['text'].tolist(), padding=True, truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            logits = model_dl(**inputs).logits
        predictions = torch.argmax(logits, dim=-1)
        predicted_labels = [model_dl.config.id2label[idx.item()] for idx in predictions]
        acc = accuracy_score(y_true, predicted_labels)
        results['DistilBERT Transformer'] = {'acc': acc, 'cm': confusion_matrix(y_true, predicted_labels, labels=labels_unique)}
        print(f"   👉 DistilBERT: {acc:.2%}")
    except Exception as e:
        print(f"   ❌ Error Transformer: {e}")

# ==========================================
# 3. GENERATE GAMBAR (PERBAIKAN LABEL POTONG)
# ==========================================
if results:
    print("🎨 Sedang membuat gambar visualisasi...")
    num_models = len(results)
    
    # --- Gambar 1: Confusion Matrix ---
    rows = 1
    cols = num_models
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 8))
    
    if num_models == 1: axes = [axes]
    else: axes = axes.flatten()
    
    sorted_model_names = sorted(results.keys())

    for i, name in enumerate(sorted_model_names):
        ax = axes[i]
        sns.heatmap(results[name]['cm'], annot=False, fmt='d', cmap='Blues', ax=ax, 
                    xticklabels=labels_unique, yticklabels=labels_unique, cbar=False)
        ax.set_title(f"{name}\nAcc: {results[name]['acc']:.1%}", fontsize=16, fontweight='bold')
        ax.set_xlabel("Prediksi", fontsize=14)
        ax.set_ylabel("Aktual", fontsize=14)

    plt.tight_layout()
    plt.savefig("Hasil_Komparasi_Confusion_Matrix_Rapi.png", dpi=300, bbox_inches='tight')
    print("✅ FILE 1 TERSIMPAN.")
    
    # --- Gambar 2: Bar Chart (DIPERBAIKI) ---
    plt.figure(figsize=(12, 8))
    
    names = list(results.keys())
    vals = [results[n]['acc'] for n in names]
    colors = ['#FF9F43' if 'Transformer' in n else '#54a0ff' for n in names]
    
    bars = plt.barh(names, vals, color=colors)
    
    # Tambah Label Angka
    for bar in bars:
        width = bar.get_width()
        # Geser teks sedikit ke kanan (+0.005)
        plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
                 f'{width:.1%}', va='center', fontsize=12, fontweight='bold')

    plt.title("Perbandingan Akurasi Model", fontsize=16, fontweight='bold')
    plt.xlabel("Akurasi", fontsize=14)
    plt.yticks(fontsize=12)
    
    # [PERBAIKAN UTAMA DI SINI]
    # Set limit kanan ke 1.08 (108%) supaya teks label tidak nabrak garis
    # Set limit kiri dari 0.8 (80%) supaya perbedaan bar terlihat jelas
    plt.xlim(0.8, 1.08) 
    
    plt.tight_layout()
    plt.savefig("Hasil_Komparasi_Akurasi.png", dpi=300)
    print("✅ FILE 2 TERSIMPAN (Label Rapi).")

else:
    print("❌ Tidak ada hasil.")

print("🏁 SELESAI.")