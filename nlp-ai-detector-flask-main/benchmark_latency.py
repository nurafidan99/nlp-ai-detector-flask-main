import os
import time
import joblib
import re
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# KONFIGURASI
# ==========================================
BASE_DIR = os.getcwd()
MODEL_DIR = os.path.join(BASE_DIR, 'models')
TRANSFORMER_PATH = os.path.join(MODEL_DIR, "transformer_model")

# Teks dummy untuk pengetesan (panjang sedang)
TEST_TEXT = "Ini adalah kalimat percobaan untuk mengukur kecepatan respon sistem deteksi bahasa secara real time."

# Jumlah pengulangan tes (agar rata-rata valid)
N_LOOPS = 50 

# ==========================================
# FUNGSI PENDUKUNG
# ==========================================
def text_preprocessing(text):
    text = text.lower()
    text = re.sub(r'[!@#$(),\n"%^*?\:;~`0-9]', ' ', text) 
    text = re.sub(r'[\[\]]', '', text)
    return text.strip()

# Class Wrapper (Sama seperti di app.py)
class TransformerWrapper:
    def __init__(self, model_dir):
        self.device = "cpu" # Kita paksa CPU agar adil dengan ML Klasik
        print(f"   ⚙️ Loading Transformer ke {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)

    def predict(self, texts):
        self.model.eval()
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(self.device)
        with torch.no_grad():
            _ = self.model(**inputs).logits
        return "done"

# ==========================================
# MAIN PROGRAM
# ==========================================
print("\n" + "="*50)
print("🚀 MULAI BENCHMARK LATENSI (KECEPATAN)")
print("="*50)

# 1. LOAD MODEL KLASIK (Cari Skenario A atau yang ada saja)
print("\n1️⃣ Memuat Model Klasik (N-gram Naive Bayes)...")
model_klasik = None
try:
    # Coba cari file yang mengandung 'Skenario_A' atau 'Naive_Bayes'
    files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pkl') and ('Skenario_A' in f or 'NB' in f)]
    if files:
        target_pkl = os.path.join(MODEL_DIR, files[0]) # Ambil yang pertama ketemu
        model_klasik = joblib.load(target_pkl)
        print(f"   ✅ Berhasil load: {files[0]}")
    else:
        print("   ❌ Tidak menemukan model Skenario A/NB. Lewati.")
except Exception as e:
    print(f"   ❌ Error load klasik: {e}")

# 2. LOAD MODEL DEEP LEARNING
print("\n2️⃣ Memuat Model Deep Learning (DistilBERT)...")
model_dl = None
if os.path.exists(TRANSFORMER_PATH):
    try:
        model_dl = TransformerWrapper(TRANSFORMER_PATH)
        print("   ✅ Berhasil load DistilBERT")
    except Exception as e:
        print(f"   ❌ Gagal load Transformer: {e}")
else:
    print("   ⚠️ Folder transformer_model tidak ditemukan.")

# ==========================================
# MULAI PENGUJIAN
# ==========================================
print("\n" + "-"*50)
print(f"⏱️  MEMULAI PENGUKURAN ({N_LOOPS} kali per model)...")
print("-"*50)

clean_text = text_preprocessing(TEST_TEXT)

# --- UJI MODEL KLASIK ---
if model_klasik:
    # Warm up (pemanasan, run sekali biar cache masuk memori)
    model_klasik.predict([clean_text])
    
    start_time = time.time()
    for _ in range(N_LOOPS):
        model_klasik.predict([clean_text])
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / N_LOOPS
    print(f"\n📊 HASIL MODEL KLASIK:")
    print(f"   Total Waktu ({N_LOOPS}x): {total_time:.4f} detik")
    print(f"   Rata-rata Latensi: {avg_time:.6f} detik ({avg_time*1000:.2f} ms)")
    print(f"   Status: {'SANGAT REAL-TIME' if avg_time < 0.1 else 'CUKUP'}")

# --- UJI MODEL DEEP LEARNING ---
if model_dl:
    # Warm up
    model_dl.predict([clean_text])
    
    start_time = time.time()
    for _ in range(N_LOOPS):
        model_dl.predict([clean_text])
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / N_LOOPS
    print(f"\n📊 HASIL DEEP LEARNING (DistilBERT):")
    print(f"   Total Waktu ({N_LOOPS}x): {total_time:.4f} detik")
    print(f"   Rata-rata Latensi: {avg_time:.6f} detik ({avg_time*1000:.2f} ms)")
    print(f"   Status: {'REAL-TIME' if avg_time < 1.0 else 'LAMBAT'}")

print("\n" + "="*50)
print("✅ SELESAI. Salin angka 'Rata-rata Latensi' ke Tabel 2 Laporan Anda.")