import os
import re
import joblib
import numpy as np
import torch
from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 1. KONFIGURASI FLASK (SUDAH DIPERBAIKI)
# ==========================================
# PENTING: Folder HTML wajib bernama 'templates'
app = Flask(__name__, template_folder='templates')

# ==========================================
# 2. MAPPING LABEL BAHASA (KAMUS)
# ==========================================
LABEL_MAP = {
    'ar': 'Arabic (العربية) 🇸🇦', 'bg': 'Bulgarian (Български) 🇧🇬',
    'de': 'German (Deutsch) 🇩🇪', 'el': 'Greek (Ελληνικά) 🇬🇷',
    'en': 'English 🇬🇧', 'es': 'Spanish (Español) 🇪🇸',
    'fr': 'French (Français) 🇫🇷', 'hi': 'Hindi (हिन्दी) 🇮🇳',
    'it': 'Italian (Italiano) 🇮🇹', 'ja': 'Japanese (日本語) 🇯🇵',
    'nl': 'Dutch (Nederlands) 🇳🇱', 'pl': 'Polish (Polski) 🇵🇱',
    'pt': 'Portuguese (Português) 🇵🇹', 'ru': 'Russian (Русский) 🇷🇺',
    'sw': 'Swahili (Kiswahili) 🇰🇪', 'th': 'Thai (ไทย) 🇹🇭',
    'tr': 'Turkish (Türkçe) 🇹🇷', 'ur': 'Urdu (اردو) 🇵🇰',
    'vi': 'Vietnamese (Tiếng Việt) 🇻🇳', 'zh': 'Chinese (中文) 🇨🇳',
    'id': 'Indonesian (Bahasa Indonesia) 🇮🇩', 'jv': 'Javanese (Basa Jawa) 🇮🇩',
    'ms': 'Malay (Bahasa Melayu) 🇲🇾'
}

# ==========================================
# 3. CLASS WRAPPER UNTUK TRANSFORMER
# ==========================================
class TransformerWrapper:
    def __init__(self, model_dir):
        # Cek apakah ada GPU NVIDIA, kalau tidak pakai CPU biasa
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🔄 Loading Transformer ke {self.device}...")
        
        # Load Model & Tokenizer dari folder
        # Tambahkan error handling jika folder korup
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        except Exception as e:
            print(f"ERROR Fatal saat load Transformer: {e}")
            raise e

    def predict(self, texts):
        # Fungsi prediksi (keluarkan kode bahasa, misal 'id')
        self.model.eval()
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        
        predicted_class_id = logits.argmax().item()
        return [self.model.config.id2label[predicted_class_id]]

    def predict_proba(self, texts):
        # Fungsi probabilitas (untuk confidence bar di web)
        self.model.eval()
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
        return probs.cpu().numpy()

# ==========================================
# 4. LOAD SEMUA MODEL
# ==========================================
MODELS = {}

# Gunakan absolute path agar tidak bingung folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

print("\n" + "="*40)
print(f"📂 BASE FOLDER: {BASE_DIR}")
print("⏳ SEDANG MEMUAT MODEL KE MEMORY...")

# --- A. Load Model Klasik (.pkl) ---
if os.path.exists(MODEL_DIR):
    for filename in os.listdir(MODEL_DIR):
        if filename.endswith('.pkl') and filename.startswith('model_'):
            # Merapikan nama file biar cantik di dropdown
            clean_name = filename.replace('model_', '').replace('.pkl', '')
            clean_name = clean_name.replace('__', ' - ').replace('_', ' ')
            
            try:
                MODELS[clean_name] = joblib.load(os.path.join(MODEL_DIR, filename))
                print(f"✅ [Klasik] Siap: {clean_name}")
            except Exception as e:
                print(f"❌ [Klasik] Gagal load {filename}: {e}")

# --- B. Load Model Transformer (Deep Learning) ---
TRANSFORMER_PATH = os.path.join(MODEL_DIR, "transformer_model")

if os.path.exists(TRANSFORMER_PATH):
    # Cek kelengkapan file minimal
    isi_folder = os.listdir(TRANSFORMER_PATH)
    if "config.json" in isi_folder:
        try:
            dl_name = "Skenario E - Deep Learning"
            MODELS[dl_name] = TransformerWrapper(TRANSFORMER_PATH)
            print(f"✅ [Modern] Siap: {dl_name}")
        except Exception as e:
            print(f"❌ [Modern] Gagal load Transformer: {e}")
    else:
        print(f"⚠️ Folder Transformer ditemukan tapi isinya tidak lengkap: {isi_folder}")
else:
    print(f"⚠️ Folder '{TRANSFORMER_PATH}' tidak ditemukan.")

print("="*40 + "\n")

# ==========================================
# 5. FUNGSI PREPROCESSING TEXT
# ==========================================
def text_preprocessing(text):
    text = text.lower()
    # Hapus angka & simbol, tapi biarkan huruf asing (Arab, Kanji, dll)
    text = re.sub(r'[!@#$(),\n"%^*?\:;~`0-9]', ' ', text)
    text = re.sub(r'[\[\]]', '', text)
    return text.strip()

# ==========================================
# 6. ROUTE WEBSITE
# ==========================================
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_result = ""
    confidence_score = ""
    input_text = ""
    selected_model_name = ""
    
    # Ambil daftar nama model untuk dropdown (urut abjad)
    model_names = sorted(list(MODELS.keys()))

    if request.method == 'POST':
        input_text = request.form.get('text_input', '')
        selected_model_name = request.form.get('model_name', '')

        if input_text and selected_model_name in MODELS:
            try:
                # 1. Ambil model yang dipilih user
                current_model = MODELS[selected_model_name]

                # 2. Bersihkan teks
                clean_text = text_preprocessing(input_text)

                # 3. Prediksi
                pred_code = current_model.predict([clean_text])[0]
                
                # Terjemahkan kode (misal 'id') ke nama lengkap (Indonesia)
                prediction_result = LABEL_MAP.get(pred_code, f"Kode: {pred_code}")

                # 4. Hitung Confidence Score (Persentase)
                if hasattr(current_model, "predict_proba"):
                    proba_list = current_model.predict_proba([clean_text])
                    score = proba_list.max() * 100
                    confidence_score = f"{score:.2f}"
                else:
                    confidence_score = "N/A"

            except Exception as e:
                prediction_result = f"Error: {str(e)}"

    return render_template(
        'index.html', 
        model_names=model_names, 
        prediction=prediction_result, 
        confidence=confidence_score,
        input_text=input_text,
        selected_model=selected_model_name
    )

if __name__ == '__main__':
    app.run(debug=True, port=5000)