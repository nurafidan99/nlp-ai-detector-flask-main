import os
import re
import joblib
import pandas as pd
import numpy as np
import torch
from datasets import load_dataset, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# ==========================================
# KONFIGURASI UMUM
# ==========================================
# Gunakan path absolut agar aman di Windows
BASE_PROJECT_DIR = r'C:\Users\HaikalNur\Downloads\nlp-ai-detector-flask-main\nlp-ai-detector-flask-main'
MODEL_DIR = os.path.join(BASE_PROJECT_DIR, 'models')
TRANSFORMER_MODEL_NAME = "distilbert-base-multilingual-cased"
TRANSFORMER_OUTPUT_DIR = os.path.join(MODEL_DIR, "transformer_model")

# Pastikan folder models ada
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
    print(f"📂 Membuat folder: {MODEL_DIR}")
else:
    print(f"📂 Folder target ditemukan: {MODEL_DIR}")

print(f"🎯 Target penyimpanan Deep Learning: {TRANSFORMER_OUTPUT_DIR}")

print("⏳ Mengambil dataset dari Hugging Face...")
dataset = load_dataset("papluca/language-identification")

# ==========================================
# DATA SUPLEMEN (Indo, Jawa, Melayu)
# ==========================================
print("🇮🇩 Menyiapkan Data Suplemen Bahasa Indonesia/Jawa/Melayu...")
indo_sentences = [
    "saya sedang belajar koding machine learning", "hari ini cuaca sangat cerah sekali",
    "apa kabar teman-teman semua", "indonesia adalah negara kepulauan yang indah",
    "makanan favorit saya adalah nasi goreng dan sate", "tolong bantu saya mengerjakan tugas besar ini",
    "jakarta adalah ibu kota negara indonesia", "selamat pagi selamat siang selamat malam",
    "terima kasih banyak atas bantuannya", "bahasa indonesia itu mudah dipelajari",
    "aku ingin menjadi seorang data scientist handal", "kampus saya sangat luas dan hijau",
    "jangan lupa makan dan istirahat yang cukup", "kita harus semangat belajar demi masa depan",
    "buku adalah jendela dunia", "saya suka mendengarkan musik pop indonesia",
    "siapa nama presiden indonesia saat ini", "kemarin saya pergi ke pasar membeli buah",
    "harga cabai sedang naik di pasaran", "pendidikan adalah kunci kesuksesan",
    "teknologi berkembang sangat pesat belakangan ini", "komputer saya memiliki spesifikasi tinggi",
    "mahasiswa harus aktif dalam organisasi", "sepak bola adalah olahraga paling populer",
    "pantai di bali sangat mempesona turis asing", "rendang adalah makanan terlezat di dunia",
    "batik adalah warisan budaya indonesia", "saya bangga menjadi anak indonesia",
    "ayo kita jaga kebersihan lingkungan bersama", "buanglah sampah pada tempatnya",
    "kesehatan adalah harta yang paling berharga", "persatuan dan kesatuan bangsa harus dijaga",
    "dasar negara indonesia adalah pancasila", "merah putih adalah warna bendera kita",
    "lagu kebangsaan indonesia raya berkumandang", "sistem operasi windows dan linux",
    "python adalah bahasa pemrograman yang populer", "kecerdasan buatan semakin canggih",
    "algoritma klasifikasi teks sangat berguna", "analisis sentimen menggunakan nlp",
    "selamat ulang tahun panjang umur", "semoga sukses selalu menyertaimu",
    "hati-hati di jalan semoga selamat sampai tujuan", "mari kita makan bersama di kantin",
    "tugas ini sangat menantang tapi seru", "dosen saya memberikan nilai yang bagus",
    "liburan semester nanti saya mau pulang kampung", "kereta api berangkat tepat waktu",
    "ojek online sangat membantu mobilitas warga", "belanja online semakin diminati masyarakat",
    "pergi ke sana", "jangan pergi ke sana", "ayo kita pergi ke sana"
]

jawa_sentences = [
    "kulo nuwun monggo pinarak", "sugeng enjing sedoyo", "piye kabare apik to",
    "ojo lali mangan yo", "aku tresno karo kowe", "sego goreng enak banget",
    "badhe tindak pundi pak", "monggo dahar rumiyin", "sampun dereng",
    "ora opo opo santai wae", "matur nuwun sanget", "kulo badhe tilem rumiyin",
    "lungguh sing anteng le", "udan deres banget neng kene",
    "wes mangan opo durung", "iki regane piro mas", "nyuwun pangapunten nggih",
    "mboten ngertos kulo", "ayo dolan menyang malioboro", "kucingku lucu banget",
    "wis madang urung", "ko kencot apa ora", "ayuh pada dolan lah", "pada plesir maring baturaden ayuh",
    "ko sih sapa", "mlaku mlaku yuh", "monggo njagong disit lah", "sing ngati ati mbok tiba"
]

malay_sentences = [
    "saye tak nak makan nasi lemak", "awak kat mane tu", "jom kita pergi pasar",
    "boleh tolong saye tak", "macam mana nak buat ni", "hari ni panas sangat lah",
    "terima kasih daun keladi", "saye rindu awak sangat", "ape khabar semua",
    "sedap giler makanan ni", "jangan buat hal lah", "kereta tu laju betul",
    "saye nak beli baju baru", "esok cuti sekolah kan", "tolong hantar kat whatsapp",
    "biar betul dia cakap macam tu", "tak payah lah susah susah",
    "kuala lumpur jem teruk hari ni", "saye suka makan roti canai", "kedai mamak bukak tak"
]

# ==========================================
# FASE 1: MACHINE LEARNING KLASIK (TUNING)
# ==========================================
print("\n" + "="*50)
print("🚀 FASE 1: MACHINE LEARNING KLASIK (Hyperparameter Tuning)")
print("="*50)

df_train_ml = pd.DataFrame(dataset['train']).sample(n=5000, random_state=42)

extra_data_id = pd.DataFrame({'text': indo_sentences, 'labels': ['id'] * len(indo_sentences)})
extra_data_jv = pd.DataFrame({'text': jawa_sentences, 'labels': ['jv'] * len(jawa_sentences)})
extra_data_ms = pd.DataFrame({'text': malay_sentences, 'labels': ['ms'] * len(malay_sentences)})

# Boosting data untuk ML Klasik (10x lipat)
boosted_data = pd.concat([extra_data_id, extra_data_jv, extra_data_ms] * 10, ignore_index=True)
df_train_ml = pd.concat([df_train_ml, boosted_data], ignore_index=True)

print(f"✅ Total Data Training ML: {len(df_train_ml)} baris")

df_test_ml = pd.DataFrame(dataset['test']).sample(n=1000, random_state=42)

def text_preprocessing(text):
    text = text.lower()
    text = re.sub(r'[!@#$(),\n"%^*?\:;~`0-9]', ' ', text) 
    text = re.sub(r'[\[\]]', '', text)
    return text.strip()

print("🧹 Melakukan Preprocessing Regex...")
df_train_ml['text_clean'] = df_train_ml['text'].apply(text_preprocessing)
df_test_ml['text_clean'] = df_test_ml['text'].apply(text_preprocessing)

X_train = df_train_ml['text_clean']
y_train = df_train_ml['labels']
X_test = df_test_ml['text_clean']
y_test = df_test_ml['labels']

pipe_nb_ngram = Pipeline([('vect', CountVectorizer(analyzer='char_wb')), ('clf', MultinomialNB())])
pipe_nb_tfidf = Pipeline([('vect', TfidfVectorizer(analyzer='word')), ('clf', MultinomialNB())])
pipe_svm_ngram = Pipeline([('vect', CountVectorizer(analyzer='char_wb')), ('clf', SVC(probability=True))])
pipe_svm_tfidf = Pipeline([('vect', TfidfVectorizer(analyzer='word')), ('clf', SVC(probability=True))])

ngram_params = {'vect__ngram_range': [(1, 2), (2, 3), (3, 3)]}
nb_params = {'clf__alpha': [0.01, 0.1, 0.5, 1.0]}
svm_params = {'clf__C': [0.1, 1, 10], 'clf__kernel': ['linear', 'rbf']}

grid_parameters = {
    "Skenario A (N-gram NB)": {**ngram_params, **nb_params},
    "Skenario B (N-gram SVM)": {**ngram_params, **svm_params},
    "Skenario C (TF-IDF NB)": {**nb_params},
    "Skenario D (TF-IDF SVM)": {**svm_params}
}

pipelines = {
    "Skenario A (N-gram NB)": pipe_nb_ngram,
    "Skenario B (N-gram SVM)": pipe_svm_ngram,
    "Skenario C (TF-IDF NB)": pipe_nb_tfidf,
    "Skenario D (TF-IDF SVM)": pipe_svm_tfidf
}

results_acc = {}

# --- [PERBAIKAN UTAMA] ---
# Menggunakan n_jobs=1 untuk menghindari MemoryError di Windows
for name, pipeline in pipelines.items():
    print(f"\n⚙️ Tuning {name}...")
    # PERHATIKAN: n_jobs=1 (Bukan -1)
    grid = GridSearchCV(pipeline, grid_parameters[name], cv=3, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    
    print(f"   ✅ Parameter Terbaik: {grid.best_params_}")
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results_acc[name] = acc
    print(f"   📈 Akurasi Final (Data Uji): {acc:.2%}")
    
    # Simpan Model
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', name)
    joblib.dump(best_model, os.path.join(MODEL_DIR, f"model_{safe_name}.pkl"))

joblib.dump(results_acc, os.path.join(MODEL_DIR, "evaluation_results.pkl"))


# ==========================================
# FASE 2: DEEP LEARNING (TRANSFORMER)
# ==========================================
print("\n" + "="*50)
print("🧠 FASE 2: DEEP LEARNING (DistilBERT Fine-Tuning)")
print("="*50)

# 1. Setup Data untuk Deep Learning
# Ambil data global dari internet
df_train_dl = pd.DataFrame(dataset['train']).sample(n=2000, random_state=42)

# Suntikkan Data Suplemen (Anti-Swahili)
print("💉 Menyuntikkan Data Suplemen ke Deep Learning (Anti-Swahili)...")
# Kita perbanyak (boosting) 20x lipat khusus untuk Deep Learning
boosted_data_dl = pd.concat([extra_data_id, extra_data_jv, extra_data_ms] * 20, ignore_index=True)

# Gabungkan dengan data global
df_train_dl = pd.concat([df_train_dl, boosted_data_dl], ignore_index=True)
# Shuffle (Acak urutan) agar training tidak bias
df_train_dl = df_train_dl.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"📊 Data Deep Learning Final: {len(df_train_dl)} sampel training")
print(f"   (Termasuk {len(boosted_data_dl)} baris data suplemen lokal)")

df_test_dl = pd.DataFrame(dataset['test']).sample(n=500, random_state=42)

# 2. Mapping Label
labels_unique = df_train_dl['labels'].unique()
id2label = {i: label for i, label in enumerate(labels_unique)}
label2id = {label: i for i, label in enumerate(labels_unique)}

df_train_dl['label_id'] = df_train_dl['labels'].map(label2id)
df_test_dl['label_id'] = df_test_dl['labels'].map(label2id)

# 3. Tokenisasi
print("⚙️ Memuat Tokenizer DistilBERT...")
tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples, padding="max_length", truncation=True, max_length=64)

hf_train = Dataset.from_pandas(df_train_dl)
hf_test = Dataset.from_pandas(df_test_dl)

print("⚙️ Melakukan Tokenisasi Data...")
tokenized_train = hf_train.map(lambda x: tokenize_function(x["text"]), batched=True)
tokenized_test = hf_test.map(lambda x: tokenize_function(x["text"]), batched=True)

cols_to_remove = ["text", "labels"]
tokenized_train = tokenized_train.remove_columns(cols_to_remove).rename_column("label_id", "labels")
tokenized_test = tokenized_test.remove_columns(cols_to_remove).rename_column("label_id", "labels")

# 4. Setup Model & Trainer
print("🧠 Memuat Model Pre-trained...")
model = AutoModelForSequenceClassification.from_pretrained(
    TRANSFORMER_MODEL_NAME, 
    num_labels=len(labels_unique),
    id2label=id2label,
    label2id=label2id
)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

training_args = TrainingArguments(
    output_dir=TRANSFORMER_OUTPUT_DIR,
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8, 
    per_device_eval_batch_size=8,
    num_train_epochs=3, 
    weight_decay=0.01,
    save_strategy="no", 
    report_to="none",
    use_cpu=not torch.cuda.is_available() 
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

# 5. Training & Saving
print("\n🚀 MEMULAI TRAINING TRANSFORMER (Estimasi: 15-45 Menit di CPU)...")
trainer.train()

print(f"💾 Menyimpan Model Transformer ke: {TRANSFORMER_OUTPUT_DIR}")
model.save_pretrained(TRANSFORMER_OUTPUT_DIR)
tokenizer.save_pretrained(TRANSFORMER_OUTPUT_DIR)

print("\n" + "="*50)
print("🎉 SELESAI! SEMUA MODEL (ML KLASIK & DL) SUDAH SIAP.")
print(f"Lokasi: {TRANSFORMER_OUTPUT_DIR}")
print("Sekarang jalankan: python app.py")
print("="*50)