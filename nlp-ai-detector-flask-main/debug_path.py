import os

# 1. Cek di mana kita sekarang
lokasi_sekarang = os.getcwd()
print(f"\n📍 Terminal Anda sedang aktif di: {lokasi_sekarang}")

# 2. Cek Folder Models
path_models = os.path.join(lokasi_sekarang, 'models')
path_transformer = os.path.join(path_models, 'transformer_model')

print(f"🔎 Mencari folder transformer di: {path_transformer}")

# 3. Hasil Pengecekan
if os.path.exists(path_transformer):
    print("✅ STATUS: Folder DITEMUKAN!")
    isi = os.listdir(path_transformer)
    print(f"📄 Isi folder: {isi}")
    
    if not isi:
        print("⚠️ TAPI KOSONG! (Ini masalahnya)")
    elif "config.json" not in isi:
        print("⚠️ TAPI ISI TIDAK LENGKAP! (Tidak ada config.json)")
        # Cek apakah ada folder checkpoint?
        for file in isi:
            if "checkpoint" in file:
                print(f"💡 AH! Ada folder '{file}'. File modelnya ngumpet di dalam sana!")
else:
    print("❌ STATUS: Folder TIDAK DITEMUKAN.")
    print("   Artinya folder 'models' Anda mungkin ada di tempat lain,")
    print("   atau nama foldernya salah ketik.")

print("\n")