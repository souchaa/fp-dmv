# Bloom Customer Studio 🌷

Aplikasi Streamlit untuk analisis segmentasi pelanggan berdasarkan notebook FP_DMV.

## Jalankan lokal
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, dan folder `.streamlit/` ke satu repository GitHub.
2. Pastikan file utama bernama `app.py`.
3. Di https://share.streamlit.io, pilih repository, branch, dan `app.py`.
4. Deploy. Dataset dapat diunggah melalui sidebar setelah aplikasi terbuka.

## Format CSV
Wajib memiliki kolom:
- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

Aplikasi juga menyediakan data sintetis untuk mencoba dashboard tanpa mengunggah file.
