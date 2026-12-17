# Breast Cancer Diagnostic - Streamlit

Aplikasi klasifikasi diagnosis kanker payudara untuk proyek UAS Machine Learning.

## Fitur
- Ringkasan dataset dan pratinjau data
- Exploratory Data Analysis (EDA)
- Enam model klasifikasi: Logistic Regression, KNN, SVC Linear, SVC RBF, Random Forest, dan HistGradientBoosting
- Evaluasi 5-Fold Stratified Cross-Validation
- Metrik Accuracy, Precision, Recall, dan F1-Score
- Confusion Matrix dan Classification Report
- Prediksi satu data baru
- Upload dataset CSV sendiri

## Menjalankan di komputer
1. Install Python.
2. Buka terminal pada folder proyek.
3. Jalankan:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

Jika tidak mengunggah CSV, aplikasi menggunakan Breast Cancer Wisconsin Diagnostic yang tersedia pada scikit-learn (569 baris, 30 fitur numerik).

## Format CSV
File CSV harus memiliki satu kolom target bernama `diagnosis`, `target`, `class`, atau `label`.
Untuk dataset WDBC, nilai target dapat berupa `M` (Malignant/Ganas) dan `B` (Benign/Jinak).
Kolom `id` akan diabaikan. Fitur prediktor yang digunakan adalah kolom numerik.

## Deploy gratis ke Streamlit Community Cloud
1. Buat akun GitHub dan repository baru, misalnya `breast-cancer-diagnostic`.
2. Unggah `app.py` dan `requirements.txt` ke repository.
3. Buka https://share.streamlit.io/ atau Streamlit Community Cloud melalui https://streamlit.io/cloud.
4. Login dengan GitHub dan pilih **New app**.
5. Pilih repository, branch `main`, dan file utama `app.py`.
6. Klik **Deploy**. Tunggu proses instalasi selesai.
7. Salin URL aplikasi yang diberikan Streamlit untuk dicantumkan pada lembar jawaban UAS.

## Catatan
Aplikasi ini merupakan alat pembelajaran machine learning, bukan perangkat diagnosis medis.
