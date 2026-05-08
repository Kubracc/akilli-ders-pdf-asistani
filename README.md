# 📚 Akıllı Ders PDF Asistanı

OCR destekli RAG tabanlı PDF/DOCX soru-cevap sistemi.

## 🚀 Proje Hakkında

Bu proje kullanıcıların yüklediği PDF ve DOCX ders notları üzerinden doğal dil ile soru sorabildiği akıllı bir RAG (Retrieval-Augmented Generation) sistemidir.

Sistem:

- PDF ve DOCX dosyalarını okur
- OCR ile görüntü tabanlı PDF’lerden metin çıkarır
- Metinleri chunking işleminden geçirir
- Embedding oluşturur
- ChromaDB içerisinde saklar
- Kullanıcının sorusuna göre en alakalı içerikleri bulur
- OpenAI GPT modeli ile cevap üretir

Eğer ilgili bilgi yüklenen dokümanlarda bulunmuyorsa sistem:

> “Bu bilgi yüklenen ders notlarında bulunamadı.”

cevabını verir.

---

# 🛠️ Kullanılan Teknolojiler

- Python
- Flask
- HTML
- CSS
- JavaScript
- OpenAI API
- ChromaDB
- Sentence Transformers
- Tesseract OCR
- PyMuPDF

---

# 📂 Proje Yapısı

```bash
project/
│
├── pdfler/
├── static/
├── templates/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
