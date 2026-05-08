from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

load_dotenv()

import os
import io
import fitz
import pytesseract
from PIL import Image
from docx import Document
from sentence_transformers import SentenceTransformer
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI


app = Flask(__name__)

client_ai = OpenAI()

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

PDF_KLASORU = "pdfler"
DB_KLASORU = "vectorstore"

os.makedirs(PDF_KLASORU, exist_ok=True)
os.makedirs(DB_KLASORU, exist_ok=True)

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

client = chromadb.PersistentClient(path=DB_KLASORU)
collection = client.get_or_create_collection(name="ders_notlari")


# ---------------- PDF / DOCX OKUMA ----------------

def pdf_sayfalari_oku(pdf_yolu):
    sayfalar = []

    doc = fitz.open(pdf_yolu)

    for i, sayfa in enumerate(doc):
        metin = sayfa.get_text()

        if not metin.strip():
            pix = sayfa.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            metin = pytesseract.image_to_string(img, lang="tur")

        if metin.strip():
            sayfalar.append({
                "sayfa": i + 1,
                "metin": metin
            })

    return sayfalar


def docx_oku(dosya_yolu):
    doc = Document(dosya_yolu)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])


# ---------------- DOSYALARI İŞLE ----------------

def pdfleri_isle():
    global collection

    try:
        client.delete_collection(name="ders_notlari")
    except:
        pass

    collection = client.get_or_create_collection(name="ders_notlari")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    ids = []
    docs = []
    metas = []

    idx = 0

    for dosya in os.listdir(PDF_KLASORU):
        yol = os.path.join(PDF_KLASORU, dosya)

        if dosya.lower().endswith(".pdf"):
            sayfalar = pdf_sayfalari_oku(yol)

            for s in sayfalar:
                parcalar = splitter.split_text(s["metin"])

                for p in parcalar:
                    ids.append(str(idx))
                    docs.append(p)
                    metas.append({
                        "kaynak": dosya,
                        "sayfa": s["sayfa"]
                    })
                    idx += 1

        elif dosya.lower().endswith(".docx"):
            metin = docx_oku(yol)
            parcalar = splitter.split_text(metin)

            for p in parcalar:
                ids.append(str(idx))
                docs.append(p)
                metas.append({
                    "kaynak": dosya,
                    "sayfa": "-"
                })
                idx += 1

    if docs:
        emb = model.encode(docs).tolist()

        collection.add(
            ids=ids,
            documents=docs,
            embeddings=emb,
            metadatas=metas
        )

    return len(docs)


# ---------------- SORUYA UYGUN PARÇA BUL ----------------

def cevap_bul(soru):
    try:
        sayi = collection.count()

        if sayi == 0:
            return None

        emb = model.encode([soru]).tolist()[0]

        sonuc = collection.query(
            query_embeddings=[emb],
            n_results=8
        )

        return sonuc

    except:
        return None


# ---------------- LLM CEVAP ----------------

def llm_cevap(soru, docs):
    if not docs:
        return "Bu bilgi yüklenen ders notlarında bulunamadı."

    context = "\n\n".join(docs).strip()

    if not context:
        return "Bu bilgi yüklenen ders notlarında bulunamadı."

    response = client_ai.chat.completions.create(
        model="gpt-4.1-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """
Sen bir ders PDF asistanısın.

Kesin kurallar:
- Sadece verilen PDF/DOCX ders notu parçalarına göre cevap ver.
- Kendi genel bilgini kullanma.
- Notlarda olmayan bilgi için tahmin yapma.
- Eğer sorunun cevabı verilen parçalarda yoksa sadece şu cümleyi yaz:
Bu bilgi yüklenen ders notlarında bulunamadı.
- Cevap varsa kısa, net ve düzenli yaz.
- Gereksiz uzun açıklama yapma.
"""
            },
            {
                "role": "user",
                "content": f"""
PDF/DOCX ders notu parçaları:

{context}

Öğrencinin sorusu:
{soru}

Cevap:
"""
            }
        ]
    )

    cevap = response.choices[0].message.content.strip()

    if not cevap:
        return "Bu bilgi yüklenen ders notlarında bulunamadı."

    return cevap


# ---------------- ROUTES ----------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    try:
        sayi = pdfleri_isle()

        if sayi == 0:
            return jsonify({
                "message": "pdfler klasöründe okunabilir PDF/DOCX bulunamadı."
            })

        return jsonify({
            "message": f"{sayi} parça sisteme eklendi."
        })

    except Exception as e:
        return jsonify({
            "message": f"Hata oluştu: {str(e)}"
        }), 500


@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.json
        soru = data.get("question", "").strip()

        if not soru:
            return jsonify({
                "answer": "Lütfen bir soru yaz."
            })

        sonuc = cevap_bul(soru)

        if sonuc is None:
            return jsonify({
                "answer": "Bu bilgi yüklenen ders notlarında bulunamadı."
            })

        docs = sonuc["documents"][0] if sonuc["documents"] else []

        if not docs:
            return jsonify({
                "answer": "Bu bilgi yüklenen ders notlarında bulunamadı."
            })

        cevap = llm_cevap(soru, docs)

        return jsonify({
            "answer": cevap
        })

    except Exception as e:
        return jsonify({
            "answer": f"Hata oluştu: {str(e)}"
        }), 500


if __name__ == "__main__":
    app.run(debug=True)