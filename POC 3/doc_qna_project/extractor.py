import pdfplumber
from docx import Document
import pandas as pd
from PIL import Image
from pathlib import Path
import easyocr
import fitz

# Initialize OCR reader once
reader = easyocr.Reader(['en'])

def extract_pdf(path):
    texts = []
    pages = []

    try:
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                txt = page.extract_text() or ""
                if not txt.strip():
                    with fitz.open(path) as doc:
                        pix = doc.load_page(i - 1).get_pixmap(dpi=200)
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    result = reader.readtext(img)
                    txt = " ".join([res[1] for res in result])
                texts.append(txt)
                pages.append(i)
    except Exception as e:
        print("Error reading PDF:", str(e))

    return texts, pages

def extract_docx(path):
    texts = []
    try:
        doc = Document(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        texts.append(text)
    except Exception as e:
        print("Error reading DOCX:", str(e))

    return texts, [1]

def extract_xlsx(path):
    text_blocks = []
    pages = []

    try:
        xl = pd.ExcelFile(path)
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            text_blocks.append(df.to_csv(index=False))
            pages.append(sheet)
    except Exception as e:
        print("Error reading Excel:", str(e))

    return text_blocks, pages

def extract_image(path):
    texts = []
    try:
        img = Image.open(path)
        results = reader.readtext(img)
        text = " ".join([res[1] for res in results])
        texts.append(text)
    except Exception as e:
        print("Error reading image:", str(e))

    return texts, [1]

def extract_document(path):
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return extract_pdf(path)
    elif ext == ".docx":
        return extract_docx(path)
    elif ext in [".xls", ".xlsx"]:
        return extract_xlsx(path)
    elif ext in [".png", ".jpg", ".jpeg"]:
        return extract_image(path)
    else:
        raise ValueError("Unsupported file type: " + ext)
