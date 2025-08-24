from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from docx import Document
import pandas as pd
from PIL import Image, ImageDraw

def create_sample_pdf(path="data/sample.pdf"):
    c = canvas.Canvas(path, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(100, 750, "Invoice Number: INV-2025-001")
    c.drawString(100, 730, "Date: 2025-08-18")
    c.drawString(100, 710, "Customer: John Doe")
    c.drawString(100, 690, "Total Amount: $1234.56")
    c.showPage()
    c.drawString(100, 750, "This is page 2 of the sample PDF.")
    c.save()

def create_sample_docx(path="data/sample.docx"):
    doc = Document()
    doc.add_heading("Purchase Order", 0)
    doc.add_paragraph("PO Number: PO-78910")
    doc.add_paragraph("Supplier: Acme Corp")
    doc.add_paragraph("Amount: $567.89")
    doc.save(path)

def create_sample_excel(path="data/sample.xlsx"):
    data = {
        "Item": ["Laptop", "Mouse", "Keyboard"],
        "Qty": [2, 5, 3],
        "Price": [800, 20, 30],
    }
    df = pd.DataFrame(data)
    df.to_excel(path, index=False)

def create_sample_image(path="data/invoice.png"):
    img = Image.new("RGB", (600, 300), color="white")
    d = ImageDraw.Draw(img)
    d.text((10, 10), "Invoice: IMG-123\nDate: 2025-08-18\nAmount: $99.99", fill="black")
    img.save(path)

if __name__ == "__main__":
    create_sample_pdf()
    create_sample_docx()
    create_sample_excel()
    create_sample_image()
    print("Sample files created inside /data/")
