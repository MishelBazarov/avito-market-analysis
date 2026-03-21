from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

def build_pdf(output_path, images):
    c = canvas.Canvas(output_path, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Avito Marketplace Price Analysis")

    c.setFont("Helvetica", 11)
    c.drawString(50, height - 80, "Automated analytical report")

    y = height - 130

    for img_path, title in images:
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, title)
        y -= 20

        c.drawImage(img_path, 50, y - 250, width=500, height=250)
        y -= 300

        if y < 100:
            c.showPage()
            y = height - 50

    c.save()