import sys, subprocess, os
pdf_path = r"c:\Users\Batman\Downloads\Kai project\chapter 1-5_071628.pdf"
out_path = r"c:\Users\Batman\Downloads\Kai project\chapter_1_5_text.txt"
try:
    import PyPDF2
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "PyPDF2"]) 
    import PyPDF2
reader = PyPDF2.PdfReader(pdf_path)
with open(out_path, "w", encoding="utf-8") as f:
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        f.write(f"---PAGE {i}---\n")
        f.write(text + "\n\n")
print("WROTE:", out_path)
