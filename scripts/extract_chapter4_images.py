"""Extract images (screenshots/figures) from Chapter 4 pages of the PDF.
Saves extracted images to data/images/ for manual review.
"""
import fitz
import os

PDF_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'chapter 1-5_071628.pdf'))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'images'))
os.makedirs(OUT_DIR, exist_ok=True)

def extract_pages(start_page=41, end_page=57):
    # fitz pages are 0-indexed
    doc = fitz.open(PDF_PATH)
    for p in range(start_page-1, end_page):
        page = doc[p]
        image_list = page.get_images(full=True)
        if not image_list:
            # render page to image as fallback
            pix = page.get_pixmap(dpi=150)
            out = os.path.join(OUT_DIR, f'page_{p+1}_render.png')
            pix.save(out)
            print('Rendered page', p+1, '->', out)
            continue
        for i, img in enumerate(image_list, start=1):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            out = os.path.join(OUT_DIR, f'page_{p+1}_img_{i}.png')
            if pix.n < 5:       # RGB
                pix.save(out)
            else:               # CMYK: convert
                pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(out)
            print('Saved', out)

if __name__ == '__main__':
    extract_pages(41, 57)
