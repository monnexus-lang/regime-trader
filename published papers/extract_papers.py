"""Extract text from PDF papers and write to text files."""
import sys, os
sys.path.insert(0, r"c:\Users\moses\Desktop\AI Projects\regime-trader\.venv\Lib\site-packages")

try:
    from pypdf import PdfReader
except ImportError:
    os.system("pip install pypdf -q")
    from pypdf import PdfReader

papers_dir = r"c:\Users\moses\Desktop\AI Projects\regime-trader\published papers"
out_dir = r"c:\Users\moses\Desktop\AI Projects\regime-trader\published papers\text"

os.makedirs(out_dir, exist_ok=True)

for fname in os.listdir(papers_dir):
    if not fname.endswith('.pdf'):
        continue
    fpath = os.path.join(papers_dir, fname)
    try:
        reader = PdfReader(fpath)
        meta = reader.metadata
        title = meta.title if meta and meta.title else fname
        author = meta.author if meta and meta.author else "Unknown"
        text_out = f"TITLE: {title}\nAUTHOR: {author}\nPAGES: {len(reader.pages)}\n\n"
        for i, page in enumerate(reader.pages[:10]):  # First 10 pages
            text_out += f"\n--- Page {i+1} ---\n"
            text_out += page.extract_text()
        outpath = os.path.join(out_dir, fname.replace('.pdf', '.txt'))
        with open(outpath, 'w', encoding='utf-8') as f:
            f.write(text_out)
        print(f"Extracted: {fname} -> {outpath}")
    except Exception as e:
        print(f"FAILED {fname}: {e}")

print("\nDONE")
