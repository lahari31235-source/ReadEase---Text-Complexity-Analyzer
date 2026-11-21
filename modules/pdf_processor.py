"""
ReadEase - Document and PDF Processing Module
Extracts and cleans raw text from uploaded PDF or TXT files.
"""

import io
from typing import Optional

try:
    import pypdf
except ImportError:
    pypdf = None


def extract_text_from_file(uploaded_file) -> Optional[str]:
    """
    Extracts text from a Streamlit UploadedFile object (supports .txt and .pdf).
    """
    if uploaded_file is None:
        return None

    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        try:
            return uploaded_file.getvalue().decode("utf-8", errors="replace")
        except Exception:
            return None

    elif filename.endswith(".pdf"):
        if pypdf is None:
            return "Error: pypdf library is required for PDF processing."
        try:
            pdf_bytes = io.BytesIO(uploaded_file.getvalue())
            reader = pypdf.PdfReader(pdf_bytes)
            pages_text = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
            return "\n\n".join(pages_text)
        except Exception as e:
            return f"Error extracting PDF: {str(e)}"

    return None
