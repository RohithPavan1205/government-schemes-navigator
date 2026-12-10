
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdfs():

    documents = []

    pdf_files = Path("data/cleaned").glob("*.pdf")

    for file in pdf_files:

        print("Processing:", file.name)

        reader = PdfReader(file)

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():

                doc = Document(
                    page_content=text,
                    metadata={
                        "source": file.name,
                        "page": page_number + 1
                    }
                )

                documents.append(doc)

    print("Total pages extracted:", len(documents))

    return documents
