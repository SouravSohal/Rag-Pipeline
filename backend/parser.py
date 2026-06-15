import io
import re
from typing import List
import pypdf
import docx

class DocumentParser:
    """
    Structure-Aware Document Parser.
    Extracts text, paragraphs, and tables from raw PDF and DOCX files.
    Ensures layout formatting is preserved where possible.
    """
    def __init__(self):
        pass

    def parse_pdf(self, file_bytes: bytes) -> List[str]:
        """
        Parses PDF bytes, extracts text per page, and segments into structural paragraphs.
        """
        paragraphs = []
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if not text:
                    continue
                
                # Split page text into structural paragraphs using blank lines or indentation patterns
                # Replace single newlines within sentences with spaces, but keep double newlines (paragraphs)
                # Normalize line breaks
                text = text.replace('\r\n', '\n').replace('\r', '\n')
                
                # Split by double newlines or multiple spacing
                raw_paras = re.split(r'\n\s*\n', text)
                
                for rp in raw_paras:
                    # Clean up layout artifacts (hyphenation at line ends, single newlines inside paragraph)
                    cleaned = rp.replace('-\n', '').replace('\n', ' ')
                    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
                    if len(cleaned) > 20: # skip header/footer page numbers or noise
                        paragraphs.append(cleaned)
                        
        except Exception as e:
            raise ValueError(f"Failed to parse PDF document: {str(e)}")
            
        return paragraphs

    def parse_docx(self, file_bytes: bytes) -> List[str]:
        """
        Parses Word document (.docx) bytes, preserving paragraphs, list structures, and tables.
        Translates tables into clean markdown tables.
        """
        paragraphs = []
        try:
            doc = docx.Document(io.BytesIO(file_bytes))
            
            # Read paragraphs
            for p in doc.paragraphs:
                text = p.text.strip()
                if len(text) > 15:
                    # Capture formatting clues: if bold/header style, we can represent it
                    paragraphs.append(text)
            
            # Read tables and format as Markdown tables
            for table in doc.tables:
                markdown_rows = []
                for row_idx, row in enumerate(table.rows):
                    cells = [cell.text.replace('\n', ' ').strip() for cell in row.cells]
                    # Simple de-duplication of cell texts (python-docx lists merged cell content multiple times)
                    cleaned_cells = []
                    for c in cells:
                        if not cleaned_cells or cleaned_cells[-1] != c:
                            cleaned_cells.append(c)
                    
                    row_md = "| " + " | ".join(cleaned_cells) + " |"
                    markdown_rows.append(row_md)
                    
                    # Add separator after header
                    if row_idx == 0:
                        separator = "| " + " | ".join("---" for _ in cleaned_cells) + " |"
                        markdown_rows.append(separator)
                
                if markdown_rows:
                    table_md = "\n".join(markdown_rows)
                    paragraphs.append(table_md)
                    
        except Exception as e:
            raise ValueError(f"Failed to parse DOCX document: {str(e)}")
            
        return paragraphs

    def parse_file(self, file_name: str, file_bytes: bytes) -> List[str]:
        """
        Determines file type by extension and extracts its structured paragraphs.
        """
        ext = file_name.split('.')[-1].lower()
        if ext == 'pdf':
            return self.parse_pdf(file_bytes)
        elif ext in ['docx', 'doc']:
            return self.parse_docx(file_bytes)
        elif ext in ['txt', 'md']:
            # Normal text file parse
            text = file_bytes.decode('utf-8', errors='ignore')
            text = text.replace('\r\n', '\n').replace('\r', '\n')
            return [p.strip() for p in text.split('\n') if len(p.strip()) > 10]
        else:
            raise ValueError(f"Unsupported file format: {ext}. System accepts .pdf, .docx, .txt, .md")
