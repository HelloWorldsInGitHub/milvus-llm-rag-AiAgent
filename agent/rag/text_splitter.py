#agent/rag/text_splitter.py
class TextSplitter:

    def split_text(self, text, chunk_size=500, overlap=50):

        chunks = []

        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += chunk_size - overlap

        return chunks
