# agent/rag/document_loader.py

import os


class DocumentLoader:
    """
    文档加载器：
    负责从本地文件夹读取文档内容
    """

    def load_txt(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def load_folder_txt(self, folder_path):
        docs = []

        for file in os.listdir(folder_path):
            if file.endswith(".txt"):
                path = os.path.join(folder_path, file)
                docs.append(self.load_txt(path))

        return docs
