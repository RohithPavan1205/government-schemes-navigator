
import pickle
from pathlib import Path


def save_documents(documents):

    Path("data/processed").mkdir(parents=True, exist_ok=True)

    with open("data/processed/documents.pkl", "wb") as file:
        pickle.dump(documents, file)

    print("Documents saved successfully!")


def load_documents():

    with open("data/processed/documents.pkl", "rb") as file:
        documents = pickle.load(file)

    print("Documents loaded successfully!")

    return documents


def save_chunks(chunks):

    with open("data/processed/chunks.pkl", "wb") as file:
        pickle.dump(chunks, file)

    print("Chunks saved successfully!")


def load_chunks():

    with open("data/processed/chunks.pkl", "rb") as file:
        chunks = pickle.load(file)

    print("Chunks loaded successfully!")

    return chunks