from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from frontend import demo

router = APIRouter()


@router.get("/document-qa", response_class=HTMLResponse)
def document_demo():
    return demo("Document Q&A with Citations", "document", "Ask questions about a five-document sample corpus, inspect cited evidence, and compare lexical search with TF-IDF vector ranking.", "How long is my password reset link valid?")
