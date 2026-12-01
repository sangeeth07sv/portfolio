from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from document_qa.backend import router as document_router
from document_qa.frontend import router as document_pages
from frontend import page
from ticket_routing.backend import router as ticket_router
from ticket_routing.frontend import router as ticket_pages

app = FastAPI(title="AI Engineering Portfolio")
app.include_router(ticket_router)
app.include_router(document_router)
app.include_router(ticket_pages)
app.include_router(document_pages)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index():
    return page("AI Engineering Labs", '<p>Two interactive projects for practicing model evaluation and retrieval.</p><section><ul><li><a href="/ticket-routing">Support Ticket Routing &amp; Review</a></li><li><a href="/document-qa">Document Q&amp;A with Citations</a></li></ul></section>')
