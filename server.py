import os
import json
import re
import httpx
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict
from mcp.server.mcpserver import MCPServer

FRASE_API_BASE = "https://api.frase.io/api/v1"
FRASE_API_KEY = os.environ.get("FRASE_API_KEY", "")

# Secret that forms part of the server's URL. Anyone with the full URL can use the server.
MCP_URL_SECRET = os.environ.get("MCP_URL_SECRET", "").strip()

# WARNING keeps request paths, which contain the secret, out of the access logs.
mcp = MCPServer("frase_mcp", log_level="WARNING")


def get_headers() -> dict:
    return {"token": FRASE_API_KEY, "Content-Type": "application/json"}


def handle_error(e: Exception) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        if e.response.status_code == 401:
            return "Error: Invalid API key. Check your FRASE_API_KEY environment variable."
        elif e.response.status_code == 429:
            return "Error: Rate limit exceeded. You have hit the 500 requests/hour limit."
        return f"Error: Frase API returned status {e.response.status_code}: {e.response.text}"
    elif isinstance(e, httpx.TimeoutException):
        return "Error: Request timed out. Please try again."
    return f"Error: {type(e).__name__}: {str(e)}"


# --- Input Models ---

class ProcessSerpInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(..., description="The keyword or topic to analyze (e.g. 'architecture firm marketing')", min_length=1)
    lang: Optional[str] = Field(default="en", description="Language code (e.g. 'en', 'es', 'fr')")
    country: Optional[str] = Field(default="us", description="Country code for search results (e.g. 'us', 'gb', 'ca')")
    count: Optional[int] = Field(default=20, description="Number of competitor pages to analyze (default 20)", ge=1, le=20)
    user_url: Optional[str] = Field(default=None, description="Optional: your own URL to score against competitors")


class ProcessUrlInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    url: str = Field(..., description="The URL to extract content from", min_length=1)
    include_full_text: Optional[bool] = Field(default=True, description="Include the full cleaned text in the response")


class GetDocumentInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    doc_id: str = Field(..., description="The Frase document ID to retrieve", min_length=1)


class GetDocumentsByUserInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    email: str = Field(..., description="The email address of the user whose documents to fetch", min_length=1)


# --- Tools ---

@mcp.tool(
    name="frase_process_serp",
    annotations={
        "title": "Analyze SERP Competitors",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    }
)
async def frase_process_serp(params: ProcessSerpInput) -> str:
    """Search Google and analyze the top competitor pages for a keyword.

    Processes the top pages ranking for a query and returns aggregated insights
    including topic clusters, entities, average word counts, and per-URL data.
    If user_url is provided, scores that page against the competitors.

    Args:
        params (ProcessSerpInput): Contains:
            - query (str): Keyword to analyze
            - lang (str): Language code (default: 'en')
            - country (str): Country code (default: 'us')
            - count (int): Number of results to process (default: 20)
            - user_url (str, optional): Your URL to score against competitors

    Returns:
        str: JSON with aggregate_metrics, cluster_info, user_url_metrics (if provided), and items list
    """
    body = {
        "query": params.query,
        "lang": params.lang,
        "country": params.country,
        "count": params.count,
    }
    if params.user_url:
        body["user_url"] = params.user_url

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{FRASE_API_BASE}/process_serp",
                headers=get_headers(),
                json=body,
            )
            response.raise_for_status()
            data = response.json()

        items = data.get("items") or []
        result = {
            "query": params.query,
            "aggregate_metrics": data.get("aggregate_metrics") or {},
            "cluster_info": data.get("cluster_info") or [],
            "item_count": len(items),
            "items": [
                {
                    "url": item.get("url"),
                    "title": item.get("title"),
                    "word_count": item.get("word_count"),
                    "entities": (item.get("entities") or [])[:15],
                    "questions": (item.get("questions") or [])[:5],
                }
                for item in items
            ],
        }
        if params.user_url and "user_url_metrics" in data:
            result["user_url_metrics"] = data["user_url_metrics"]

        return json.dumps(result, indent=2)

    except Exception as e:
        return handle_error(e)


@mcp.tool(
    name="frase_process_url",
    annotations={
        "title": "Extract Content from URL",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    }
)
async def frase_process_url(params: ProcessUrlInput) -> str:
    """Extract and analyze content from a single URL.

    Returns structured data including title, word count, key topics (entities),
    questions covered, statistics found, and full cleaned text.

    Args:
        params (ProcessUrlInput): Contains:
            - url (str): The URL to process
            - include_full_text (bool): Whether to include full text (default: True)

    Returns:
        str: JSON with title, word_count, entities, questions, statistics, assets, and clean_text
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{FRASE_API_BASE}/process_url",
                headers=get_headers(),
                json={"url": params.url, "include_full_text": params.include_full_text},
            )
            response.raise_for_status()
            data = response.json()

        result = {
            "url": params.url,
            "title": data.get("title"),
            "description": data.get("description"),
            "word_count": data.get("word_count"),
            "language": data.get("language"),
            "entities": data.get("entities", [])[:30],
            "questions": data.get("questions", []),
            "statistics": data.get("statistics", []),
            "assets": data.get("assets", []),
        }
        if params.include_full_text:
            result["clean_text"] = data.get("clean_text", "")

        return json.dumps(result, indent=2)

    except Exception as e:
        return handle_error(e)


@mcp.tool(
    name="frase_get_document",
    annotations={
        "title": "Get Frase Document",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }
)
async def frase_get_document(params: GetDocumentInput) -> str:
    """Retrieve a specific Frase document by its ID.

    Returns document metadata and HTML content for a given document ID.

    Args:
        params (GetDocumentInput): Contains:
            - doc_id (str): The Frase document ID

    Returns:
        str: JSON with doc_owner, user_name, date_created, last_edited, title, query, html
    """
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                f"{FRASE_API_BASE}/get_document_id",
                headers=get_headers(),
                json={"doc_id": params.doc_id},
            )
            response.raise_for_status()
            return json.dumps(response.json(), indent=2)

    except Exception as e:
        return handle_error(e)


@mcp.tool(
    name="frase_get_documents_by_user",
    annotations={
        "title": "Get All Documents by User",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }
)
async def frase_get_documents_by_user(params: GetDocumentsByUserInput) -> str:
    """Fetch all Frase documents created by a specific user email.

    Returns a list of documents with their titles, queries, and dates.

    Args:
        params (GetDocumentsByUserInput): Contains:
            - email (str): The user's email address

    Returns:
        str: JSON array of documents, each with title, query, date_created, last_edited, doc_owner
    """
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                f"{FRASE_API_BASE}/get_documents_email",
                headers=get_headers(),
                json={"email": params.email},
            )
            response.raise_for_status()
            docs = response.json()

        summarized = [
            {
                "doc_owner": doc.get("doc_owner"),
                "user_name": doc.get("user_name"),
                "title": doc.get("title"),
                "query": doc.get("query"),
                "date_created": doc.get("date_created"),
                "last_edited": doc.get("last_edited"),
            }
            for doc in (docs if isinstance(docs, list) else [])
        ]
        return json.dumps({"count": len(summarized), "documents": summarized}, indent=2)

    except Exception as e:
        return handle_error(e)


if __name__ == "__main__":
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", MCP_URL_SECRET):
        raise SystemExit(
            "MCP_URL_SECRET must be set to at least 32 letters, numbers, hyphens or underscores."
        )
    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        stateless_http=True,
        streamable_http_path=f"/{MCP_URL_SECRET}/mcp",
    )
