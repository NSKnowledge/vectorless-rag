# simple_pageindex_rag_azure.py

import os
import time
import json
import asyncio
import requests
from pageindex import PageIndexClient
import pageindex.utils as utils
from openai import AsyncAzureOpenAI  # ✅ changed

# -------------------------
# CONFIG: set these
# -------------------------
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "YOUR_PAGEINDEX_API_KEY")

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "YOUR_AZURE_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://YOUR-RESOURCE.openai.azure.com/")
AZURE_OPENAI_API_VERSION = "2024-02-15-preview"  # adjust if needed
AZURE_DEPLOYMENT_NAME = "wns-fna-genai-gpt-4.1"  # ⚠️ this must be your Azure deployment name

PDF_URL = r"C:\Users\u350272\OneDrive - WNS\Documents\testproj\vectorlessRAG\data\DFSA1547_1843_VER700126_gen.pdf"
DOWNLOAD_DIR = "./data"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# -------------------------
# Initialize clients
# -------------------------
pi_client = PageIndexClient(api_key=PAGEINDEX_API_KEY)

# ✅ Azure client
azure_client = AsyncAzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version=AZURE_OPENAI_API_VERSION,
)

# -------------------------
# Async helper to call Azure OpenAI
# -------------------------
async def call_llm(prompt: str, temperature: float = 0.0) -> str:
    response = await azure_client.chat.completions.create(
        model=AZURE_DEPLOYMENT_NAME,  # ✅ deployment name (NOT model name)
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature
    )
    return response.choices[0].message.content.strip()

# -------------------------
# Main async flow
# -------------------------
async def main():

    # Step 0: Download PDF
    pdf_path = os.path.join(DOWNLOAD_DIR, PDF_URL.split("/")[-1])
    # if not os.path.exists(pdf_path):
    #     print("Downloading", PDF_URL)
    #     r = requests.get(PDF_URL, timeout=30)
    #     r.raise_for_status()
    #     with open(pdf_path, "wb") as f:
    #         f.write(r.content)
    #     print("Saved to", pdf_path)
    # else:
    #     print("PDF already present:", pdf_path)

    # Step 1: Submit to PageIndex
    print("Submitting document to PageIndex...")
    submit_resp = pi_client.submit_document(pdf_path)
    doc_id = submit_resp.get("doc_id") or submit_resp.get("id") or submit_resp
    print("Submitted. doc_id:", doc_id)

    # Poll for readiness
    print("Waiting for PageIndex tree generation...")
    for i in range(60):
        if pi_client.is_retrieval_ready(doc_id):
            print("Tree ready")
            break
        print(f"Sleeping 5s ({i+1}/60)")
        time.sleep(5)
    else:
        raise RuntimeError("Timeout waiting for PageIndex")

    # Get tree
    tree_resp = pi_client.get_tree(doc_id, node_summary=True)
    tree = tree_resp.get("result") if isinstance(tree_resp, dict) else tree_resp
    node_map = utils.create_node_mapping(tree)

    # Step 2: LLM tree search
    query = "What are the conclusions in this document?"
    tree_without_text = utils.remove_fields(tree.copy(), fields=["text"])

    search_prompt = f"""
    You are given a question and a tree structure of a document.
    Question: {query}
    Tree:
    {json.dumps(tree_without_text, indent=2)}

    Return JSON:
    {{
        "thinking": "...",
        "node_list": ["id1", "id2"]
    }}
    """

    print("Searching tree with LLM...")
    result_text = await call_llm(search_prompt)
    result = json.loads(result_text)

    retrieved_node_ids = result.get("node_list", [])

    # Step 3: Retrieve text
    retrieved_texts = []
    for nid in retrieved_node_ids:
        node = node_map.get(nid)
        if not node:
            continue
        node_text = node.get("text") or ""
        if isinstance(node_text, list):
            node_text = "\n\n".join(node_text)
        retrieved_texts.append(f"--- Node {nid}: {node.get('title')} ---\n{node_text}")

    combined_context = "\n\n".join(retrieved_texts) or "No context"

    # Step 4: Final answer
    answer_prompt = f"""
    Answer based only on context.

    Question: {query}
    Context:
    {combined_context}
    """

    final_answer = await call_llm(answer_prompt)

    print("\n=== Final Answer ===\n")
    print(final_answer)


if __name__ == "__main__":
    asyncio.run(main())