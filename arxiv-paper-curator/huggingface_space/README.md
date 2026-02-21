# Hugging Face Space Instructions

This folder contains a lightweight wrapper that lets you deploy the **AIQverse Quantum Computing & AI for Finance Papers Curator** as a Hugging Face Space.

## Files

| File | Purpose |
|------|---------|
| `app.py` | Imports the production Gradio interface from `src/gradio_app` and launches it when the Space boots. |
| `requirements.txt` | Minimal dependency set that Hugging Face installs inside the Space container. |

## Deploy Steps

1. Create a new Space on https://huggingface.co/spaces (choose the **Gradio** SDK).
2. Upload `app.py`, `requirements.txt`, and the `src` + `static` folders from this repo.  
   You can either push via git:
   ```bash
   cd huggingface_space
   hf_repo=https://huggingface.co/spaces/<org>/<space-name>
   git clone $hf_repo space && cd space
   cp -R ../../src ../../static ../huggingface_space/app.py ../huggingface_space/requirements.txt .
   git add .
   git commit -m "Deploy AIQverse curator"
   git push
   ```
3. In the Space settings, set the **Hardware** tier high enough to run Docling + Transformers (at least 16 GB RAM).
4. Update the Space secrets with your `.env` values (OpenSearch URL, Redis, Langfuse keys, etc.).
5. Click **Restart Space**. Once it builds, share the Space URL with partners.

> **Note:** Hugging Face Spaces currently requires outbound access to your API endpoints (OpenSearch, Redis, Langfuse). Make sure those services are reachable from the Space or tunnel them through HTTPS endpoints.
