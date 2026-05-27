from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional

import requests
from fastmcp import FastMCP


mcp = FastMCP(name="LightRAG MCP Server")


QueryMode = Literal["local", "global", "hybrid", "mix", "naive", "bypass"]

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


@mcp.tool
def lightrag_retrieve(
    query: str,
    mode: QueryMode = "mix",
    top_k: int = 8,
    chunk_top_k: int = 16,
) -> Dict[str, Any]:
    """
    使用 LightRAG 的 /query/data 接口执行检索，并返回当前检索到的内容。

    返回内容中会包含：
    - 检索到的文本块内容
    - 对应的文件路径（包括图片文件路径）
    - 是否为图片文件的简单标记
    """
    if not query or len(query.strip()) < 3:
        return {
            "status": "failure",
            "message": "query 文本长度必须至少为 3 个字符",
            "data": {},
        }

    base_url = os.getenv("LIGHTRAG_BASE_URL", "http://localhost:19621")
    api_key = os.getenv("LIGHTRAG_API_KEY", "")

    endpoint = f"{base_url.rstrip('/')}/query/data"

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    payload: Dict[str, Any] = {
        "query": query,
        "mode": mode,
        "top_k": top_k,
        "chunk_top_k": chunk_top_k,
    }

    try:
        response = requests.post(endpoint, json=payload, headers=headers, timeout=60)
    except Exception as exc:  # requests.RequestException is not always imported
        return {
            "status": "failure",
            "message": f"无法连接到 LightRAG 服务器: {exc}",
            "data": {},
        }

    if not response.ok:
        return {
            "status": "failure",
            "message": (
                f"LightRAG /query/data 调用失败，"
                f"HTTP {response.status_code}: {response.text[:200]}"
            ),
            "data": {},
        }

    try:
        raw = response.json()
    except ValueError as exc:
        return {
            "status": "failure",
            "message": f"无法解析 LightRAG 返回的 JSON: {exc}",
            "data": {},
        }

    status = raw.get("status", "success")
    message = raw.get("message", "")
    data = raw.get("data") or {}
    metadata = raw.get("metadata") or {}

    # aquery_data data section:
    # - entities: [...]
    # - relationships: [...]
    # - chunks: [{content, file_path, chunk_id, reference_id}, ...]
    # - references: [{reference_id, file_path}, ...]
    chunks: List[Dict[str, Any]] = data.get("chunks", []) or []
    references: List[Dict[str, Any]] = data.get("references", []) or []

    # 映射 reference_id -> file_path，便于为缺失 file_path 的 chunk 填充
    ref_map: Dict[str, str] = {}
    for ref in references:
        ref_id = ref.get("reference_id")
        file_path = ref.get("file_path")
        if isinstance(ref_id, str) and isinstance(file_path, str):
            ref_map[ref_id] = file_path

    results: List[Dict[str, Optional[Any]]] = []
    for chunk in chunks:
        content = chunk.get("content", "")
        ref_id = chunk.get("reference_id")
        file_path = chunk.get("file_path") or (ref_map.get(ref_id) if isinstance(ref_id, str) else None)

        is_image = False
        if isinstance(file_path, str):
            lower_path = file_path.lower()
            is_image = any(lower_path.endswith(ext) for ext in IMAGE_EXTENSIONS)

        results.append(
            {
                "reference_id": ref_id,
                "file_path": file_path,
                "is_image": is_image,
                "text": content,
            }
        )

    return {
        "status": status,
        "message": message,
        "query": query,
        "mode": mode,
        "results": results,
        "metadata": metadata,
    }


if __name__ == "__main__":
    # 运行方式：
    #   python lightrag_mcp_server.py
    # 或使用 FastMCP CLI：
    #   fastmcp run lightrag_mcp_server.py
    mcp.run()

