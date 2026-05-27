# Agentic LightRAG Assistant

This repository integrates a Qwen-Agent based assistant with a LightRAG knowledge-base service for multimodal document retrieval, tool calling, and web-based question answering.

## Repository Layout

```text
qwen-agent/   Modified Qwen-Agent based agent UI, tools, and MCP integration
lightrag/     Modified LightRAG server, API, and MCP server
LICENSES/     Upstream license texts and open-source notice
docs/         Modification and security notes
.env.example  Public configuration template
```

## Open Source Notice

This project contains modified versions of two open-source projects:

- Qwen-Agent, licensed under Apache License 2.0.
- LightRAG, licensed under MIT License.

Original copyrights remain with the respective upstream authors and contributors. See `LICENSES/NOTICE.md` and `docs/MODIFICATIONS.md` for details.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
cp .env.example .env
```

Install dependencies for each component according to its upstream packaging files:

```bash
pip install -e ./lightrag
pip install -e ./qwen-agent
```

If you use Qwen-Agent server config, copy the template and edit locally:

```bash
cp qwen-agent/qwen_server/server_config.example.json qwen-agent/qwen_server/server_config.json
```

`server_config.json` is ignored by Git.

## Configuration

Important environment variables:

- `SILICONFLOW_API_KEY`: model API key used by Qwen-Agent.
- `QWEN_AGENT_MODEL` / `QWEN_AGENT_MODEL_TYPE` / `QWEN_AGENT_MODEL_SERVER`: Qwen-Agent model backend, example values are provided in `.env.example`.
- `BOCHA_API_KEY`: web search API key.
- `LIGHTRAG_BASE_URL`: LightRAG service URL, default `http://localhost:19621`.
- `LIGHTRAG_API_KEY`: optional LightRAG API key.
- `LIGHTRAG_PROJECT_PATH`: path to the local LightRAG project, default `../lightrag`.
- `LIGHTRAG_MCP_SERVER_PATH`: path to `lightrag_mcp_server.py`.
- `LLM_BINDING_HOST` / `LLM_BINDING_API_KEY`: LightRAG LLM backend.
- `EMBEDDING_BINDING_HOST` / `EMBEDDING_BINDING_API_KEY`: LightRAG embedding backend.
- `VISION_BASE_URL` / `VISION_API_KEY`: optional multimodal backend.

## Running

Start LightRAG v2 first:

```bash
cd lightrag
lightrag-server-v2
```

Then start the Qwen-Agent entry point in another shell:

```bash
cd qwen-agent
python main.py
```


## License

The included upstream code remains under its original licenses. See `LICENSES/Qwen-Agent-LICENSE`, `LICENSES/LightRAG-LICENSE`, and `LICENSES/NOTICE.md`.
