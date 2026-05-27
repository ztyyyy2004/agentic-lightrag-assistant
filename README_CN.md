# Agentic LightRAG Assistant

本仓库将基于 Qwen-Agent 的智能体助手与 LightRAG 知识库服务集成在一起，用于多模态文档检索、工具调用和基于 Web 的问答。

![系统架构图](docs/system-architecture.png)

## 仓库结构

```text
qwen-agent/   基于 Qwen-Agent 修改的智能体界面、工具与 MCP 集成
lightrag/     修改后的 LightRAG 服务端、API 与 MCP 服务
LICENSES/     上游许可证文本与开源声明
docs/         修改说明与安全说明
.env.example  公开配置模板
```

## 开源声明

本项目包含以下两个开源项目的修改版本：

- Qwen-Agent，使用 Apache License 2.0 许可证。
- LightRAG，使用 MIT License 许可证。

原始版权归各自上游作者和贡献者所有。详情见 `LICENSES/NOTICE.md` 和 `docs/MODIFICATIONS.md`。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
cp .env.example .env
```

根据各组件的上游打包文件安装依赖：

```bash
pip install -e ./lightrag
pip install -e ./qwen-agent
```

如果需要使用 Qwen-Agent 的服务端配置，请复制模板并在本地修改：

```bash
cp qwen-agent/qwen_server/server_config.example.json qwen-agent/qwen_server/server_config.json
```

`server_config.json` 会被 Git 忽略。

## 配置

重要环境变量：

- `SILICONFLOW_API_KEY`：Qwen-Agent 使用的模型 API key。
- `QWEN_AGENT_MODEL` / `QWEN_AGENT_MODEL_TYPE` / `QWEN_AGENT_MODEL_SERVER`：Qwen-Agent 使用的模型后端，`.env.example` 中提供了示例值。
- `BOCHA_API_KEY`：网页搜索 API key。
- `LIGHTRAG_BASE_URL`：LightRAG 服务地址，默认 `http://localhost:19621`。
- `LIGHTRAG_API_KEY`：可选的 LightRAG API key。
- `LIGHTRAG_PROJECT_PATH`：本地 LightRAG 项目路径，默认 `../lightrag`。
- `LIGHTRAG_MCP_SERVER_PATH`：`lightrag_mcp_server.py` 的路径。
- `LLM_BINDING_HOST` / `LLM_BINDING_API_KEY`：LightRAG 使用的大语言模型后端。
- `EMBEDDING_BINDING_HOST` / `EMBEDDING_BINDING_API_KEY`：LightRAG 使用的向量模型后端。
- `VISION_BASE_URL` / `VISION_API_KEY`：可选的多模态模型后端。

## 运行

先启动 LightRAG v2：

```bash
cd lightrag
lightrag-server-v2
```

然后在另一个终端中启动 Qwen-Agent 入口：

```bash
cd qwen-agent
python main.py
```


## 许可证

包含的上游代码仍使用其原始许可证。见 `LICENSES/Qwen-Agent-LICENSE`、`LICENSES/LightRAG-LICENSE` 和 `LICENSES/NOTICE.md`。
