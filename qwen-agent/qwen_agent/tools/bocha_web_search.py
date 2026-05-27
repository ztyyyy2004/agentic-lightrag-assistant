"""Tool for searching the web using Bocha AI Search API."""
import os
from typing import Union

import requests

from qwen_agent.tools.base import BaseTool, register_tool

BOCHA_API_URL = 'https://api.bocha.cn/v1/web-search'


@register_tool('bocha_web_search')
class BochaWebSearch(BaseTool):
    description = '联网搜索工具。根据query搜索互联网网页信息，返回网页标题、链接和摘要。'
    parameters = {
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': '搜索关键词，例如"机器学习基本概念"',
            },
        },
        'required': ['query'],
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        params = self._verify_json_format_args(params)
        query = params['query']

        api_key = os.getenv('BOCHA_API_KEY', '')
        if not api_key:
            return '错误：未配置 BOCHA_API_KEY 环境变量。请在 .env 中设置。'

        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        }
        payload = {
            'query': query,
            'summary': True,
            'count': 8,
            'freshness': 'noLimit',
        }

        try:
            resp = requests.post(BOCHA_API_URL, json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as e:
            return f'搜索请求失败：{e}'

        data = resp.json()
        if data.get('code') != 200:
            return f'搜索接口返回错误：{data.get("msg") or data.get("message") or data}'

        return self._format_results(data.get('data', {}))

    @staticmethod
    def _format_results(data: dict) -> str:
        pages = data.get('webPages', {}).get('value', [])
        if not pages:
            return '未找到相关搜索结果。'

        parts = []
        for i, page in enumerate(pages, 1):
            title = page.get('name', '')
            url = page.get('url', '')
            snippet = page.get('snippet', '')
            summary = page.get('summary', '')
            site = page.get('siteName', '')
            date = page.get('datePublished', '')

            entry = f'[{i}] {title}'
            if site:
                entry += f'  ({site})'
            if date:
                entry += f'  [{date}]'
            entry += f'\n链接：{url}'
            if summary:
                entry += f'\n摘要：{summary}'
            elif snippet:
                entry += f'\n简介：{snippet}'
            parts.append(entry)

        return '\n\n'.join(parts)
