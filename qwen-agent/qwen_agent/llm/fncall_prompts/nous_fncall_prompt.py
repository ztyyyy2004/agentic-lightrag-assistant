# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import json
import os
import re
from typing import List, Literal, Union

import json5

from qwen_agent.llm.fncall_prompts.base_fncall_prompt import BaseFnCallPrompt
from qwen_agent.llm.schema import ASSISTANT, FUNCTION, SYSTEM, USER, ContentItem, FunctionCall, Message
from qwen_agent.log import logger


class NousFnCallPrompt(BaseFnCallPrompt):

    def preprocess_fncall_messages(self,
                                   messages: List[Message],
                                   functions: List[dict],
                                   lang: Literal['en', 'zh'],
                                   parallel_function_calls: bool = True,
                                   function_choice: Union[Literal['auto'], str] = 'auto',
                                   **kwargs) -> List[Message]:
        del lang  # ignored
        del parallel_function_calls  # ignored
        if function_choice != 'auto':
            raise NotImplementedError

        ori_messages = messages

        # Change function_call responses to plaintext responses:
        messages = []
        for msg in copy.deepcopy(ori_messages):
            role, content, reasoning_content = msg.role, msg.content, msg.reasoning_content
            if role in (SYSTEM, USER):
                messages.append(msg)
            elif role == ASSISTANT:
                content = (content or [])
                fn_call = msg.function_call
                if fn_call:
                    if (not SPECIAL_CODE_MODE) or (CODE_TOOL_PATTERN not in fn_call.name):
                        arguments = fn_call.arguments
                        try:
                            arguments = json5.loads(arguments)
                        except Exception:
                            try:
                                arguments, _ = json.JSONDecoder().raw_decode(arguments.strip())
                            except Exception:
                                logger.debug('Cannot parse fn_call arguments for preprocess, using raw string')
                        fc = {'name': fn_call.name, 'arguments': arguments}
                        fc = json.dumps(fc, ensure_ascii=False)
                        fc = f'<tool_call>\n{fc}\n</tool_call>'
                    else:
                        para = json5.loads(fn_call.arguments)
                        code = para['code']
                        para['code'] = ''
                        fc = {'name': fn_call.name, 'arguments': para}
                        fc = json.dumps(fc, ensure_ascii=False)
                        fc = f'<tool_call>\n{fc}\n<code>\n{code}\n</code>\n</tool_call>'

                    content.append(ContentItem(text=fc))
                if messages and messages[-1].role == ASSISTANT:
                    if messages[-1].content and messages[-1].content[-1].text and (
                            not messages[-1].content[-1].text.endswith('\n')):
                        messages[-1].content.append(ContentItem(text='\n'))
                    messages[-1].content.extend(content)
                else:
                    # TODO: Assuming there will only be one continuous reasoning_content here
                    messages.append(Message(role=role, content=content, reasoning_content=reasoning_content))
            elif role == FUNCTION:
                assert isinstance(content, list)
                content = [ContentItem(text='<tool_response>\n')] + content + [ContentItem(text='\n</tool_response>')]
                if messages[-1].role == USER:
                    messages[-1].content.append(ContentItem(text='\n'))
                    messages[-1].content.extend(content)
                else:
                    messages.append(Message(role=USER, content=content))
            else:
                raise TypeError

        tool_descs = [{'type': 'function', 'function': f} for f in functions]
        tool_names = [function.get('name_for_model', function.get('name', '')) for function in functions]
        tool_descs = '\n'.join([json.dumps(f, ensure_ascii=False) for f in tool_descs])
        if SPECIAL_CODE_MODE and any([CODE_TOOL_PATTERN in x for x in tool_names]):
            tool_system = FN_CALL_TEMPLATE_WITH_CI.format(tool_descs=tool_descs)
        else:
            tool_system = FN_CALL_TEMPLATE.format(tool_descs=tool_descs)
        if messages and messages[0].role == SYSTEM:
            messages[0].content.append(ContentItem(text='\n\n' + tool_system))
        else:
            messages = [Message(role=SYSTEM, content=[ContentItem(text=tool_system)])] + messages
        return messages
    
    def postprocess_fncall_messages(
        self,
        messages: List[Message],
        parallel_function_calls: bool = True,
        function_choice: Union[Literal['auto'], str] = 'auto',
        thought_in_content: bool = False,
    ) -> List[Message]:
        if function_choice != 'auto':
            raise NotImplementedError
        # Convert plaintext responses to function_call responses:
        new_messages = []
        tool_id = 1
        for msg in messages:
            role, content, reasoning_content, extra = msg.role, msg.content, msg.reasoning_content, msg.extra
            extra = extra or {}
            assert isinstance(content, list)

            if role in (SYSTEM, USER):
                new_messages.append(
                    Message(role=role, content=content, reasoning_content=reasoning_content, extra=extra))
                continue

            # Reasoning content is placed in a separate message
            if reasoning_content:
                new_messages.append(Message(role=role, content='', reasoning_content=reasoning_content, extra=extra))

            new_content = []
            for item in content:
                item_type, item_text = item.get_type_and_value()

                if item_type != 'text':  # multimodal
                    new_content.append(item)
                    continue

                # Normalize Kimi-style tool calls into <tool_call> format before further parsing
                item_text = _normalize_kimi_tool_calls(item_text)

                # Do not parse <tool_call> in thought!!!
                if '<think>' in item_text:
                    _think_pos = item_text.find('<think>')
                    _tc_pos = item_text.find('<tool_call>')
                    # Only treat as thought_in_content if <think> appears before any <tool_call>.
                    # If <think> appears after <tool_call>, it is model-generated garbage and
                    # should not suppress tool-call parsing.
                    if _tc_pos < 0 or _think_pos < _tc_pos:
                        thought_in_content = True
                if thought_in_content:
                    if '</think>' not in item_text:
                        new_content.append(ContentItem(text=item_text))
                        continue
                    _item_text = item_text.split('</think>')
                    # assert len(_item_text) == 2
                    new_content.append(ContentItem(text='</think>'.join(_item_text[:-1]) + '</think>'))
                    item_text = _item_text[-1]

                i = item_text.find('<tool_call>')
                # If no function call:
                if i < 0:
                    show_text = item_text
                    if show_text:
                        new_content.append(ContentItem(text=show_text))
                    continue

                # split tool-call to separate assistant msg
                tool_call_list = item_text.split('<tool_call>')
                pre_thought = tool_call_list[0]
                if pre_thought.strip():
                    new_content.append(ContentItem(text=pre_thought))
                for txt in tool_call_list[1:]:
                    if not txt.strip():
                        continue

                    if '</tool_call>' not in txt:
                        # incomplete </tool_call>: This is to better represent incomplete tool calls in streaming output
                        # GLM may stop at its own EOS token (e.g. <|end_of_box|>) without emitting </tool_call>.
                        # Try JSON parsing first so we get clean, fully-structured arguments.
                        fn_name, fn_args = '', ''
                        _fn = None
                        try:
                            _fn = json5.loads(txt.strip())
                        except Exception:
                            try:
                                _fn, _ = json.JSONDecoder().raw_decode(txt.strip())
                            except Exception:
                                pass
                        if isinstance(_fn, dict) and 'name' in _fn and 'arguments' in _fn:
                            fn_name = _fn['name']
                            args = _fn['arguments']
                            if isinstance(args, str):
                                try:
                                    args_parsed, _ = json.JSONDecoder().raw_decode(args.strip())
                                    if isinstance(args_parsed, dict):
                                        args = args_parsed
                                except Exception:
                                    pass
                            fn_args = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else (args or '')
                        else:
                            # Fallback: text extraction
                            fn_name, fn_args = extract_fn(txt)
                            # Strip GLM special tokens; also handle the case where [:-1] removed the trailing '>'
                            fn_args = fn_args.replace('<|begin_of_box|>', '').replace('<|begin_of_box|', '') \
                                             .replace('<|end_of_box|>', '').replace('<|end_of_box|', '')
                            # Try to clean up further (remove outer closing brace included by extract_fn)
                            if fn_args:
                                try:
                                    args_parsed, _ = json.JSONDecoder().raw_decode(fn_args.strip())
                                    if isinstance(args_parsed, dict):
                                        fn_args = json.dumps(args_parsed, ensure_ascii=False)
                                except Exception:
                                    pass
                        if fn_name:  # need to call function
                            if new_content:
                                new_messages.append(Message(
                                    role=role,
                                    content=new_content,
                                    extra=extra,
                                ))  # split thought and function call
                                new_content = []
                            # TODO: process incomplete tool-call messages
                            _extra = copy.deepcopy(extra) if extra else {'function_id': ''}
                            _extra['function_id'] = str(tool_id)
                            tool_id += 1
                            new_messages.append(
                                Message(
                                    role=ASSISTANT,
                                    content=[],
                                    function_call=FunctionCall(
                                        name=fn_name,
                                        arguments=fn_args,
                                    ),
                                    extra=_extra,
                                ))
                        continue

                    one_tool_call_txt = txt.split('</tool_call>')

                    # The complete tool-call response
                    if new_content:
                        new_messages.append(Message(
                            role=role,
                            content=new_content,
                            extra=extra,
                        ))  # split thought and function call
                        new_content = []
                    fn = None
                    if SPECIAL_CODE_MODE and '<code>' in one_tool_call_txt[0] and '</code>' in one_tool_call_txt[0]:
                        _snips = one_tool_call_txt[0].split('<code>')
                        for i, _s in enumerate(_snips):
                            if i == 0:
                                fn = json5.loads(_s)
                            else:
                                # TODO: support more flexible params
                                code = _s.replace('</code>', '')
                                fn['arguments']['code'] = code
                    else:
                        try:
                            fn = json5.loads(one_tool_call_txt[0].strip())
                        except Exception:
                            # json5 failed (e.g. model appended garbage after closing '}');
                            # try raw_decode which stops at the first valid JSON value.
                            try:
                                fn, _ = json.JSONDecoder().raw_decode(one_tool_call_txt[0].strip())
                            except Exception:
                                # Fallback: text extraction (common during streaming when JSON
                                # is still partial or uses unescaped string format).
                                logger.debug('Cannot parse tool-call JSON, falling back to text extraction')
                                fn_name, fn_args = extract_fn(one_tool_call_txt[0].strip())
                                # Strip GLM special tokens from extracted args;
                                # also handle the truncated form (without trailing '>') left by extract_fn's [:-1]
                                fn_args = fn_args.replace('<|begin_of_box|>', '').replace('<|begin_of_box|', '') \
                                                 .replace('<|end_of_box|>', '').replace('<|end_of_box|', '')
                                _extra = copy.deepcopy(extra) if extra else {'function_id': ''}
                                _extra['function_id'] = str(tool_id)
                                tool_id += 1
                                new_messages.append(
                                    Message(
                                        role=ASSISTANT,
                                        content=[],
                                        function_call=FunctionCall(
                                            name=fn_name,
                                            arguments=fn_args,
                                        ),
                                        extra=_extra,
                                    ))
                    if isinstance(fn, dict) and 'name' in fn and 'arguments' in fn:
                        # Normalize arguments: if the model double-encoded them as a JSON
                        # string instead of an object, unwrap one level.
                        args = fn['arguments']
                        if isinstance(args, str):
                            try:
                                args_parsed, _ = json.JSONDecoder().raw_decode(args.strip())
                                if isinstance(args_parsed, dict):
                                    fn['arguments'] = args_parsed
                            except Exception:
                                pass
                        _extra = copy.deepcopy(extra) if extra else {}
                        _extra['function_id'] = str(tool_id)
                        tool_id += 1
                        new_messages.append(
                            Message(
                                role=ASSISTANT,
                                content=[],
                                function_call=FunctionCall(
                                    name=fn['name'],
                                    arguments=json.dumps(fn['arguments'], ensure_ascii=False),
                                ),
                                extra=_extra,
                            ))
                    # Expected not to output extra tails
                    # if one_tool_call_txt[1].strip():
                    #     new_content.append(ContentItem(text=one_tool_call_txt[1]))

            if new_content:
                new_messages.append(Message(role=role, content=new_content, extra=extra))
        return new_messages


def _normalize_kimi_tool_calls(text: str) -> str:
    """Convert Kimi-K2.5 style tool call tokens into standard <tool_call> format.

    Kimi format:
        <|tool_calls_section_begin|>
        <|tool_call_begin|>functions.tool_name:id<|tool_call_argument_begin|>{"arg": "val"}<|tool_call_end|>
        <|tool_calls_section_end|>
    """
    if '<|tool_calls_section_begin|>' not in text and '<|tool_call_begin|>' not in text:
        return text

    # Extract text before the tool calls section
    parts = text.split('<|tool_calls_section_begin|>', 1)
    prefix = parts[0]
    rest = parts[1] if len(parts) > 1 else text

    # Remove the section end marker
    rest = rest.replace('<|tool_calls_section_end|>', '')

    # Parse individual tool calls
    converted = []
    for m in re.finditer(
        r'<\|tool_call_begin\|>'
        r'(?:functions\.)?([^:<|\s]+)'   # function name (strip "functions." prefix)
        r'(?::\d+)?'                      # optional :id suffix
        r'<\|tool_call_argument_begin\|>'
        r'(.*?)'                          # arguments JSON
        r'<\|tool_call_end\|>',
        rest,
        flags=re.DOTALL,
    ):
        fn_name = m.group(1)
        fn_args = m.group(2).strip()
        try:
            args_obj = json.loads(fn_args)
        except Exception:
            args_obj = fn_args
        fc = json.dumps({'name': fn_name, 'arguments': args_obj}, ensure_ascii=False)
        converted.append(f'<tool_call>\n{fc}\n</tool_call>')

    if converted:
        return prefix + '\n'.join(converted)

    # Incomplete / streaming: tool_call_begin present but no tool_call_end yet
    m = re.search(
        r'<\|tool_call_begin\|>'
        r'(?:functions\.)?([^:<|\s]+)'
        r'(?::\d+)?'
        r'<\|tool_call_argument_begin\|>'
        r'(.*)',
        rest,
        flags=re.DOTALL,
    )
    if m:
        fn_name = m.group(1)
        fn_args = m.group(2).strip()
        if fn_args:
            fc = json.dumps({'name': fn_name, 'arguments': fn_args}, ensure_ascii=False)
            return prefix + f'<tool_call>\n{fc}'

    return text


FN_CALL_TEMPLATE = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_descs}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""

SPECIAL_CODE_MODE = os.getenv('SPECIAL_CODE_MODE', 'false').lower() == 'true'
CODE_TOOL_PATTERN = 'code_interpreter'
FN_CALL_TEMPLATE_WITH_CI = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_descs}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
For code parameters, use placeholders first, and then put the code within <code></code> XML tags, such as:
<tool_call>
{{"name": <function-name>, "arguments": {{"code": ""}}}}
<code>
Here is the code.
</code>
</tool_call>"""


# Mainly for removing incomplete special tokens when streaming the output
# This assumes that '<tool_call>\n{"name": "' is the special token for the NousFnCallPrompt
def remove_incomplete_special_tokens(text: str) -> str:
    if text in '<tool_call>\n{"name": "':
        text = ''
    return text


def extract_fn(text: str):
    fn_name, fn_args = '', ''
    fn_name_s = '"name": "'
    fn_name_e = '", "'
    fn_args_s = '"arguments": '
    i = text.find(fn_name_s)
    k = text.find(fn_args_s)
    if i > 0:
        _text = text[i + len(fn_name_s):]
        j = _text.find(fn_name_e)
        if j > -1:
            fn_name = _text[:j]
    if k > 0:
        fn_args = text[k + len(fn_args_s):]
    fn_args = fn_args.strip()
    if len(fn_args) > 2:
        fn_args = fn_args[:-1]
    else:
        fn_args = ''
    return fn_name, fn_args
