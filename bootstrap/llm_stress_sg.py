#!/usr/bin/env python3
import argparse
import base64
import collections
import concurrent.futures as cf
import contextlib
import copy
import csv
import dataclasses
import enum
import functools
import io
import json
import math
import multiprocessing
import os
import random
import signal
import statistics
import sys
import threading
import time
import traceback
import uuid
from abc import ABC
from contextvars import ContextVar
from datetime import datetime
from multiprocessing.managers import SyncManager
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Callable, Any, Generator, Union

import numpy as np
import pandas as pd
import requests


@functools.lru_cache(None)
def get_polaris_consumer_api():
    from polaris.api.consumer import create_consumer_by_config
    return create_consumer_by_config("")


def get_polaris_model_url():
    # suppress "create log file with errno:13" log spams due to not being able to create files at "/home/qspace/polaris/log/"
    from polaris.wrapper import polaris_set_log_dir
    polaris_set_log_dir(os.environ.get('POLARIS_LOG_DIR', 'logs'))

    from polaris.pkg.model.service import GetOneInstanceRequest
    from polaris.pkg.model.error import SDKError
    namespace = 'Production'
    service = 'taiji-openapi-qiwei-prod'
    request = GetOneInstanceRequest(namespace=namespace, service=service)
    try:
        response = get_polaris_consumer_api().get_one_instance_resp(request)
    except SDKError as e:
        raise Exception("Polaris SDK error %s" % repr(e))
    if response.is_service_data_expired():
        raise Exception(f"service {namespace}/{service} data is expired")
    instance = response[0]
    ip = instance.get_host()
    port = instance.get_port()
    url = f"http://{ip}:{port}/openapi/chat/completions"
    return url


class TestMode(enum.Enum):
    translate = enum.auto()
    bot = enum.auto()
    csig = enum.auto()
    mail_domain = enum.auto()
    group_keyword = enum.auto()
    aisearch = enum.auto()
    aisearch_dispatch = enum.auto()
    aigraph_memory = enum.auto()
    aigraph_work = enum.auto()
    aigraph_mixed = enum.auto()
    aigraph_query_collaboration = enum.auto()
    hutong = enum.auto()


class BackendType(enum.Enum):
    sglang = enum.auto()
    tencentcloud = enum.auto()
    hunyuan = enum.auto()
    taiji_openapi_r1 = enum.auto()
    dispatch = enum.auto()


class RandomizeMode(enum.Enum):
    none = enum.auto()
    random_prefix = enum.auto()
    shuffle_request = enum.auto()


class AiSearchMode(enum.Enum):
    aisearch_prompt_output_v1_all = enum.auto()
    v3_ai_search = enum.auto()
    v3_non_ai_search = enum.auto()
    r1_ai_search_32k = enum.auto()
    r1_ai_search_all = enum.auto()
    r1_non_ai_search_32k = enum.auto()
    r1_non_ai_search_all = enum.auto()


@dataclasses.dataclass
class CliArgs:
    test_mode: TestMode = TestMode.bot
    backend_type: BackendType = BackendType.sglang
    randomize_mode: RandomizeMode = RandomizeMode.none
    test_duration: float = 6 * 60
    co_num_list: List[int] = dataclasses.field(default_factory=list)
    qpm_list: Optional[List[float]] = None
    co_per_worker: int = 100
    result_csv_path: Path = Path(__file__).with_suffix('.csv')

    hunyuan_override_authorization: Optional[str] = None
    hunyuan_override_wsid: Optional[str] = None
    hunyuan_override_model: Optional[str] = None

    aisearch_mode: Optional[AiSearchMode] = None
    thinking_override: Optional[bool] = None

    # used when backend_type is sglang
    model: str = 'deepseek-r1'
    api_url: str = 'http://29.68.137.147:30000'


class ResponseType(enum.Enum):
    sse = enum.auto()


cli_args = CliArgs()


@dataclasses.dataclass(frozen=True)
class WorkerContextVariables:
    id: int
    start_time: float
    req_idx: int


# can only be inited in worker processes, or multiprocess child-creation will cry
wcv: Optional[ContextVar[WorkerContextVariables]] = None


def worker_log(s: str):
    dstr = str(datetime.now().strftime('%H:%M:%S.%f')[:-3])
    try:
        data = wcv.get()
        prefix = '    [{}, w{:<2}, T+{:.1f}s, r{}]'.format(dstr, data.id, time.time() - data.start_time, data.req_idx)
    except (LookupError, AttributeError):
        print('    [{}] {}'.format(dstr, s))
        raise LookupError('wcv not available')
    else:
        print(prefix, s)


def make_items_log_str(items: dict, *, sep: str = ', ') -> str:
    return sep.join([
        f"{k}: {v}"
        for k, v in items.items()
    ])


def check_env_switch(key: str) -> bool:
    return os.getenv(key, '').lower() in ['1', 'true']


def post_tencentcloud(req_json: dict) -> Tuple[dict, str, requests.Response, ResponseType]:
    def GetSecretkeyAndID():
        encoed_string1 = "QUtJRHdrTGx5enBvZEZmdTB1V1A2Wm9wZERhamhSeUhOQUU4"
        decoded_bytes = base64.b64decode(encoed_string1.encode('utf-8'))
        decoded_string1 = decoded_bytes.decode('utf-8')
        encoed_string2 = "blJ4S1hZTzJWbnVvV0NSVkxDNHJXOXBJYWVWam5nT3U="
        decoded_bytes = base64.b64decode(encoed_string2.encode('utf-8'))
        decoded_string2 = decoded_bytes.decode('utf-8')
        return decoded_string1, decoded_string2

    class NonStreamResponse(object):
        def __init__(self):
            self.response = ""

        def _deserialize(self, obj):
            self.response = json.dumps(obj)

    from tencentcloud.common import credential
    from tencentcloud.common.profile.http_profile import HttpProfile
    from tencentcloud.common.profile.client_profile import ClientProfile
    from tencentcloud.common.common_client import CommonClient

    key, secid = GetSecretkeyAndID()
    cred = credential.Credential(key, secid)
    httpProfile = HttpProfile()
    httpProfile.endpoint = "lkeap.internal.tencentcloudapi.com"
    httpProfile.reqTimeout = 400000  # 流式接口可能耗时较长
    clientProfile = ClientProfile()
    clientProfile.httpProfile = httpProfile
    common_client = CommonClient("lkeap", "2024-05-22", cred, "ap-guangzhou", profile=clientProfile)

    req_json = copy.deepcopy(req_json)
    req_json['model'] = 'deepseek-r1'
    req_json.pop('max_prompt_tokens', None)
    req_json.pop('max_completion_tokens', None)
    req_json.pop('stream_options', None)
    req_json.pop('top_p', None)

    def fix_req(req, str_fixer):
        if isinstance(req, list):
            return [fix_req(v, str_fixer) for v in req]
        if isinstance(req, dict):
            return {str_fixer(k): fix_req(v, str_fixer) for k, v in req.items()}
        return req

    req_json = fix_req(req_json, str.capitalize)
    try:
        resp = common_client._call_and_deserialize("ChatCompletions", req_json, NonStreamResponse)
    except Exception:
        worker_log(f'tencentcloud request error, req {req_json}')
        raise
    if isinstance(resp, NonStreamResponse):
        raise TypeError(type(resp))

    class FakeResponse:
        def iter_lines(self):
            def camel_to_snake(camel_str):
                result = [camel_str[0].lower()]
                for char in camel_str[1:]:
                    if char.isupper():
                        result.append('_')
                        result.append(char.lower())
                    else:
                        result.append(char)
                return ''.join(result)

            for line_obj in resp:
                if line_obj['data'] == '[DONE]':
                    yield 'data: [DONE]'.encode('utf8')
                    break
                try:
                    org_obj = json.loads(line_obj['data'])
                    s = json.dumps(fix_req(org_obj, camel_to_snake))
                except ValueError:
                    worker_log(f'bad line {line_obj!r}')
                    raise
                yield ('data: ' + s).encode('utf8')

    # noinspection PyTypeChecker
    return req_json, httpProfile.endpoint, FakeResponse(), ResponseType.sse


def get_dispatch_resource_name(app_name: str, resource_type: str, utf8cnt: int) -> str:
    import wwaidispatchsvr_caller

    req = wwaidispatchsvr_caller.DispatchReq(
        app_name=app_name.encode('utf8'),
        resource_type=resource_type.encode('utf8'),
    )
    rsp = wwaidispatchsvr_caller.DispatchRsp()

    if resource_type == "ds_v3":  # v3
        req.tag_list.append(b'online')
    elif resource_type == 'ds':  # r1
        querycnt = (utf8cnt * 5) // 7 + 2 * 1024
        if querycnt > 32 * 1024:
            req.tag_list.append(b'64k')
        else:
            req.tag_list.append(b'32k')
    else:
        raise ValueError(resource_type)

    count = 0
    while True:
        ret = wwaidispatchsvr_caller.dispatch(req, rsp)
        if ret == 0:
            break
        count += 1
        worker_log(f"dispatch exception, ret: {ret}")
        if count == 5:
            raise Exception(f"dispatch exception, ret: {ret}")
    return rsp.resource_name.decode("utf-8")


def dispatch_logic(req_json: dict, headers: Dict[str, str]) -> str:
    req_json['query_id'] = 'llm_stress_{}'.format(uuid.uuid4())

    if '__is_ai_search' in req_json:
        app_name: str = random.choices(
            ['SmartSummary', 'AISearch'],  # 选项
            weights=[2, 1],  # 权重，2:1
            k=1  # 抽取 1 个
        )[0]
    else:
        app_name = 'AIEmail'  # 压非搜索总结，全部当做 AIMail

    resource_type = req_json['__tag']  # ds_v3, ds

    resource_name2model_name = {
        'TaiJiCQ8': 'DeepSeek-R1-0528-QiWei-CQ8',
        'TaiJiCQ8_64': 'DeepSeek-R1-QiWei-CQ8-64k',
        'TaiJiV3': 'DeepSeek-V3-QiWei-CQ8',
        'TaiJiV3_IMUnion': 'DeepSeek-V3-QiWei-CQ8-WWWX',
        'TaiJiAPI32': 'DeepSeek-R1-Online',
        'TaiJiAPI64': 'DeepSeek-R1-Online-64K'
    }
    dispatch_resource_name = get_dispatch_resource_name(app_name, resource_type, req_json["__utf8cnt"])

    if dispatch_resource_name in ['TaiJiCQ8', 'TaiJiCQ8_64', 'TaiJiV3', 'TaiJiV3_IMUnion']:
        req_json['compatible_with_openai'] = True
        headers['Authorization'] = 'Bearer 7auGXNATFSKl7dF'
        headers['Wsid'] = '10656'
        api_url_full = 'http://stream-server-online-sbs-10656.turbotke.production.polaris:81/openapi/chat/completions'

        req_json["max_completion_tokens"] = 32 * 1024
        req_json["stream_options"] = {"include_usage": True}
        req_json["repetition_penalty"] = '1'
        if dispatch_resource_name == 'TaiJiCQ8_64':
            req_json["max_completion_tokens"] = 64 * 1024

    elif dispatch_resource_name in ['TaiJiAPI32', 'TaiJiAPI64']:
        headers['Authorization'] = "f91c8688-b0e3-4352-b1a6-60a17d48610b"
        headers["Wsid"] = '11417'
        api_url_full = get_polaris_model_url()

        headers["max_tokens"] = str(32 * 1024)
        headers["presence_penalty"] = '1'
        if dispatch_resource_name == 'TaiJiAPI64':
            headers["max_tokens"] = str(64 * 1024)
    else:
        raise Exception(f"dispatch_resource_name invalid! {dispatch_resource_name}")
    req_json['model'] = resource_name2model_name[dispatch_resource_name]

    worker_log(f"Dispatch {app_name}:{resource_type} -> {dispatch_resource_name} -> {req_json['model']}")
    return api_url_full


def post_http_request(req_json: dict) -> Tuple[dict, str, requests.Response, ResponseType]:
    response_type = ResponseType.sse
    headers = {
        "Content-Type": "application/json",
    }
    if 'prompt' in req_json:
        api_url_full = cli_args.api_url.rstrip('/') + '/v1/completions'
        if cli_args.backend_type == BackendType.hunyuan:
            raise ValueError()
        if cli_args.randomize_mode == RandomizeMode.random_prefix:
            req_json['prompt'] = str(uuid.uuid4()) + '\n' + req_json['prompt']
    elif 'messages' in req_json:
        api_url_full = cli_args.api_url.rstrip('/') + '/v1/chat/completions'
        if cli_args.randomize_mode == RandomizeMode.random_prefix:
            for message in req_json['messages']:
                message['content'] = str(uuid.uuid4()) + '\n' + message['content']
        if cli_args.thinking_override is not None:
            req_json['thinking'] = cli_args.thinking_override
    else:
        raise KeyError(list(req_json.keys()))

    if cli_args.backend_type in [BackendType.hunyuan, BackendType.taiji_openapi_r1]:
        req_json = copy.deepcopy(req_json)
        req_json['query_id'] = 'llm_stress_{}'.format(uuid.uuid4())
        if cli_args.backend_type == BackendType.hunyuan:
            if not cli_args.hunyuan_override_model:
                raise ValueError(f'hunyuan_override_model is required for backend_type {cli_args.backend_type}')
            req_json['model'] = cli_args.hunyuan_override_model
        elif cli_args.backend_type == BackendType.taiji_openapi_r1:
            req_json['model'] = 'adt-prod-hmodenv9f6afd1bcc18_wzhWFjnzhK_84723-32k-steven'
        else:
            raise AssertionError()
        req_json['compatible_with_openai'] = True
        headers['Authorization'] = 'Bearer 7auGXNATFSKl7dF'
        headers['Wsid'] = '10656'

        if cli_args.hunyuan_override_authorization:
            headers['Authorization'] = cli_args.hunyuan_override_authorization
        if cli_args.hunyuan_override_model:
            req_json['model'] = str(cli_args.hunyuan_override_model)
        if cli_args.hunyuan_override_wsid:
            headers['Wsid'] = str(cli_args.hunyuan_override_wsid)
        # api_url_full = 'http://stream-server-online-openapi.turbotke.production.polaris:81/openapi/chat/completions'
        api_url_full = get_polaris_model_url()  # this supports req.thinking
        if cli_args.backend_type == BackendType.taiji_openapi_r1:
            headers['Authorization'] = "f91c8688-b0e3-4352-b1a6-60a17d48610b"
            headers["Wsid"] = '11417'

    if cli_args.backend_type == BackendType.dispatch:
        req_json = copy.deepcopy(req_json)
        api_url_full = dispatch_logic(req_json, headers)

    if cli_args.backend_type == BackendType.tencentcloud:
        return post_tencentcloud(req_json)
    #
    # worker_log(f"url {api_url_full}")
    # print(f"{req_json}")
    # print(f"{headers}")
    response = requests.post(api_url_full, headers=headers, json=req_json, stream=True)

    try:
        response.raise_for_status()
    except Exception:
        worker_log(f'post error, url {api_url_full}, req_json{req_json}\n')
        raise
    return req_json, api_url_full, response, response_type


@dataclasses.dataclass
class ModelResult:
    full: str = ''
    reasoning: str = ''
    non_reasoning: str = ''


@dataclasses.dataclass
class StreamingResponse:
    all_lines: bytes = b''
    result: ModelResult = dataclasses.field(default_factory=ModelResult)
    text_first_token_time: float = 0.0
    non_think_first_token_time: float = 0.0
    usage: Optional[dict] = None
    has_bad_chunk: bool = False


def get_streaming_response_impl(data_str_gen: Generator[str, Any, Any], stop_flag: threading.Event):
    # NOTE: s_rsp.all_lines is not set
    s_rsp = StreamingResponse()

    has_text_reasoning = False
    is_think_done = False
    result_full: List[str] = []
    result_reasoning: List[str] = []
    result_non_reasoning: List[str] = []

    for data_str in data_str_gen:
        if stop_flag.is_set():
            break
        if data_str == '':
            continue
        try:
            data_chunk = json.loads(data_str)
            # print(data_chunk)


        except json.JSONDecodeError as e:
            worker_log(f"Failed to decode JSON: {e}")
            continue

        try:
            text = data_chunk["choices"][0]['delta'].get('content', None)
            text_reasoning = data_chunk["choices"][0]['delta'].get('reasoning_content', None)
            if data_chunk["choices"][0].get('finish_reason') not in [None, 'stop', 'length']:
                s_rsp.has_bad_chunk = True
                worker_log(f'BAD data_chunk <finish_reason>: {data_chunk}')
                continue
        except (KeyError, IndexError, AttributeError) as e:
            if 'usage' not in data_chunk:
                worker_log(f'BAD data_chunk: {e} {data_chunk}')
                s_rsp.has_bad_chunk = True
            text = None
            text_reasoning = None
        any_text = text or text_reasoning
        if text_reasoning is not None:
            has_text_reasoning = True
        if any_text:
            if not isinstance(any_text, str):
                raise TypeError(type(any_text))
            if check_env_switch('LLM_STRESS_SHOW_STREAM_ANSWER'):
                print(text, end="", flush=True)
            if len(result_full) == 0 and len(any_text) != 0:
                s_rsp.text_first_token_time = time.time()
            result_full.append(any_text)

            # print(str(threading.current_thread().ident).ljust(20), text)
            if (text is not None and '</think>' in text) or (has_text_reasoning and text):
                is_think_done = True

            if is_think_done and text and s_rsp.non_think_first_token_time == 0.0:
                s_rsp.non_think_first_token_time = time.time()
        if text:
            result_non_reasoning.append(text)
        if text_reasoning:
            result_reasoning.append(text_reasoning)
        with contextlib.suppress(KeyError):
            s_rsp.usage = data_chunk['usage']

    if s_rsp.text_first_token_time == 0.0:
        s_rsp.text_first_token_time = time.time()
    s_rsp.result.full = ''.join(result_full)
    s_rsp.result.reasoning = ''.join(result_reasoning)
    s_rsp.result.non_reasoning = ''.join(result_non_reasoning)


    # print("\n\n\n")
    # print(f" >>> s_rsp.result.full: {s_rsp.result.full}")
    # print("\n\n\n")
    # print(f" >>> s_rsp.result.reasoning {s_rsp.result.reasoning}")
    # print("\n\n\n")
    # print(f" >>> s_rsp.result.non_reasoning {s_rsp.result.non_reasoning}")

    return s_rsp


def get_streaming_response(response: requests.Response, stop_flag: threading.Event) -> StreamingResponse:
    all_lines: List[bytes] = []

    def gen() -> Generator[str, Any, Any]:
        for line in response.iter_lines(chunk_size=4096):
            if stop_flag.is_set():
                break
            all_lines.append(line)
            decoded_line = line.decode("utf-8")
            if not decoded_line.startswith("data: "):
                continue
            data = decoded_line[6:]
            if data == "[DONE]":
                continue
            yield data

    s_rsp = get_streaming_response_impl(gen(), stop_flag)
    s_rsp.all_lines = b'\n'.join(all_lines)
    return s_rsp


@dataclasses.dataclass(frozen=True)
class CallStreamingResponse:
    result: ModelResult
    rsp_headers: dict
    rsp_body: bytes
    call_cost: float
    first_token_cost: float
    non_think_first_token_cost: float
    usage: Optional[dict]
    input_req: dict
    real_req: dict
    req_url: str
    has_bad_chunk: bool

    @classmethod
    def empty(cls, req_json: dict):
        return cls(ModelResult(), {}, b'', 0, 0, 0, {}, req_json, req_json, '', False)


def call_streaming(req_json: dict, stop_flag: threading.Event) -> CallStreamingResponse:
    call_start_time = time.time()

    real_req, req_url, rsp, response_type = post_http_request(req_json)
    r_rsp = get_streaming_response(rsp, stop_flag)
    call_end_time = time.time()
    return CallStreamingResponse(
        result=r_rsp.result,
        rsp_headers=dict(rsp.headers),
        rsp_body=r_rsp.all_lines,
        call_cost=call_end_time - call_start_time,
        first_token_cost=r_rsp.text_first_token_time - call_start_time,
        non_think_first_token_cost=r_rsp.non_think_first_token_time - call_start_time if r_rsp.non_think_first_token_time > 0 else 0,
        usage=r_rsp.usage,
        input_req=req_json,
        real_req=real_req,
        req_url=req_url,
        has_bad_chunk=r_rsp.has_bad_chunk,
    )


@functools.lru_cache(None)
def get_deepseek_r1_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained('./deepseek-r1-tokenizer/')


def get_tokens_num_from_text(text: str) -> int:
    tokenizer = get_deepseek_r1_tokenizer()
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    return len(token_ids)


class RequestReader:
    class PromptBuilder:
        pad_token_id: str = "<|padding|>"
        eos: str = "</s>"
        eor: str = "</s>"
        eod: str = "<unused2>"
        # sep: str = "<|extra_0|>"
        sep: str = "<|separator|>"
        system_prompt: str = "<unused5>"
        stop_words: List[str] = ["<unused2>"]

        use_head: bool = True
        head_prefix: str = ""
        history_prompt_prefix: str = ""
        history_answer_prefix: str = ""
        concat_sep_eos: bool = True
        prompt_prefix: str = ""
        prompt_postfix: str = ""
        prompt_add_sep: bool = True

        @classmethod
        def build_head(cls, head: str = "") -> str:
            if not cls.use_head:
                head = ""
            if head != "":
                head = " " + cls.head_prefix + head
                if cls.system_prompt is not None:
                    head += cls.system_prompt
            return head

        @classmethod
        def build_prompt(cls, head: str = "", prompt: str = "") -> str:
            if head != "":
                prompt = cls.build_head(head) + prompt + cls.prompt_postfix
            else:
                prompt = cls.prompt_prefix + prompt + cls.prompt_postfix
            if cls.prompt_add_sep:
                prompt += cls.sep
            return prompt

    @classmethod
    def prepare_translate_request(cls, prompt: str) -> dict:
        prompt = cls.PromptBuilder.build_prompt("", prompt)
        return {
            "model": cli_args.model,
            "prompt": prompt,
            "max_tokens": 4096,
            "temperature": 0,
            # "temperature": 0.7,
            # "top_p": 0.6,
            # "top_k": 20,
            # "repetition_penalty": 1.05,
            "stream": True,
            "stream_options": {"include_usage": True},
            # "stop": PromptBuilder.stop_words + [PromptBuilder.eos, '</s>', '<|endoftext|>', '<unused13>'],
            "stop_token_ids": [0, 1, 20],
            # "include_stop_str_in_output": True,
            # "skip_special_tokens": False,
        }

    @classmethod
    def generate_translate_requests(cls, rand_seed: int) -> List[dict]:
        total_prompt_list = []
        file_name = "/data/qspace/wwaihunyuanproxy/test_random_data_" + str(rand_seed) + ".txt"
        with open(file_name, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if len(line.strip()) != 0:
                    newline = "请将以下文本翻译成英语，注意只需要输出翻译后的结果，不要额外解释：\n" + line.strip() + "\n"
                    total_prompt_list.append(newline)
        return [cls.prepare_translate_request(prompt) for prompt in total_prompt_list]

    @classmethod
    @functools.lru_cache(None)
    def read_bot_requests(cls) -> List[dict]:
        prompt_len_list: List[int] = []

        reqs = []
        # [2025-01-22 11:16:23.672 pid:1703] ww_hunyuan_api_controller.py:851 _process 1737515775655352244394346 {xxx}
        with open('log_yl.log', 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if '"real_prompt":' in line:
                    try:
                        json_str = line.split(' ', 6)[6]
                    except IndexError:
                        print(repr(line))
                        raise
                    try:
                        data = json.loads(json_str)
                    except ValueError:
                        print(repr(json_str))
                        raise
                    try:
                        reqs.append({
                            "model": cli_args.model,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                            'max_prompt_tokens': 28 * 1024,
                            'max_completion_tokens': 4 * 1024,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "You are a helpful and harmless assistant. You should think step-by-step."
                                },
                                {
                                    "role": "user",
                                    "content": data['real_prompt'],
                                }
                            ],
                            "top_p": 0.949999988,
                            "temperature": 0.600000024,
                        })
                    # prompt_len_list.append(get_tokens_num_from_text(data['real_prompt']))
                    except KeyError:
                        print('data', repr(data))
                        raise
        return reqs

    @classmethod
    def generate_bot_requests(cls, rand_seed: int) -> List[dict]:
        reqs = [copy.deepcopy(req) for req in cls.read_bot_requests()]
        random.Random(rand_seed).shuffle(reqs)
        return reqs

    @classmethod
    @functools.lru_cache(None)
    def read_aisearch_requests(cls) -> List[dict]:
        def is_v3() -> bool:
            return cli_args.aisearch_mode.name.startswith('v3')

        def is_r1() -> bool:
            return cli_args.aisearch_mode.name.startswith('r1')

        def is_ai_search() -> bool:
            return '_ai_search_' in cli_args.aisearch_mode.name and '_non_ai_search_' not in cli_args.aisearch_mode.name

        print(f'AiSearch mode: {cli_args.aisearch_mode}, is_v3={is_v3()}, is_r1={is_r1()}, is_ai_search={is_ai_search()}')

        reqs = []
        if cli_args.aisearch_mode == AiSearchMode.aisearch_prompt_output_v1_all:

            with open("aisearch_prompt_output/aisearch_prompt_output.jsonl", "r", encoding="utf-8") as f:
                for line in f:
                    json_data = json.loads(line)
                    data = {
                        "model": json_data['model'],
                        "stream": True,
                        "messages": [
                            {"role": "system", "content": ""},
                            {"role": "user", "content": json_data['prompt']},
                        ],
                        "top_p": 0.6,
                        "temperature": 0.6,
                        "top_k": 20,
                        "thinking": True,  # use --thinking-override to adjust
                        "stream_options": {"include_usage": True},

                        "__tag": "ds_v3" if is_v3() else "ds",
                        "__utf8cnt": len(json_data['prompt']),
                        "chat_template_kwargs": {
                            "thinking": True
                        },
                        "require_reasonin": False
                    }
                    reqs.append(data)

        elif is_ai_search():
            # 压 V3 / R1 搜索总结
            with open("data/aisearch_prompt_output_v2.jsonl", "r", encoding="utf-8") as f:
                for line in f:
                    json_data = json.loads(line)

                    # app_name 为 SmartSummary 时，捞到的 prompt 其实都是 v3 的 prompt
                    # 不过这里 v3 和 r1 的 prompt 区别不大，可以混用
                    # app_name 为 AISearch 时，model 的取值就是真的了
                    is_v3 = json_data['model'] == 'v3' or json_data['app_name'] == 'SmartSummary'
                    is_r1 = json_data['model'] == 'r1' or json_data['app_name'] == 'SmartSummary'
                    if is_v3() and not is_v3:
                        continue
                    if is_r1() and not is_r1:
                        continue

                    prompt = json_data['prompt']
                    if cli_args.aisearch_mode == AiSearchMode.r1_ai_search_32k:
                        querycnt = (len(prompt) * 5) // 7 + 2 * 1024
                        if querycnt > 32 * 1024:  # 32k only
                            continue

                    data = {
                        "model": json_data['model'],
                        "stream": True,
                        "messages": [
                            {
                                "role": "system",
                                "content": ""
                            },
                            {
                                "role": "user",
                                "content": prompt,  ## result  注意
                            }
                        ],
                        "top_p": 0.6,
                        "temperature": 0.6,
                        "top_k": 20,
                        "thinking": is_r1(),

                        "__tag": "ds_v3" if is_v3() else "ds",
                        "__is_ai_search": True,
                        "__utf8cnt": len(prompt)
                    }
                    reqs.append(data)
        elif is_v3():
            # 压 V3 非搜索总结
            with open("data/erc_callid_data_v3_merged.json", "r", encoding="utf-8") as f:
                for item in json.load(f).values():
                    if not (item['model_type'] == '37'):  # keep r1 only
                        continue
                    data = {
                        "model": item['model'],
                        "stream": True,
                        "messages": item['prompt'],
                        "top_p": 0.6,
                        "temperature": 0.6,
                        "top_k": 20,
                        "thinking": False,

                        "__tag": "ds_v3",
                        "__utf8cnt": len(item['prompt'][1]['content'])
                    }
                    reqs.append(data)
        elif is_r1():
            # 压 R1 非搜索总结
            with open("data/callid_data_0814_merged.json", "r", encoding="utf-8") as f:
                for item in json.load(f).values():
                    if not (item['model_type'] == '31'):  # keep r1 only
                        continue

                    prompt_str = item['prompt'][1]['content']
                    if cli_args.aisearch_mode == AiSearchMode.r1_non_ai_search_32k:
                        querycnt = (len(prompt_str) * 5) // 7 + 2 * 1024
                        if querycnt > 32 * 1024:  # 32k only
                            continue

                    data = {
                        "model": item['model'],
                        "stream": True,
                        "messages": item['prompt'],
                        "top_p": 0.6,
                        "temperature": 0.6,
                        "top_k": 20,
                        "thinking": True,

                        "__tag": "ds",
                        "__utf8cnt": len(prompt_str)
                    }
                    reqs.append(data)
        else:
            raise ValueError(cli_args.aisearch_mode)
        print('reqs len', len(reqs))
        return reqs

    @classmethod
    def generate_aisearch_requests(cls, rand_seed: int) -> List[dict]:
        reqs = [copy.deepcopy(req) for req in cls.read_aisearch_requests()]
        random.Random(rand_seed).shuffle(reqs)
        return reqs

    @classmethod
    @functools.lru_cache(None)
    def __load_csig_input(cls) -> str:
        with open('data/qiwei_2w_1.json', 'r', encoding='utf8') as f:
            data = json.load(f)
        return data['message']

    @classmethod
    def generate_csig_requests(cls, rand_seed: int) -> List[dict]:
        # /v1/chat/completions
        reqs = []
        rnd = random.Random(rand_seed)
        for _ in range(1000):
            reqs.append({
                "model": cli_args.model,
                "messages": [
                    {
                        "role": "user",
                        "content": cls.__load_csig_input(),
                    }
                ],
                "stream": True,
                "stream_options": {"include_usage": True},

                # "temperature": 0.5,
                # "top_p": 0.9,
                # "max_tokens": 600,
                # "max_prompt_tokens": 128000,  # max input
                # "seed": 1234,

                "query_id": "test_" + str(uuid.UUID(int=rnd.getrandbits(128), version=4)).replace('-', '', -1),
                "temperature": 0.5,
                "top_p": 0.9,
                "top_k": 40,
                "max_tokens": 600,
                "repetition_penalty": 1,
                # "output_seq_len": 4096,
                "max_input_seq_len": 128000,
                # "stream": enable_stream,
                "random_seed": 1234,
            })
        return reqs

    @classmethod
    @functools.lru_cache(None)
    def read_mail_domain_requests(cls) -> List[dict]:
        reqs = []
        # [2025-01-22 11:16:23.672 pid:1703] ww_hunyuan_api_controller.py:851 _process 1737515775655352244394346 {xxx}
        with open('data/mail_domain_prompts.json', 'r', encoding='utf-8', errors='ignore') as f:
            mail_domain_prompts: List[str] = json.load(f)
            for prompt in mail_domain_prompts:
                reqs.append({
                    "model": cli_args.model,
                    "query_id": "test_query_id_" + str(uuid.uuid4()),
                    "messages": [
                        {
                            "role": "system",
                            "content": ""
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    "temperature": 0.9,
                    "top_p": 0.95,
                    "top_k": 40,
                    "repetition_penalty": 1,
                    "output_seq_len": 32768,
                    "max_input_seq_len": 32768,
                    "stream": True,
                    "compatible_with_openai": True
                })
        return reqs

    @classmethod
    def generate_mail_domain_requests(cls, rand_seed: int) -> List[dict]:
        reqs = [copy.deepcopy(req) for req in cls.read_mail_domain_requests()]
        random.Random(rand_seed).shuffle(reqs)
        return reqs

    @classmethod
    @functools.lru_cache(None)
    def read_group_keyword_requests(cls) -> List[dict]:
        reqs = []
        with open('data/mbtd_out_p0521_d0527_qwen3_4b_8k_all.prompt.jsonl', 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                reqs.append({
                    'model': cli_args.model,
                    'query_id': 'test_query_id_' + str(uuid.uuid4()),
                    'messages': [
                        {
                            'role': 'system',
                            'content': ''
                        },
                        {
                            'role': 'user',
                            'content': data['llm_prompt'],
                        }
                    ],
                    'temperature': 0.7,
                    'output_seq_len': 16384,
                    'stream': True,
                    'compatible_with_openai': True
                })
        return reqs

    @classmethod
    def generate_group_keyword_requests(cls, rand_seed: int) -> List[dict]:
        reqs = [copy.deepcopy(req) for req in cls.read_group_keyword_requests()]
        random.Random(rand_seed).shuffle(reqs)
        return reqs

    @classmethod
    @functools.lru_cache(None)
    def read_aigraph_requests(cls) -> List[Tuple[str, dict]]:
        with open('./mddls_20260210122237_0b8bc9.json') as f:
            all_data = json.load(f)

        phase_counter = collections.Counter()
        reqs: List[Tuple[str, dict]] = []
        for data in all_data:
            phase = data['phase']
            phase_counter[phase] += 1
            req = {
                "model": cli_args.model,
                "messages": [
                    {
                        "role": "system",
                        "content": data['sys_prompt'],
                    },

                    {
                        "role": "user",
                        "content": data['user_prompt'],
                    }
                ],
                "stream": True,
                "stream_options": {"include_usage": True},
                "query_id": "test_query_id_" + str(uuid.uuid4()),

                "top_p": 0.6,
                "temperature": 0.6,
                "top_k": 20,

                "thinking": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            reqs.append((phase, req))
        print(f'phase_counter: {phase_counter}')
        return reqs

    @classmethod
    def read_aigraph_requests_by_phase(cls, phase_predicate: Union[List[str], Callable[[str], bool]], thinking: bool) -> List[dict]:
        if isinstance(phase_predicate, list):
            old_phase_predicate = phase_predicate
            phase_predicate = lambda p: p in old_phase_predicate
        return [
            {
                **req,
                "thinking": thinking,
            }
            for phase, req in cls.read_aigraph_requests()
            if phase_predicate(phase)
        ]

    @classmethod
    def __generate_aigraph_mixed_requests(cls, rand_seed: int, memory: bool, work: bool) -> List[dict]:
        @dataclasses.dataclass(frozen=True)
        class Pool:
            name: str
            phases: List[str]
            thinking: bool
            weight: float
            requests: List[dict]

        def add_request(name: str, phases: List[str], thinking: bool, weight: float):
            reqs = cls.read_aigraph_requests_by_phase(phases, thinking=thinking)
            rnd.shuffle(reqs)
            pools[name] = Pool(name, phases, thinking, weight, reqs)

        rnd = random.Random(rand_seed)
        pools: Dict[str, Pool] = {}
        if memory:
            add_request('memory', ['memory_mining'], thinking=False, weight=25.8)
        if work:
            add_request('work_think', ['v2_connect_work', 'v2_identify_work', 'v2_merge_work', 'v2_refine_work', 'v2_update_work', 'v2_work_annotate'], thinking=True, weight=6.15)
            add_request('work_not_think', ['v2_classify_carrier', 'v2_middle_classify_carrier', 'v2_final_classify_carrier'], thinking=False, weight=5)

        empty_pool_names = [pool.name for pool in pools.values() if not pool.requests]
        if len(empty_pool_names) > 0:
            raise ValueError(f"Empty request pool(s): {empty_pool_names}")

        min_gen_requests = 1000

        idx: Dict[str, int] = {pool.name: 0 for pool in pools.values()}
        stats: Dict[str, int] = {pool.name: 0 for pool in pools.values()}
        total_weight = sum(pool.weight for pool in pools.values())

        mixed_requests: List[dict] = []
        capped_pool_name = None
        gen_done = False
        while not gen_done:
            r = rnd.random() * total_weight
            acc = 0.0
            for pool in pools.values():
                acc += pool.weight
                if r <= acc:
                    i = idx[pool.name] % len(pool.requests)
                    mixed_requests.append(pool.requests[i])
                    idx[pool.name] += 1
                    stats[pool.name] += 1
                    if len(mixed_requests) >= min_gen_requests and idx[pool.name] >= len(pool.requests):
                        if capped_pool_name is None:
                            capped_pool_name = pool.name
                        gen_done = True
                    break

        # ===== phase stats =====
        print("=== aigraph mixed request phase stats ===")
        for name, cnt in stats.items():
            pool = pools[name]
            print(f"{name:20s}: {cnt:4d}  ({cnt / len(mixed_requests):.2%}), weight={pool.weight:.2f}, size={len(pool.requests)}" + (' (capped)' if name == capped_pool_name else ''))

        return mixed_requests

    @classmethod
    def generate_aigraph_memory_requests(cls, rand_seed: int) -> List[dict]:
        return cls.__generate_aigraph_mixed_requests(rand_seed, memory=True, work=False)

    @classmethod
    def generate_aigraph_work_requests(cls, rand_seed: int) -> List[dict]:
        return cls.__generate_aigraph_mixed_requests(rand_seed, memory=False, work=True)

    @classmethod
    def generate_aigraph_mixed_requests(cls, rand_seed: int) -> List[dict]:
        return cls.__generate_aigraph_mixed_requests(rand_seed, memory=True, work=True)

    @classmethod
    @functools.lru_cache(None)
    def read_aigraph_query_collaboration_requests(cls) -> List[dict]:
        reqs = []
        with open('data/query_collaboration_qwen_prompts.jsonl', 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                reqs.append({
                    'messages': [
                        {
                            'role': 'system',
                            'content': data['sys_prompt']
                        },
                        {
                            'role': 'user',
                            'content': data['user_prompt'],
                        }
                    ],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "query_id": "test_query_id_" + str(uuid.uuid4()),

                    "top_p": 0.6,
                    "temperature": 0.6,
                    "top_k": 20,

                    'thinking': False,
                    '__kind': data['kind'],
                })
        return reqs

    @classmethod
    def generate_aigraph_query_collaboration_requests(cls, rand_seed: int) -> List[dict]:
        reqs = [copy.deepcopy(req) for req in cls.read_aigraph_query_collaboration_requests()]
        rnd = random.Random(rand_seed)
        rnd.shuffle(reqs)

        # memory:work == 1:1
        kind_counter = collections.defaultdict(int)
        for req in reqs:
            kind_counter[req['__kind']] += 1
        min_cnt = min(kind_counter['memory'], kind_counter['work'])
        memory_reqs = [req for req in reqs if req['__kind'] == 'memory'][:min_cnt]
        work_reqs = [req for req in reqs if req['__kind'] == 'memory'][:min_cnt]
        print(f'distribute: {dict(kind_counter)}; final memory_reqs: {len(memory_reqs)}, work_reqs: {len(work_reqs)}')

        reqs = memory_reqs + work_reqs
        rnd.shuffle(reqs)
        return reqs

    @classmethod
    @functools.lru_cache(None)
    def read_hutong_requests(cls) -> List[dict]:
        reqs = []
        with open('data/hutong_req.log', 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                think_index = line.find('prompt') + 6
                result = line[think_index:]
                new_tah_index = result.find('search_info')
                result = result[:new_tah_index]

                data: dict = {
                    "stream": True,
                    "messages": [
                        {
                            "role": "system",
                            "content": ""
                        },
                        {
                            "role": "user",
                            "content": result
                        }
                    ],
                    "top_p": 0.6,
                    "temperature": 0.6,
                    "top_k": 20,
                }
                if not cli_args.backend_type == BackendType.taiji_openapi_r1:
                    data["max_tokens"] = 32 * 1024
                    data["presence_penalty"] = 1
                else:
                    data["max_completion_tokens"] = 2 * 1024  # 32 * 1024
                    data["stream_options"] = {"include_usage": True}
                    data["repetition_penalty"] = 1

                reqs.append(data)
        return reqs

    @classmethod
    def generate_hutong_requests(cls, rand_seed: int) -> List[dict]:
        reqs = [copy.deepcopy(req) for req in cls.read_hutong_requests()]
        random.Random(rand_seed).shuffle(reqs)
        return reqs

    @classmethod
    def generate_requests(cls, test_mode: TestMode, rand_seed: int) -> List[dict]:
        if test_mode == TestMode.translate:
            return cls.generate_translate_requests(rand_seed)
        elif test_mode == TestMode.bot:
            return cls.generate_bot_requests(rand_seed)
        elif test_mode == TestMode.csig:
            return cls.generate_csig_requests(rand_seed)
        elif test_mode == TestMode.mail_domain:
            return cls.generate_mail_domain_requests(rand_seed)
        elif test_mode == TestMode.group_keyword:
            return cls.generate_group_keyword_requests(rand_seed)
        elif test_mode in [TestMode.aisearch, TestMode.aisearch_dispatch]:
            return cls.generate_aisearch_requests(rand_seed)
        elif test_mode == TestMode.aigraph_memory:
            return cls.generate_aigraph_memory_requests(rand_seed)
        elif test_mode == TestMode.aigraph_work:
            return cls.generate_aigraph_work_requests(rand_seed)
        elif test_mode == TestMode.aigraph_mixed:
            return cls.generate_aigraph_mixed_requests(rand_seed)
        elif test_mode == TestMode.aigraph_query_collaboration:
            return cls.generate_aigraph_query_collaboration_requests(rand_seed)
        elif test_mode == TestMode.hutong:
            return cls.generate_hutong_requests(rand_seed)
        else:
            raise ValueError(test_mode)


def write_sample_chats(test_mode: TestMode, co_num: int, idx: int, req: dict, real_req: dict, output: ModelResult, cost_info: dict):
    file_path = Path('sample_chats') / test_mode.name / f'co_{co_num}' / f'chat_{idx}.txt'
    file_path.parent.mkdir(exist_ok=True, parents=True)
    input_str = req.get('prompt')
    if input_str is None:
        input_str = '\n\n'.join('[[[ role: {} ]]]\n{}'.format(m['role'], m['content']) for m in req['messages'])
    with open(file_path, 'w', encoding='utf8') as f:
        f.write('============================ INPUT ============================\n\n')
        f.write(input_str)
        f.write('\n\n')
        f.write('============================ OUTPUT ============================\n\n')
        if output.reasoning:
            f.write('[[reasoning]]\n')
            f.write(output.reasoning)
            f.write('\n')
            f.write('[[non_reasoning]]\n')
            f.write(output.non_reasoning)
        else:
            f.write(output.full)
        f.write('\n')

    with open(file_path.with_suffix('.req.json'), 'w', encoding='utf8') as f:
        json.dump(real_req, f, ensure_ascii=False, indent=2)
    with open(file_path.with_suffix('.cost.json'), 'w', encoding='utf8') as f:
        json.dump(cost_info, f, ensure_ascii=False, indent=2)


@dataclasses.dataclass
class OneCoNumStats:
    all_submitted_num: int = 0
    all_finished_num: int = 0  # succ
    bad_request_num: int = 0  # bad
    total_cost_time: float = 0
    total_cost_time_list: List[float] = dataclasses.field(default_factory=list)
    cost_list: List[float] = dataclasses.field(default_factory=list)
    first_cost_list: List[float] = dataclasses.field(default_factory=list)
    non_think_first_cost_list: List[float] = dataclasses.field(default_factory=list)
    usage_sum: Dict[str, int] = dataclasses.field(default_factory=lambda: {'prompt_tokens': 0, 'total_tokens': 0, 'completion_tokens': 0})

    def add(self, other: 'OneCoNumStats'):
        self.all_submitted_num += other.all_submitted_num
        self.all_finished_num += other.all_finished_num
        self.bad_request_num += other.bad_request_num
        self.total_cost_time = max(self.total_cost_time, other.total_cost_time)  # XXX: not very accuracy, use total_cost_time_list
        self.total_cost_time_list.append(other.total_cost_time)
        self.cost_list.extend(other.cost_list)
        self.first_cost_list.extend(other.first_cost_list)
        self.non_think_first_cost_list.extend(other.non_think_first_cost_list)
        for k, v in other.usage_sum.items():
            self.usage_sum[k] += v


class WorkerStartupHelper:
    def __init__(self, worker_num: int, manager: SyncManager):
        self.worker_num = worker_num
        self.go_event = manager.Event()
        self.startup_counter = manager.Queue()

    def wait_until_all_ready_then_go(self):
        try:
            for _ in range(self.worker_num):
                self.startup_counter.get(timeout=60)
            print(f'  All {self.worker_num} worker threads are ready, go!')
        finally:
            self.go_event.set()

    def wait_for_go(self):
        self.startup_counter.put(None)
        self.go_event.wait()


class QpmLimiter:
    def __init__(self, qpm: float, manager: SyncManager):
        if qpm <= 0:
            raise ValueError("QPM must be positive")
        self.interval = 60.0 / qpm
        self.next_request = manager.Value('d', 0.0)
        self.lock = manager.Lock()

    def acquire(self, sleep_func: Callable[[float], Any], break_func: Callable[[], bool]) -> bool:
        while not break_func():
            now = time.time()
            acquired = False
            with self.lock:
                self_request_time = max(now, self.next_request.value)
                if self_request_time - now < 61.0:
                    self.next_request.value = self_request_time + self.interval
                    acquired = True

            if acquired:
                if now < self_request_time:
                    sleep_func(self_request_time - now)
                return True

            sleep_func(5 * random.random())

        return False


def worker_warmup():
    # pre-import all required modules
    if cli_args.backend_type == BackendType.tencentcloud:
        from tencentcloud.common import credential
    elif cli_args.backend_type == BackendType.taiji_openapi_r1:
        get_polaris_consumer_api()
    elif cli_args.backend_type == BackendType.dispatch:
        import wwaidispatchsvr_caller


class WorkerCoExecutor(ABC):
    def submit(self, fn: Callable, req_idx_: int, req_: dict) -> cf.Future: ...

    def shutdown(self, wait: bool, cancel_futures: bool): ...


class SimpleWorkerCoExecutor(WorkerCoExecutor):
    def __init__(self, worker_num: int):
        self.__pool = cf.ThreadPoolExecutor(max_workers=worker_num)

    def submit(self, fn, req_idx_: int, req_: dict) -> cf.Future:
        return self.__pool.submit(fn, req_idx_, req_)

    def shutdown(self, wait: bool, cancel_futures: bool):
        self.__pool.shutdown(wait=wait, cancel_futures=cancel_futures)


def run_one_co_num_worker_impl(worker_id: int, co_num: int, qpm_limiter: Optional[QpmLimiter], wsh: WorkerStartupHelper, startup_sleep: float, total_request_list: List[dict]) -> OneCoNumStats:
    print(f'  worker #{worker_id} start with co_num {co_num}, pid {os.getpid()}')
    st = OneCoNumStats()
    stop_flag = threading.Event()
    all_submitted_num_lock = threading.Lock()

    global wcv
    wcv = ContextVar(f'wcv-{worker_id}')

    def check_stop() -> bool:
        return stop_flag.is_set()

    worker_warmup()
    executor = SimpleWorkerCoExecutor(co_num)
    wsh.wait_for_go()

    if startup_sleep > 0:
        time.sleep(startup_sleep)
    if check_stop():
        return st
    if startup_sleep > 0:
        print(f'  worker #{worker_id} go after startup_sleep {startup_sleep:.1f}s')
    start_ts = time.time()

    def task_wrapper(req_idx_: int, req_: dict) -> Tuple[int, CallStreamingResponse]:
        if check_stop():
            return req_idx_, CallStreamingResponse.empty(req_)
        if qpm_limiter is not None:
            qpm_limiter.acquire(stop_flag.wait, check_stop)
        if check_stop():
            return req_idx_, CallStreamingResponse.empty(req_)
        with all_submitted_num_lock:
            st.all_submitted_num += 1

        wcv.set(WorkerContextVariables(id=worker_id, start_time=start_ts, req_idx=req_idx_))
        return req_idx_, call_streaming(req_, stop_flag)

    try:
        futures = [executor.submit(task_wrapper, req_idx, req) for req_idx, req in enumerate(total_request_list)]

        def future_gen():
            try:
                for done_fut in cf.as_completed(futures, timeout=cli_args.test_duration):
                    yield done_fut
            except cf.TimeoutError:
                pass

        for fidx, future in enumerate(future_gen()):
            try:
                future_result: Tuple[int, CallStreamingResponse] = future.result()
                future_req_idx, csr = future_result
            except Exception as e:
                print(f"worker {worker_id} future.result exception: {e} \n")
                traceback.print_exc()
                raise
            else:
                wcv.set(WorkerContextVariables(id=worker_id, start_time=start_ts, req_idx=future_req_idx))
            if check_stop():
                break

            is_bad = csr.has_bad_chunk
            if fidx < 300 and worker_id == 0:
                write_sample_chats(cli_args.test_mode, co_num, fidx, csr.input_req, csr.real_req, csr.result, {
                    'call_cost': csr.call_cost,
                    'first_token_cost': csr.first_token_cost,
                    'non_think_first_token_cost': csr.non_think_first_token_cost,
                    'usage': csr.usage,
                })
            if csr.usage is None or len(csr.result.full) == 0:
                worker_log('WARN: empty result, cost {:.2f}s, query_id {!r}, rsp header {!r}, body: {!r}, model_name: {}'.format(
                    csr.call_cost, csr.real_req.get('query_id'), csr.rsp_headers, csr.rsp_body, csr.real_req["model"]
                ))
                is_bad = True

            if is_bad:
                st.bad_request_num += 1
                continue

            # print(result)
            # print(cost,first_token_time)
            st.all_finished_num += 1
            st.cost_list.append(csr.call_cost)
            st.first_cost_list.append(csr.first_token_cost)
            st.non_think_first_cost_list.append(csr.non_think_first_token_cost)

            for usage_key in st.usage_sum.keys():
                st.usage_sum[usage_key] += (csr.usage or {}).get(usage_key, 0)
            worker_log('done, cost {:.2f}s, usage {}, query_id {}, url {}'.format(csr.call_cost, csr.usage, csr.real_req.get('query_id'), csr.req_url))
            elapsed = time.time() - start_ts
            if elapsed > cli_args.test_duration:
                break

        end = time.time()
        st.total_cost_time = end - start_ts
        return st
    finally:
        stop_flag.set()
        executor.shutdown(wait=False, cancel_futures=True)
        print(f'  worker #{worker_id} stopped, pid {os.getpid()}')


def split_co_num_for_workers(co_num: int) -> List[int]:
    worker_co_nums: List[int] = []
    worker_num = math.ceil(co_num / cli_args.co_per_worker)
    for i in range(worker_num):
        worker_co_nums.append(max(1, co_num // worker_num))

    remaining = co_num - sum(worker_co_nums)
    for i in range(remaining):
        worker_co_nums[i] += 1

    if sum(worker_co_nums) != co_num:
        raise AssertionError()
    return worker_co_nums


def run_one_co_num_test(co_num: int, qpm_limit: Optional[float], total_request_list: List[dict]) -> dict:
    if co_num <= 0:
        raise ValueError(co_num)

    worker_co_nums = split_co_num_for_workers(co_num)
    print("start metrics test, {}, {}".format(datetime.fromtimestamp(time.time()), make_items_log_str({
        "总并发数": co_num,
        "QPM 限制": qpm_limit,
        "提交请求数": len(total_request_list),
        "工作进程数": f'{len(worker_co_nums)} {worker_co_nums}',
    })))

    st = OneCoNumStats()
    with contextlib.ExitStack() as es:
        mp_manager: SyncManager = es.enter_context(multiprocessing.Manager())
        process_pool: cf.ProcessPoolExecutor = es.enter_context(cf.ProcessPoolExecutor(max_workers=len(worker_co_nums)))
        if qpm_limit is not None:
            qpm_limiter = QpmLimiter(qpm_limit, mp_manager)
        else:
            qpm_limiter = None

        wsh = WorkerStartupHelper(len(worker_co_nums), mp_manager)
        p_futures: List[Tuple[int, cf.Future[OneCoNumStats]]] = []
        for worker_id, worker_co_num in enumerate(worker_co_nums):
            if worker_id > 0 and cli_args.randomize_mode == RandomizeMode.shuffle_request:  # ensure that each worker has a different request sequence
                random.Random(worker_id * 10000).shuffle(total_request_list)
            if worker_id > 0 and cli_args.qpm_list is None:  # add sleep between worker launches to prevent spike
                startup_sleep = min(0.5, 10.0 / (len(worker_co_nums) - 1))  # launch all within 10s
            else:
                startup_sleep = 0
            p_future = process_pool.submit(run_one_co_num_worker_impl, worker_id, worker_co_num, qpm_limiter, wsh, startup_sleep, total_request_list)
            p_futures.append((worker_id, p_future))
        wsh.wait_until_all_ready_then_go()

        for worker_id, p_future in p_futures:
            try:
                w_st = p_future.result()
                print('  worker {} end'.format(worker_id))
                st.add(w_st)
            except Exception as e:
                print(f"exception: {e} \n")
                continue

    total_cost_time = statistics.mean(st.total_cost_time_list)
    submit_qps = st.all_submitted_num / total_cost_time
    real_qps = st.all_finished_num / total_cost_time
    p99 = np.percentile(st.cost_list, 99)
    p999 = np.percentile(st.cost_list, 99.9)
    p99_first = np.percentile(st.first_cost_list, 99)
    p999_first = np.percentile(st.first_cost_list, 99.9)
    p999_non_think_first = np.percentile(st.non_think_first_cost_list, 99.9)
    sum_cost = np.sum(st.cost_list)
    avg_cost = np.mean(st.cost_list)
    avg_first_cost = np.mean(st.first_cost_list)
    avg_non_think_first_cost = np.mean(st.non_think_first_cost_list)

    result = {
        '线程数': co_num,
        **({'qpm限制': qpm_limit} if qpm_limit is not None else {}),
        '总请求数': len(total_request_list),
        '提交请求': st.all_submitted_num,
        '响应请求': st.all_finished_num,
        '错误数': st.bad_request_num,

        '总耗时': st.total_cost_time,
        '提交qps': submit_qps,
        '提交qpm': submit_qps * 60,
        '响应qps': real_qps,
        '响应qpm': real_qps * 60,
        '平均耗时': avg_cost,
        'p99耗时': p99,
        'p999耗时': p999,
        '平均首字': avg_first_cost,
        'p99首字': p99_first,
        'p999首字': p999_first,

        '总输入token': st.usage_sum['prompt_tokens'],
        '总输出token': st.usage_sum['completion_tokens'],
        '总token': st.usage_sum['total_tokens'],
        '每并发输入t/s': st.usage_sum['prompt_tokens'] / sum_cost,
        '每并发输出t/s': st.usage_sum['completion_tokens'] / sum_cost,
        '平均输入token': st.usage_sum["prompt_tokens"] / st.all_finished_num,
        '平均输出token': st.usage_sum["completion_tokens"] / st.all_finished_num,
        '总输入t/s': st.usage_sum['prompt_tokens'] / st.total_cost_time,
        '总输出t/s': st.usage_sum['completion_tokens'] / st.total_cost_time,
    }
    print("  end metrics test, {}, {}".format(datetime.fromtimestamp(time.time()), make_items_log_str({
        k: round(v, 3) if isinstance(v, float) else v for k, v in result.items()
    })))
    return result


def __store_cli_args(args: argparse.Namespace):
    global cli_args

    cli_args.test_mode = TestMode[args.mode]
    cli_args.backend_type = BackendType[args.backend]
    cli_args.randomize_mode = RandomizeMode[args.randomize_mode]
    cli_args.test_duration = args.test_duration
    cli_args.result_csv_path = Path(args.result_output)
    cli_args.model = args.model
    cli_args.api_url = args.api_url
    cli_args.co_per_worker = args.co_per_worker
    cli_args.hunyuan_override_authorization = args.hunyuan_override_authorization
    cli_args.hunyuan_override_model = args.hunyuan_override_model
    cli_args.hunyuan_override_wsid = args.hunyuan_override_wsid
    cli_args.thinking_override = ({'true': True, 'false': False}[args.thinking_override.lower()]) if args.thinking_override else None

    if cli_args.backend_type == BackendType.hunyuan and not cli_args.hunyuan_override_model:
        raise ValueError('if --backend-type is hunyuan, then --hunyuan-override-model must be set')
    if cli_args.backend_type == BackendType.dispatch and cli_args.test_mode != TestMode.aisearch_dispatch:
        raise ValueError('if --backend-type is dispatch, then --test-mode must be aisearch_dispatch')
    if cli_args.test_mode in [TestMode.aisearch, TestMode.aisearch_dispatch]:
        if args.aisearch_mode is None:
            print(f'Missing --aisearch-mode for test mode {cli_args.test_mode}')
            sys.exit(1)
        asm = AiSearchMode[args.aisearch_mode]
        cli_args.aisearch_mode = asm

    co_num_list = list(map(int, filter(None, args.co_num.split(','))))
    if args.qpm is not None:
        qpm_list = list(map(float, filter(None, args.qpm.split(','))))
        if len(qpm_list) == 1:
            qpm_list = qpm_list * len(co_num_list)
        if len(co_num_list) == 1:
            co_num_list = co_num_list * len(qpm_list)
        if len(qpm_list) != len(co_num_list):
            raise ValueError('qpm list (len {}) and co num list (len {}) must be same length'.format(len(qpm_list), len(co_num_list)))
        cli_args.co_num_list = co_num_list
        cli_args.qpm_list = qpm_list
    else:
        cli_args.co_num_list = co_num_list
        cli_args.qpm_list = None


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--mode', required=True, help='Options: ' + ', '.join(test_mode.name for test_mode in TestMode))
    parser.add_argument('--backend', required=True, help='Options: ' + ', '.join(backend_type.name for backend_type in BackendType))
    parser.add_argument('--randomize-mode', help='Options: ' + ', '.join(randomize_mode.name for randomize_mode in RandomizeMode))
    parser.add_argument('--model', default=cli_args.model)
    parser.add_argument('--api-url', default=cli_args.api_url)
    parser.add_argument('--test-duration', type=float, default=cli_args.test_duration)
    parser.add_argument('--co-num', required=True, help='concurrency num list to test, comma-separated')
    parser.add_argument('--qpm', help='qpm list to test, comma-separated. if provided, must be same length with --co-num')
    parser.add_argument('--co-per-worker', type=int, default=cli_args.co_per_worker, help='max co num per worker')
    parser.add_argument('-o', '--result-output', default=cli_args.result_csv_path)
    parser.add_argument('--hunyuan-override-authorization', help='override the authorization header')
    parser.add_argument('--hunyuan-override-model', help='required if --mode is hunyuan')
    parser.add_argument('--hunyuan-override-wsid', help='override the wsid header')
    parser.add_argument('--aisearch-mode', help='Required if --mode is in {}. Options: {}'.format([TestMode.aisearch.name, TestMode.aisearch_dispatch.name], ', '.join(asm.name for asm in AiSearchMode)))
    parser.add_argument('--thinking-override', help='override the thinking field (bool) in req json, can be true or false')
    args = parser.parse_args()
    __store_cli_args(args)
    print('PID', os.getpid())
    print(args)
    print(cli_args)
    print('=============================')

    # disable chunk buffering
    for stream in [sys.stdout, sys.stderr]:
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(line_buffering=True)

    results: List[dict] = []
    exit_err: Optional[BaseException] = None
    try:
        first_result = True
        for co_num_idx, co_num in enumerate(cli_args.co_num_list):
            gen_req_rnd_seed = co_num if cli_args.randomize_mode is RandomizeMode.shuffle_request else 0
            total_request_list = RequestReader.generate_requests(cli_args.test_mode, gen_req_rnd_seed)
            print(f'co_num {co_num}, total_request_list len {len(total_request_list)}')

            while len(total_request_list) < 50000:
                total_request_list = total_request_list + total_request_list

            qpm_limit: Optional[float] = None
            if cli_args.qpm_list is not None:
                qpm_limit = cli_args.qpm_list[co_num_idx]

            result = run_one_co_num_test(co_num, qpm_limit, total_request_list)
            results.append(result)
            with open(cli_args.result_csv_path, 'w' if first_result else 'a', encoding='utf8', newline='') as f_out_csv:
                csv_writer = csv.DictWriter(f_out_csv, fieldnames=result.keys())
                if first_result:
                    csv_writer.writeheader()
                csv_writer.writerow(result)
            first_result = False

            if co_num_idx < len(cli_args.co_num_list) - 1:
                time.sleep(10)  # sleep for a while to let the llm backend server rest
        print('all end, output file {}'.format(cli_args.result_csv_path))
    except BaseException as e:
        exit_err = e
        raise
    finally:
        with contextlib.suppress(OSError):
            print("finish metrics results len {}, exit err ({}) {}".format(len(results), type(exit_err).__name__, exit_err))
        if results:
            with contextlib.suppress(OSError):
                print(pd.DataFrame(results).to_string(index=False))
        for proc in multiprocessing.active_children():
            with contextlib.suppress(OSError):
                os.kill(proc.pid, signal.SIGKILL)

"""

docker exec -it 9725d6239527 /bin/bash

python llm_stress_sg.py --mode aisearch --aisearch-mode aisearch_prompt_output_v1_all --randomize-mode random_prefix --backend hunyuan \
 --hunyuan-override-model DeepSeek-V3.1-QiWei-Test-For-kangninghu --hunyuan-override-wsid 10656 --co-num 1,5,10,15,20,25,30
 

python llm_stress_sg.py --mode aisearch --aisearch-mode aisearch_prompt_output_v1_all --randomize-mode random_prefix --backend sglang \
 --model DeepSeek-V3.1-Terminus-W4AFP8 --api-url 'http://29.163.146.239:30000' --co-num 1,5,10,15,20,25,30
 
 
 python llm_stress_sg.py --mode aigraph_memory --randomize-mode random_prefix --backend sglang \
 --model Qwen3.5-35B-A3B-Memstream-SFT --api-url 'http://29.119.97.111:30000' --co-num 1,50,100,120,130

"""

# aigraph_memory
# aigraph_work
if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        with contextlib.suppress(Exception):
            print('KeyboardInterrupt, exit')
