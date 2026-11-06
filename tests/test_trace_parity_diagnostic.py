"""CPU-only checks for preserving diagnostic evidence, not model correctness."""
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import pytest

from report.diagnose_trace_parity import (PLAN_SHA256, advertised_fields,
                                         capture_completion, parse_sse,
                                         request_payload, selection)


@contextmanager
def server(body, *, delay=0, schema=False):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            if delay:
                time.sleep(delay)

    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{httpd.server_port}', requests
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_exact_sealed_selection_preserves_relative_overlap():
    path = Path(__file__).resolve().parents[1]/'benchmarks/optimization_20261106/plans/mooncake/window2.json'
    plan = json.loads(path.read_text())
    assert plan['sha256'] == PLAN_SHA256
    pair = selection(plan, 'llama-pair')
    assert [(r['id'], r['input_tokens'], r['output_tokens']) for r, _ in pair] == [
        ('conversation:3676', 9555, 13), ('conversation:3683', 8478, 303)]
    assert pair[0][1] == 0
    assert pair[1][1] == pytest.approx(.9996666666666747)
    qwen = selection(plan, 'qwen-alone')
    assert [(r['id'], r['input_tokens'], r['output_tokens'], t) for r, t in qwen] == [
        ('toolagent:9024', 898, 198, 0)]
    plan['requests'][0]['output_tokens'] += 1
    with pytest.raises(ValueError, match='schema/hash'):
        selection(plan, 'llama-alone')


def test_exact_payload_does_not_add_sampling_or_diagnostic_overrides():
    row, prompt, endpoint = {'output_tokens': 13}, [101, 102], {'model': '/weights/llama'}
    expected = {'model': '/weights/llama', 'prompt': [101, 102], 'max_tokens': 13,
                'temperature': 0, 'ignore_eos': True, 'stream': True,
                'stream_options': {'include_usage': True}}
    assert request_payload(row, prompt, endpoint, 'exact') == expected
    assert request_payload(row, prompt, endpoint, 'tokens') == expected | {
        'return_token_ids': True, 'logprobs': 5, 'return_tokens_as_token_ids': True}


def response_bytes():
    def choice(text, token, **kw):
        return {'choices': [{'index': 0, 'text': text, 'token_ids': [token],
                             'logprobs': {'tokens': [f'token_id:{token}'],
                                          'token_logprobs': [-.1],
                                          'top_logprobs': [{f'token_id:{token}': -.1}]}, **kw}]}
    events = [choice('é', 41, prompt_token_ids=[101, 102]),
              choice('', 42, finish_reason='length'),
              {'choices': [], 'usage': {'prompt_tokens': 2, 'completion_tokens': 2}}]
    return (b': keepalive\r\n\r\n'+b''.join(
        b'data: '+json.dumps(e, ensure_ascii=False).encode()+b'\r\n\r\n' for e in events)
            +b'data: [DONE]\r\n\r\n')


def test_parser_keeps_invisible_token_ids_and_full_logprobs():
    parsed = parse_sse(response_bytes())
    assert parsed['done'] and not parsed['parse_errors'] and not parsed['server_errors']
    assert parsed['text'] == 'é'
    assert parsed['visible_text_sha256'] == hashlib.sha256('é'.encode()).hexdigest()
    assert parsed['token_ids'] == [41, 42]
    assert parsed['prompt_token_ids'] == [101, 102]
    assert len(parsed['logprob_chunks']) == 2
    assert parsed['usage']['completion_tokens'] == 2


def test_parser_distinguishes_bad_or_incomplete_data_from_valid_done():
    parsed = parse_sse(b'data: {"choices": [],\ndata: "usage": {"completion_tokens": 1}}\n\ndata: [DONE]\n\n')
    assert parsed['done'] and not parsed['parse_errors']
    assert parsed['usage']['completion_tokens'] == 1
    partial = parse_sse(b'data: {not-json}\n\ndata: {"error":"bad"}\n\n')
    assert not partial['done'] and partial['parse_errors'] and partial['server_errors'] == ['bad']
    assert parse_sse(b'data: {"choices": []}')['parse_errors'] == ['unterminated SSE event']


def test_cpu_http_capture_preserves_exact_sse_and_checks_usage(tmp_path):
    body = response_bytes()
    row = {'id': 'example', 'target': 'llama', 'offset_s': 3., 'output_tokens': 2}
    with server(body) as (url, requests):
        endpoint = {'model': '/weights/llama', 'base_url': url}
        payload = request_payload(row, [101, 102], endpoint, 'tokens')
        result = capture_completion(row, [101, 102], endpoint, payload, tmp_path/'capture',
                                    arrival=time.monotonic(), deadline_s=2)
    assert result['capture_valid'] and requests == [payload]
    assert (tmp_path/'capture/response.sse').read_bytes() == body
    assert (tmp_path/'capture/completion.txt').read_bytes() == 'é'.encode()
    assert result['token_ids'] == [41, 42]


def test_http10_deadline_retains_partial_stream_and_fails_capture(tmp_path):
    partial = b'data: {"choices": []}\n\n'
    row = {'id': 'example', 'target': 'llama', 'offset_s': 0, 'output_tokens': 2}
    with server(partial, delay=.3) as (url, _):
        endpoint = {'model': 'llama', 'base_url': url}
        started = time.monotonic()
        result = capture_completion(row, [101, 102], endpoint,
                                    request_payload(row, [101, 102], endpoint, 'exact'),
                                    tmp_path/'capture', arrival=started, deadline_s=.05)
        elapsed = time.monotonic()-started
    assert elapsed < .25
    assert not result['capture_valid'] and result['status'] == 'deadline'
    assert (tmp_path/'capture/response.sse').read_bytes() == partial
    assert (tmp_path/'capture/metadata.json').exists()


@pytest.mark.parametrize('supported', [True, False])
def test_instrumentation_requires_live_advertised_schema(tmp_path, supported):
    fields = {'logprobs': {}, 'return_token_ids': {}, 'return_tokens_as_token_ids': {}}
    if not supported:
        del fields['return_token_ids']
    raw = json.dumps({'components': {'schemas': {'CompletionRequest': {'properties': fields}}}}).encode()
    with server(raw) as (url, requests):
        if supported:
            assert advertised_fields(url+'/v1', tmp_path/'schema.json', 2) == sorted(fields)
        else:
            with pytest.raises(ValueError, match='does not advertise'):
                advertised_fields(url+'/v1', tmp_path/'schema.json', 2)
    assert requests == ['/openapi.json']
    assert (tmp_path/'schema.json').read_bytes() == raw
