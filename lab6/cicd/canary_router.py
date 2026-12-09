"""Route 5% to candidate; on candidate prediction failure set weight to zero."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

lock = threading.Lock()
state = {'weight_percent': 5, 'candidate_requests': 0, 'stable_requests': 0, 'rollbacks': 0}

class Handler(BaseHTTPRequestHandler):
    def send_json(self, code, payload):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/status':
            with lock:
                result = state.copy()
            return self.send_json(200, result)
        if parsed.path != '/predict':
            return self.send_json(404, {'error': 'not found'})
        try:
            request_id = int(parse_qs(parsed.query)['id'][0])
        except (ValueError, KeyError, IndexError):
            return self.send_json(400, {'error': 'integer id required'})
        with lock:
            candidate = request_id % 100 < state['weight_percent']
            key = 'candidate_requests' if candidate else 'stable_requests'
            state[key] += 1
        service = 'lab6-model-candidate' if candidate else 'lab6-model-stable'
        try:
            with urlopen(f'http://{service}:8080/predict', timeout=5) as response:
                result = json.load(response)
            return self.send_json(200, result)
        except Exception as exc:
            if candidate:
                with lock:
                    state['weight_percent'] = 0
                    state['rollbacks'] += 1
                try:
                    with urlopen('http://lab6-model-stable:8080/predict', timeout=5) as response:
                        result = json.load(response)
                    result['fallback'] = True
                    return self.send_json(200, result)
                except Exception as stable_exc:
                    return self.send_json(503, {'error': str(stable_exc), 'candidate': False})
            return self.send_json(503, {'error': str(exc), 'candidate': candidate})

ThreadingHTTPServer(('0.0.0.0', 8080), Handler).serve_forever()
