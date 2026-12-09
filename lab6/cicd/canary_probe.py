"""Exercise the local router's actual 5% routing and negative-control rollback."""
import json
import sys
import time
from urllib.error import HTTPError
from urllib.request import urlopen

base = 'http://lab6-model-router:8080'
def get(path):
    try:
        with urlopen(base + path, timeout=8) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)

phase = sys.argv[1]
if phase == 'smoke':
    versions = {}
    for service in ('stable', 'candidate'):
        consecutive = 0
        for attempt in range(30):
            try:
                with urlopen(f'http://lab6-model-{service}:8080/predict', timeout=5) as response:
                    result = json.load(response)
                if result['version'] == service and 0 <= result['score'] <= 1:
                    consecutive += 1
                    if consecutive == 3:
                        versions[service] = result['score']
                        break
            except Exception:
                consecutive = 0
            time.sleep(1)
        assert consecutive == 3, (service, 'prediction smoke test failed')
    result = {'smoke_passed': True, 'scores': versions}
elif phase == 'baseline':
    versions = {'stable': 0, 'candidate': 0}
    scores = []
    for i in range(100):
        code, result = get(f'/predict?id={i}')
        assert code == 200, (i, code, result)
        versions[result['version']] += 1
        scores.append(result['score'])
    assert versions == {'stable': 95, 'candidate': 5}, versions
    assert all(0 <= score <= 1 for score in scores)
    _, status = get('/status')
    result = {'requests': 100, 'versions': versions, 'score_range': [min(scores), max(scores)], 'status': status}
elif phase == 'failure':
    code, failure = get('/predict?id=0')
    assert code == 200 and failure['version'] == 'stable' and failure['fallback'], (code, failure)
    _, status = get('/status')
    assert status['weight_percent'] == 0 and status['rollbacks'] == 1, status
    checked = []
    for i in range(20):
        code, response = get(f'/predict?id={i}')
        assert code == 200 and response['version'] == 'stable', (i, code, response)
        checked.append(response['version'])
    result = {'candidate_failure_fell_back_to_stable': True, 'status': status, 'subsequent_stable_requests': len(checked)}
else:
    raise SystemExit('Specify baseline or failure')
print(json.dumps(result, indent=2))
