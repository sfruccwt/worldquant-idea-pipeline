import importlib.util
import itertools
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'output/base-factor-catalog-20261115/is-baseline-20261116'
PREVIOUS = ROOT / 'output/combo-alpha-search-20261118'
spec = importlib.util.spec_from_file_location('brain', ROOT / 'run/brain-factor-library.py')
brain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(brain)
read, write = brain.read, brain.write
QUALITY = {'SPECTACULAR', 'EXCELLENT'}
BASE_SETTINGS = {
    'instrumentType': 'EQUITY', 'region': 'USA', 'universe': 'TOP3000', 'delay': 1,
    'decay': 4, 'neutralization': 'MARKET', 'truncation': 0.08, 'pasteurization': 'ON',
    'unitHandling': 'VERIFY', 'nanHandling': 'OFF', 'language': 'FASTEXPR',
    'visualization': False, 'testPeriod': 'P1Y', 'simulationMode': 'FULL',
}
FULL_WINDOW = {'startDate': '2019-01-01', 'endDate': '2023-12-31',
               'maxTrade': 'OFF', 'maxPosition': 'OFF'}


def now():
    return datetime.now(timezone.utc).isoformat()


def api(endpoint, method='GET', request_body=None, ident=None):
    if method != 'GET' and (method, endpoint) != ('POST', '/simulations'):
        raise ValueError('Only research simulations and GET requests are allowed')
    action = 'api' if endpoint else 'finish'
    ident = ident or f'combo-api-{time.time_ns()}'
    target = HERE / f'{ident}.json'
    if method == 'POST' and endpoint == '/simulations':
        if rejection := brain.local_rejection(request_body):
            write(target, rejection)
            return rejection
    request = {'path': endpoint, 'method': method}
    if request_body is not None:
        request['body'] = request_body
    write(HERE / 'command.json', {'id': ident, 'action': action, 'request': request})
    deadline = time.monotonic() + 140
    while time.monotonic() < deadline:
        if target.exists():
            receipt = read(target)
            if 'error' in receipt:
                raise RuntimeError(receipt['error'])
            if method != 'POST':
                target.unlink()
            return receipt
        time.sleep(0.35)
    raise RuntimeError(f'Browser response unavailable for {endpoint}')


def get(endpoint, attempts=12):
    for _ in range(attempts):
        try:
            receipt = api(endpoint)
        except RuntimeError as error:
            if not any(hint in str(error) for hint in ('Failed to fetch', 'Browser response unavailable')):
                raise
            time.sleep(30)
            continue
        if receipt['status'] == 200 and isinstance(receipt['body'], dict):
            return receipt
        if receipt['status'] not in (200, 202, 429, 500, 502, 503, 504):
            raise RuntimeError(f'{endpoint}: HTTP {receipt["status"]}')
        time.sleep(max(3, float(receipt['headers'].get('retry-after') or 8)))
    raise RuntimeError(f'{endpoint}: response still pending')


def normalized(code):
    return ''.join(re.findall(r'"[^"]*"|\x27[^\x27]*\x27|[^\s]', code or ''))


def formula_key(code, settings):
    settings = {k: v for k, v in settings.items() if k not in FULL_WINDOW or v != FULL_WINDOW[k]}
    if settings.get('testPeriod') == 'P1Y0M0D':
        settings['testPeriod'] = 'P1Y'
    return normalized(code), tuple(sorted(settings.items()))


def actual_key(detail):
    settings = detail.get('settings') or {}
    if any(settings.get(key) != value for key, value in FULL_WINDOW.items()):
        return None
    return formula_key((detail.get('regular') or {}).get('code'),
                       {key: settings.get(key) for key in BASE_SETTINGS})


def request_key(request):
    return formula_key(request['regular'], request['settings'])


def account(full=True, cutoff=None):
    records = {}
    bound = '&dateCreated%3C' + quote(cutoff or now(), safe='') if full else ''
    offset = 0
    while True:
        response = get(f'/users/self/alphas?limit=100&offset={offset}&order=-dateCreated{bound}')
        body = response['body']
        batch = body['results']
        records.update((row['id'], row) for row in batch)
        if not body.get('next'):
            break
        if not full and cutoff and any(row['dateCreated'] < cutoff for row in batch):
            break
        if offset >= 900:
            from datetime import timedelta
            oldest = datetime.fromisoformat(batch[-1]['dateCreated']) + timedelta(seconds=1)
            bound = '&dateCreated%3C' + quote(oldest.isoformat(), safe='')
            offset = 0
        else:
            offset += 100
    return records


def submitted_snapshot(records):
    submitted = {k: {'id': k, 'dateSubmitted': v['dateSubmitted'],
                     'settings': v['settings'], 'sharpe': (v.get('is') or {}).get('sharpe')}
                 for k, v in records.items() if v.get('dateSubmitted')}
    return {'checkedAt': now(), 'count': len(submitted), 'alphas': submitted}


def universe():
    rows = {}
    seen = set()
    files = (BASE / 'results-state.json', BASE / 'retry-platform-failures/results-state.json',
             BASE / 'hump-parameter-adaptations/results-state.json')
    for row in itertools.chain.from_iterable(read(source) for source in files):
        code = row['request']['regular']
        identity = normalized(code)
        if row.get('alpha') and (row.get('detail') or {}).get('is') and ';' not in code and identity not in seen:
            rows[row['id']] = row
            seen.add(identity)
    return rows


def daily(alpha, fetch=False):
    target = HERE / 'daily-pnl' / f'{alpha}.json'
    previous = PREVIOUS / 'daily-pnl' / target.name
    if target.exists():
        return target
    if previous.exists():
        return previous
    if fetch:
        receipt = get(f'/alphas/{alpha}/recordsets/daily-pnl')
        if receipt['body'].get('records') and receipt['body']['schema']['name'] == 'daily-pnl':
            target.parent.mkdir(exist_ok=True)
            write(target, receipt)
            return target
    return None


def prepare_account():
    owner = get('/users/self')['body']['id']
    if {row['detail']['author'] for row in universe().values()} != {owner}:
        raise ValueError('BRAIN account differs from the baseline account')
    cutoff = now()
    records = account(cutoff=cutoff)
    write(HERE / 'account-at-launch.json', list(records.values()))
    write(HERE / 'submitted-at-launch.json', submitted_snapshot(records))
    write(HERE / 'quota.json', get('/users/self/activities/simulations'))
    print(f'Account verified. {len(records)} Alpha records, {submitted_snapshot(records)["count"]} previously submitted.', flush=True)


if __name__ == '__main__':
    prepare_account()
