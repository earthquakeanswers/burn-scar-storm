# Observed rain for the burn-scar debris-flow maps, from NOAA MRMS (Multi-Radar Multi-Sensor) on AWS Open Data.
#   - 15-minute radar rain (RadarOnly_QPE_15M), a few minutes behind real time
#   - 1-hour gauge-corrected rain (MultiSensor_QPE_01H Pass2, else Pass1), about 1-2 hours behind
# For each map hour (hour-ending, the same 48 slots as the HRRR forecast on the page) it writes, per scar,
# the hourly rain on the page's 28 x 28 rain grid and the peak 15-minute rain rate.
# Usage: python mrms_update.py previous.json out.json
import datetime as dt, gzip, json, os, re, sys, base64, tempfile
import numpy as np, requests, pygrib

S3 = 'https://noaa-mrms-pds.s3.amazonaws.com'
T0 = dt.datetime(2026, 11, 30, 19)          # hour ending of the first map slot (UTC) = Mon 11 am PST
NH = 48
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = json.load(open(os.path.join(HERE, 'mrms_grid.json')))
P15, P1, P2 = 'RadarOnly_QPE_15M_00.00', 'MultiSensor_QPE_01H_Pass1_00.00', 'MultiSensor_QPE_01H_Pass2_00.00'
now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
if now > T0 + dt.timedelta(hours=NH + 4):
    import shutil; shutil.copy(sys.argv[1], sys.argv[2]); print('storm window over; nothing to do'); sys.exit(0)


def listing(prod, day):
    keys, tok = [], None
    while True:
        u = f'{S3}/?list-type=2&prefix=CONUS/{prod}/{day:%Y%m%d}/' + (f'&continuation-token={requests.utils.quote(tok)}' if tok else '')
        x = requests.get(u, timeout=60).text
        keys += re.findall(r'<Key>([^<]+)</Key>', x)
        m = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', x)
        if not m: return keys
        tok = m.group(1)


AVAIL = {}
for prod in (P15, P1, P2):
    s = set()
    for d in range(4):
        day = (T0 - dt.timedelta(hours=1)).date() + dt.timedelta(days=d)
        if dt.datetime.combine(day, dt.time()) > now: break
        for k in listing(prod, day):
            m = re.search(r'_(\d{8}-\d{6})\.grib2\.gz$', k)
            if m: s.add(dt.datetime.strptime(m.group(1), '%Y%m%d-%H%M%S'))
    AVAIL[prod] = s

# bilinear sample positions on the MRMS 0.01 deg grid (row 0 = 54.995 N, col 0 = 129.995 W)
POS = {}
for k, g in GRID.items():
    r = (54.995 - np.array(g['lat'])) / 0.01; c = (np.array(g['lon']) + 129.995) / 0.01
    POS[k] = (r, c)


def field(prod, t):
    u = f'{S3}/CONUS/{prod}/{t:%Y%m%d}/MRMS_{prod}_{t:%Y%m%d-%H%M%S}.grib2.gz'
    b = gzip.decompress(requests.get(u, timeout=120).content)
    with tempfile.NamedTemporaryFile(suffix='.grib2', delete=False) as f: f.write(b); fn = f.name
    v = pygrib.open(fn).read(1)[0].values; os.unlink(fn)
    v = np.where(np.ma.getmaskarray(v), 0, np.ma.getdata(v)).astype(np.float32)
    out = {}
    for k, (r, c) in POS.items():
        r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int); fr = r - r0; fc = c - c0
        a = np.clip(v[r0, c0], 0, None); b_ = np.clip(v[r0, c0 + 1], 0, None); cc = np.clip(v[r0 + 1, c0], 0, None); d = np.clip(v[r0 + 1, c0 + 1], 0, None)
        out[k] = (a * (1 - fr) * (1 - fc) + b_ * (1 - fr) * fc + cc * fr * (1 - fc) + d * fr * fc)
    return out   # mm


enc = lambda a: base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()
prev = {}
try: prev = {h['i']: h for h in json.load(open(sys.argv[1])).get('hours', [])}
except Exception: pass

hours, latest = [], None
for i in range(NH):
    H = T0 + dt.timedelta(hours=i)
    q15 = [H - dt.timedelta(minutes=m) for m in (45, 30, 15, 0) if H - dt.timedelta(minutes=m) in AVAIL[P15]]
    if not q15: continue
    latest = max(latest or q15[-1], q15[-1])
    ms = P2 if H in AVAIL[P2] else P1 if H in AVAIL[P1] and len(q15) == 4 else None
    q = 'MS2' if ms == P2 else 'MS1' if ms == P1 else 'RADAR' if len(q15) == 4 else 'PARTIAL'
    if i in prev and prev[i].get('q') == 'MS2' and q == 'MS2':
        hours.append(prev[i]); continue
    fs = [field(P15, t) for t in q15]
    msf = field(ms, H) if ms else None
    h = {'i': i, 'q': q, 'n': len(q15), 'end': H.strftime('%Y-%m-%dT%H:%MZ')}
    for k in POS:
        rad = np.sum([f[k] for f in fs], 0)
        peak = np.max([f[k] for f in fs], 0) * 4                        # mm/h over the wettest 15 min
        hr = rad
        if msf is not None:
            hr = msf[k]
            ratio = np.where(rad > 0.5, np.clip(hr / np.maximum(rad, 1e-3), 0.5, 2.0), 1.0)
            peak = peak * ratio                                           # carry the gauge correction to the 15-min peak
        h[k] = {'g': enc(np.clip(np.round(hr * 4), 0, 255)), 'p': enc(np.clip(np.round(peak * 2), 0, 255)),
                'mean': round(float(hr.mean()), 2), 'max': round(float(hr.max()), 2), 'pk': round(float(peak.max()), 1)}
    hours.append(h)
    print(i, H, q, len(q15), {k: (h[k]['mean'], h[k]['max'], h[k]['pk']) for k in POS}, flush=True)

json.dump({'updated': now.strftime('%Y-%m-%dT%H:%MZ'), 'latest15': latest.strftime('%Y-%m-%dT%H:%MZ') if latest else None,
           'source': 'NOAA MRMS: RadarOnly_QPE_15M and MultiSensor_QPE_01H (Pass2, else Pass1), AWS Open Data',
           'hours': hours}, open(sys.argv[2], 'w'), separators=(',', ':'))
print('wrote', sys.argv[2], len(hours), 'hours; latest 15-min', latest)
