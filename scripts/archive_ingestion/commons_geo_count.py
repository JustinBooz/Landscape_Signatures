import sys, json, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor

API = "https://commons.wikimedia.org/w/api.php"
UA = "landscape-signatures-scoping/1.0 (justinbooz@gmail.com) research one-off"

def geoq(bbox):  # bbox = (top, left, bottom, right) = (latmax, lonmin, latmin, lonmax)
    params = dict(action="query", list="geosearch",
                  gsbbox="%f|%f|%f|%f" % bbox, gslimit=500,
                  gsnamespace=6, gsprimary="primary", format="json")
    url = API + "?" + urllib.parse.urlencode(params)
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return json.load(urllib.request.urlopen(req, timeout=25))
        except Exception:
            time.sleep(0.5)
    return {"query": {"geosearch": []}, "_fail": True}

def split4(b):
    t, l, bo, r = b
    ml, mo = (t + bo) / 2, (l + r) / 2
    return [(t, l, ml, mo), (t, mo, ml, r), (ml, l, bo, mo), (ml, mo, bo, r)]

# initial coarse grid over Switzerland
top, left, bot, right = 47.85, 5.90, 45.75, 10.55
step = 0.15
cells = []
la = bot
while la < top:
    lo = left
    while lo < right:
        cells.append((min(la + step, top), lo, la, min(lo + step, right)))
        lo += step
    la += step

pages, saturated, calls = set(), 0, 0
work = cells
level = 0
while work:
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(geoq, work))
    calls += len(work)
    nxt = []
    for b, d in zip(work, res):
        gs = d.get("query", {}).get("geosearch", [])
        width = b[3] - b[1]
        if len(gs) >= 500:
            if width > 0.04:            # subdivide dense cells (down to ~0.0375 deg)
                nxt += split4(b)
            else:
                saturated += 1
                for p in gs: pages.add(p["pageid"])
        else:
            for p in gs: pages.add(p["pageid"])
    print("level %d: %d cells, cumulative files=%d, calls=%d, next=%d"
          % (level, len(work), len(pages), calls, len(nxt)), flush=True)
    work = nxt
    level += 1

print("\nCOMMONS CH geotagged Files (namespace 6, primary coord): %s" % format(len(pages), ","), flush=True)
print("(%d API calls; %d dense leaf-cells still capped at 500 => modest urban undercount)"
      % (calls, saturated), flush=True)
