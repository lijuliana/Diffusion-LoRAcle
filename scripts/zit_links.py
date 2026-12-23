"""Z-Image-Turbo community LoRAs: resolve each Civitai file's short-lived signed download link, on the laptop.

The Civitai token is read from the CIVITAI_TOKEN environment variable, sent only to civitai.com as a Bearer header on
the one request that asks for the file, and never written or printed. The answer is a redirect to a signed link on
the file host; that link works without the token until it expires. Azure workers fetch from the signed links.
Hub files need no link (public resolve URLs).

  CIVITAI_TOKEN=... python scripts/zit_links.py --list LIST.json --out LINKS.json [--start I --count N] [--check 3]
"""
import argparse, http.client, json, os, time, urllib.parse, urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (compatible; research-client)"


def ask(url, token):
    """One GET without following the redirect. -> (status, Location)."""
    u = urllib.parse.urlsplit(url)
    assert u.netloc == "civitai.com", u.netloc                      # the token goes nowhere else
    c = http.client.HTTPSConnection(u.netloc, timeout=60)
    try:
        h = {"User-Agent": UA}
        if token:
            h["Authorization"] = f"Bearer {token}"
        c.request("GET", u.path + ("?" + u.query if u.query else ""), headers=h)
        r = c.getresponse(); r.read()
        return r.status, r.getheader("Location") or ""
    finally:
        c.close()


def looks_signed(loc):
    u = urllib.parse.urlsplit(loc)
    q = urllib.parse.parse_qs(u.query)
    return bool(loc) and "civitai.com" != u.netloc and "/login" not in u.path.lower() and any(k.lower() in ("x-amz-signature", "signature", "sig", "token", "authorization") or "signature" in k.lower() for k in q)


def redact(loc):
    u = urllib.parse.urlsplit(loc)
    q = urllib.parse.parse_qs(u.query)
    return {"host": u.netloc, "path_end": u.path[-40:], "query_keys": sorted(q), "expires": (q.get("X-Amz-Expires") or q.get("Expires") or [None])[0],
            "date": (q.get("X-Amz-Date") or [None])[0]}


def head_bytes(loc):
    req = urllib.request.Request(loc, headers={"User-Agent": UA, "Range": "bytes=0-15"})
    with urllib.request.urlopen(req, timeout=60) as r:
        b = r.read(16)
        return r.status, r.headers.get("Content-Range"), b[8:9] == b"{"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10 ** 9)
    ap.add_argument("--check", type=int, default=0, help="also fetch the first 16 bytes of this many links without the token, and ask once with no token")
    a = ap.parse_args()
    token = os.environ["CIVITAI_TOKEN"]
    items = [it for it in json.loads(a.list.read_text()) if it["source"] == "civitai"][a.start:a.start + a.count]
    links, n_ok, why, refused = {}, 0, {}, {}
    for i, it in enumerate(items):
        for k in range(4):
            try:
                st, loc = ask(it["url"], token)
                break
            except Exception as e:
                st, loc = -1, ""
                time.sleep(3 * 2 ** k)
        ok = st in (301, 302, 303, 307, 308) and looks_signed(loc) and token not in loc      # the link carries the file host's own short-lived key, never the token
        if ok:
            links[it["key"]] = loc; n_ok += 1
        else:
            w = f"status {st}, " + ("login page" if "/login" in loc else "no signed link" if loc else "no redirect")
            why[w] = why.get(w, 0) + 1
            refused[it["key"]] = w
        if i < a.check:
            rec = {"key": it["key"], "status": st, "signed": ok, "link": redact(loc) if loc else None}
            if ok:
                rec["without_token_first_bytes"] = head_bytes(loc)
            st0, loc0 = ask(it["url"], None)
            rec["asked_without_token"] = {"status": st0, "signed": looks_signed(loc0), "login": "/login" in loc0}
            print(json.dumps(rec), flush=True)
        time.sleep(0.25)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"resolved_at": time.time(), "links": links, "not_resolved": refused}))
    print(json.dumps({"asked": len(items), "signed_links": n_ok, "not_resolved": why}), flush=True)


if __name__ == "__main__":
    main()
