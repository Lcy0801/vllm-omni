#!/usr/bin/env python
"""按 LyncraRayOperatorLibrary minimax_h3 三框架基准用例跑 vllm-omni /v1/images/edits"""
import base64, io, json, sys, time, urllib.request
from pathlib import Path

import requests
from PIL import Image

API = "http://127.0.0.1:18089"
MODEL = "MiniMaxAI/MiniMax-H3-Image"
CASES = Path("/home/linchaoying6/omni-npu/h3_cases_full.json")
IMG_DIR = Path("/tmp/h3_case_imgs")
OUT_DIR = Path(__import__("os").environ.get("H3_OUT_DIR", "/home/linchaoying6/omni-npu/results_h3"))


def trans_url(u):
    """外网 -> 内网 URL 转换(用户提供的 trans_url 规则, 按用例实际用到的域做全量照搬)"""
    if not u:
        return u
    if "s3.cn" in u:
        u = u.replace("s3.cn", "s3-internal.cn")
    elif "jdvod.300hu.com" in u:
        u = u.replace("jdvod.300hu.com", "ngwcloud1oss.s3.cn-north-1-nat.jdcloudcs.com")
    elif "dvod.300hu.com" in u:
        u = u.replace("dvod.300hu.com", "s3.cn-north-1-nat.jdcloudcs.com/vod-storage-272769")
    elif "jvod.300hu.com" in u:
        u = u.replace("jvod.300hu.com", "s3.cn-north-1-nat.jdcloudcs.com/vod-storage-272769")
    elif "jdvideo.300hu.com" in u:
        u = u.replace("jdvideo.300hu.com", "jdvideomanage.s3.cn-north-1-nat.jdcloudcs.com")
    elif "vod.300hu.com" in u:
        u = u.replace("vod.300hu.com", "ngwcloud1oss.s3.cn-north-1-nat.jdcloudcs.com")
    elif "1251412368.vod2.myqcloud.com" in u:
        u = u.replace("1251412368.vod2.myqcloud.com", "jdvideomanage.s3.cn-north-1-nat.jdcloudcs.com")
    elif "internalimg.oss.cn-north-1.jcloudcs.com/newvideo/" in u:
        u = u.replace("internalimg.oss.cn-north-1.jcloudcs.com/newvideo",
                      "s3.cn-north-1-nat.jdcloudcs.com/vod-storage-272769")
    elif "img10.360buyimg.com" in u:
        u = u.replace("img10.360buyimg.com", "img10.360buyimg.local")
    elif "img11.360buyimg.com" in u:
        u = u.replace("img11.360buyimg.com", "img11.360buyimg.local")
    elif "img12.360buyimg.com" in u:
        u = u.replace("img12.360buyimg.com", "img12.360buyimg.local")
    elif "img13.360buyimg.com" in u:
        u = u.replace("img13.360buyimg.com", "img13.360buyimg.local")
    elif "img14.360buyimg.com" in u:
        u = u.replace("img14.360buyimg.com", "img14.360buyimg.local")
    elif "img20.360buyimg.com" in u:
        u = u.replace("img20.360buyimg.com", "img20.360buyimg.local")
    elif "img30.360buyimg.com" in u:
        u = u.replace("img30.360buyimg.com", "img30.360buyimg.local")
    elif "m.360buyimg.com" in u:
        u = u.replace("m.360buyimg.com", "img10.360buyimg.local")
    elif "img.300hu.com" in u:
        u = u.replace("img.300hu.com", "ngwcloud1img.s3.cn-north-1-nat.jdcloudcs.com")
    elif "ngwcloud1img.s3.cn-north-1.jcloudcs.com" in u:
        u = u.replace("ngwcloud1img.s3.cn-north-1.jcloudcs.com",
                      "ngwcloud1img.s3.cn-north-1-nat.jdcloudcs.com")
    elif "discover.300hu.com" in u:
        u = u.replace("discover.300hu.com", "live-recordings.s3.cn-north-1-nat.jdcloudcs.com")
    elif "evod.300hu.com" in u:
        u = u.replace("evod.300hu.com", "s3.cn-north-1-nat.jdcloudcs.com/vod-storage-272769")
    return u.replace("https://", "http://")

DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROXY_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"})
)
# aigc-platform.s3 解析到公网 BGP 地址, 容器无公网出口, 必须经反向代理隧道出网
PROXY_HOSTS = ("aigc-platform.s3.cn-north-1.jdcloud-oss.com",)

def fetch(url, dest):
    if dest.exists():
        return
    host = urllib.request.urlsplit(url).hostname or ""
    opener = PROXY_OPENER if host in PROXY_HOSTS else DIRECT_OPENER
    last = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with opener.open(req, timeout=120) as r:
                data = r.read()
            dest.write_bytes(data)
            return
        except Exception as e:
            last = e
            time.sleep(3)
    raise last

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = json.loads(CASES.read_text())
    only = sys.argv[1:] or None
    fails = 0
    REC_PATH = OUT_DIR / "records.jsonl"
    REC_PATH.open("w").close()

    def record(rec):
        with open(REC_PATH, "a") as rf:
            rf.write(json.dumps(rec) + "\n")
    for c in cases:
        cid = c["caseId"]
        if only and cid not in only:
            continue
        d = IMG_DIR / cid
        d.mkdir(parents=True, exist_ok=True)
        files = []
        req_w, req_h = c["width"], c["height"]
        t0 = time.time()
        try:
            for i, url in enumerate(c["images"], 1):
                url = trans_url(url)
                suffix = ".png" if ".png" in url.lower() else ".jpeg"
                p = d / ("img%d%s" % (i, suffix))
                fetch(url, p)
                mime = "image/png" if suffix == ".png" else "image/jpeg"
                fh = open(p, "rb")
                files.append(("image", (p.name, fh, mime)))
            r = requests.post(
                API + "/v1/images/edits",
                data={
                    "model": MODEL,
                    "prompt": c["prompt"],
                    "size": "%dx%d" % (req_w, req_h),
                    "seed": str(c["seed"]),
                    "generator_device": "cpu",
                    "response_format": "b64_json",
                    "output_format": "png",
                },
                files=files,
                proxies={"http": None, "https": None},
                timeout=1800,
            )
            td = time.time() - t0
            if r.status_code != 200:
                print("FAIL %s http=%d %s" % (cid, r.status_code, r.text[:200]), flush=True)
                record({"caseId": cid, "status": "http_fail", "httpStatus": r.status_code,
                        "error": r.text[:300]})
                fails += 1
                continue
            img_b64 = r.json()["data"][0]["b64_json"]
            raw = base64.b64decode(img_b64)
            img = Image.open(io.BytesIO(raw))
            out = OUT_DIR / (cid + ".png")
            out.write_bytes(raw)
            ok = (img.width, img.height) == (req_w, req_h)
            print("%s %s %dx%d (req %dx%d) %.1fs" % (
                "OK " if ok else "BAD", cid, img.width, img.height, req_w, req_h, td), flush=True)
            record({"caseId": cid, "status": "ok" if ok else "bad_size",
                    "latencyS": round(td, 3), "width": img.width, "height": img.height,
                    "reqWidth": req_w, "reqHeight": req_h})
            if not ok:
                fails += 1
        except Exception as e:
            print("ERR %s: %s" % (cid, e), flush=True)
            record({"caseId": cid, "status": "error", "error": str(e)[:300]})
            fails += 1
        finally:
            for _, f in files:
                f[1].close()
    recs = [json.loads(l) for l in open(REC_PATH) if l.strip()]
    lats = sorted(r["latencyS"] for r in recs if r.get("status") == "ok")
    n_ok = len(lats)
    n_total = len(recs)
    if lats:
        import statistics
        med = statistics.median(lats)
        p90 = lats[int(0.9 * (len(lats) - 1))]
        print("SUMMARY total=%d ok=%d mean=%.2fs median=%.2fs p90=%.2fs min=%.2fs max=%.2fs" % (
            n_total, n_ok, sum(lats) / len(lats), med, p90, lats[0], lats[-1]), flush=True)
    else:
        print("SUMMARY total=%d ok=0" % n_total, flush=True)
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
