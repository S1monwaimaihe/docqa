import json

import httpx

payload = {"question": "T-081 非预瞄穿点双架三架 runboost 这页主要讲了什么？"}
url = "http://127.0.0.1:8000/ask/stream"
with httpx.stream("POST", url, json=payload, timeout=120) as r:
    print("status:", r.status_code, "| content-type:", r.headers.get("content-type"))
    for line in r.iter_lines():
        if line:
            print(line)
