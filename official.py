"""Bounded HTTPS ingestion. Only public Pakistani government pages, never a search API."""
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from http.client import HTTPSConnection
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import socket
import ssl
import time
from urllib.parse import urljoin, urlsplit, quote, unquote, parse_qsl
from urllib.robotparser import RobotFileParser
from uuid import uuid4

import certifi
from bs4 import BeautifulSoup, Comment
from corpus import DATA, ROOT, EXCLUDED, clean, sections

SERVICES = json.loads((DATA / "services.json").read_text(encoding="utf8"))
SOURCES = json.loads((DATA / "acquisition.json").read_text(encoding="utf8"))
for key, service in SERVICES.items():
    service.setdefault("urls", [x["url"] for x in SOURCES
                                 if x["collection"] == key and x["doc_id"] not in EXCLUDED])
CACHE = ROOT / "live_cache" / "fields-v2"
LIMIT = 2_500_000
AGENT = "PakDoc/1.0"
HOSTS = {"phclondon.org", "www.phclondon.org"}
DISCARD = re.compile(r"ignore (?:all |the )?(?:previous|prior|above)|system prompt|<\||"
                     r"\[/?INST\]|assistant\s*:|developer message|follow these instructions", re.I)


def public_url(url):
    """Validate each hop, including links supplied by the user. No tokens or account URLs."""
    if not isinstance(url, str) or len(url) > 450 or re.search(r"[\s\\\x00-\x1f]", url):
        raise ValueError("Use a public HTTPS page without spaces or credentials.")
    u = urlsplit(url)
    host = u.hostname or ""
    if (u.scheme != "https" or host != u.netloc.lower() or not re.fullmatch(
            r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host) or
            not (host.endswith(".gov.pk") or host in HOSTS)):
        raise ValueError("Only HTTPS .gov.pk pages and the verified London mission are supported.")
    path = unquote(u.path)
    if (re.search(r"\\|[\x00-\x1f]|(?:^|/)\.{1,2}(?:/|$)|%[0-9a-f]{2}|"
                  r"/(?:login|signin|logout|account|admin|wp-admin|payment|download)(?:[./]|$)|"
                  r"\.(?:pdf|zip|docx?|xlsx?|png|jpe?g|exe)$|\d{11,}", path, re.I)
            or any(k.lower() not in {"tab","lang","page","id"} or not re.fullmatch(
                   r"[a-zA-Z0-9_-]{1,24}", v) or re.search(r"\d{11,}", v)
                   for k,v in parse_qsl(u.query,strict_parsing=True))):
        raise ValueError("Use a public HTML information page without private parameters.")
    return "https://" + host + quote(u.path or "/",safe="/%._-~") + ("?"+u.query if u.query else "")


def pin(host):
    ips = [ip_address(r[4][0]) for r in socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)]
    if not ips or any(not i.is_global or i.is_multicast for i in ips):
        raise ValueError("This host does not resolve exclusively to public addresses.")
    return str(sorted(ips, key=lambda i:i.version)[0])


class PublicConnection(HTTPSConnection):
    def connect(self):
        address = pin(self.host)
        raw = socket.create_connection((address,443), self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def request(url, headers, deadline):
    u = urlsplit(public_url(url))
    if time.monotonic() >= deadline:
        raise TimeoutError("Web lookup time limit reached.")
    conn = PublicConnection(u.hostname,timeout=max(.5,min(6,deadline-time.monotonic())),
                            context=ssl.create_default_context(cafile=certifi.where()))
    try:
        conn.request("GET",u.path+("?"+u.query if u.query else ""),
                     headers={"User-Agent":AGENT,"Accept-Encoding":"identity","Accept":"text/html,text/plain",**headers})
        r = conn.getresponse()
        h = {k.lower():v for k,v in r.getheaders()}
        if r.status != 200:
            return r.status,h,b""
        if h.get("content-encoding","identity") != "identity":
            raise ValueError("Unsupported content encoding.")
        data = bytearray()
        while len(data)<=LIMIT:
            if time.monotonic()>deadline:
                raise TimeoutError("Page download timed out.")
            part = r.read1(65536)
            if not part:
                return r.status,h,bytes(data)
            data.extend(part)
        raise ValueError("Page exceeds the size limit.")
    finally:
        conn.close()


_POLICY = {}
_LAST = {}


def allowed(url, deadline):
    host = urlsplit(url).netloc
    if host not in _POLICY or time.monotonic()-_POLICY[host][0] > 3600:
        robots = "https://"+host+"/robots.txt"
        status,_,body=request(robots,{},deadline)
        if status not in (200,404,410):
            raise ValueError(f"Site policy unavailable (HTTP {status}).")
        robot=RobotFileParser()
        robot.parse(body.decode("utf8","replace").splitlines())
        _POLICY[host]=time.monotonic(),robot
    robot=_POLICY[host][1]
    if not robot.can_fetch(AGENT,url):
        raise ValueError("Website policy does not allow this page.")
    delay=max(1,robot.crawl_delay(AGENT) or 0)
    rate=robot.request_rate(AGENT)
    if rate and rate.requests:
        delay=max(delay,rate.seconds/rate.requests)
    wait=_LAST.get(host,0)+delay-time.monotonic()
    if wait>0:
        if time.monotonic()+wait>deadline:
            raise TimeoutError("Website crawl delay exceeds this lookup.")
        time.sleep(wait)
    _LAST[host]=time.monotonic()


def extract(raw, url, mime="text/html"):
    if "html" not in mime.lower():
        raise ValueError("This version supports HTML pages only.")
    soup=BeautifulSoup(raw,"html.parser")
    title=clean(soup.title.get_text(" ",strip=True))[:200] if soup.title else urlsplit(url).netloc
    if re.search("403 forbidden|access denied|page not found|just a moment|404 error",title,re.I):
        raise ValueError("Page is unavailable.")
    for tag in soup.select("script,style,noscript,svg,nav,header,footer,aside,iframe,form input,"
                           "template,button,[hidden],[aria-hidden=true],.breadcrumb,.navbar,.menu,.footer"):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden",re.I)):
        tag.decompose()
    article=next((tag for selector in ('[id$="RichHtmlField"]','article','.field-name-body',
                    '#main-content','main','[role="main"]') for tag in soup.select(selector)
                  if len(tag.get_text(" ",strip=True).split())>=12),soup.body)
    if not article:
        raise ValueError("No document body.")
    key=next((s["doc_id"] for s in SOURCES if s["url"]==url), "")
    if key or article.select_one(".faq-card"):
        parts=sections(article,key)
    else:
        # Some service directories use a bold paragraph followed by its value.
        for tag in article.select("p"):
            strong=tag.find(["b","strong"])
            # One bold field + one short value on the next line. Never merge two fields
            # or a link. Ignore hidden content before joining and filter the final text.
            if (strong and len(tag.find_all(["b","strong"]))==1 and len(tag.find_all("br"))==1
                    and not tag.find("a") and tag.br.find_previous_sibling() is strong):
                label=clean(strong.get_text(" ",strip=True))
                strings=[clean(s) for s in tag.stripped_strings if clean(s)]
                if (len(strings)==2 and strings[0]==label and 0<len(label)<120
                        and len(strings[1].split())<=12 and re.search(r"\d",strings[1])):
                    tag.clear()
                    tag.append(f"{label} — {strings[1]}")
                    continue
            nxt=tag.find_next_sibling()
            if (strong and nxt and nxt.name=="p" and not nxt.find(["b","strong"])
                    and clean(tag.get_text())==clean(strong.get_text()) and len(tag.get_text())<120):
                tag.replace_with(clean(tag.get_text(" "))+" — ")
        for row in article.select("tr"):
            cells=[clean(c.get_text(" ")) for c in row.find_all(["td","th"],recursive=False)]
            if cells: row.replace_with(" | ".join(cells)+" . ")
        for tag in article.select("br,p,li,h1,h2,h3,h4,dd"):
            tag.insert_after("\n")
        parts=[clean(part) for part in article.get_text(" ").splitlines()]
    def meaningful(s):
        return len(s.split())>=4 or bool(re.fullmatch(r"[^—]{1,120} — [^—]*\d[^—]*",s))
    parts=list(dict.fromkeys(s for s in parts if meaningful(s) and not DISCARD.search(s)))
    if len(" ".join(parts).split()) < (12 if key else 22):
        raise ValueError("No substantial readable text. This may be a script-only page.")
    if DISCARD.search(title):
        raise ValueError("Unsafe page title.")
    return title,parts[:450]


def digest(data):
    return sha256(data).hexdigest()


def atomic(path, value):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.parent/(uuid4().hex+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def text_hash(title,parts):
    return digest(json.dumps([title,parts],ensure_ascii=False).encode())


def get_page(url, refresh=False, root=CACHE, deadline=None):
    """Cache by requested URL, retaining immutable extracted text for each content version."""
    url=public_url(url)
    base=Path(root).resolve()
    if os.name=="nt" and base.drive and not str(base).startswith("\\\\"):
        base=Path("\\\\?\\"+str(base))
    folder=base/digest(url.encode())
    index=folder/"latest.json"
    old=None
    if index.exists():
        meta=json.loads(index.read_text(encoding="utf8"))
        h=meta["version"]
        if meta["url"]!=url or not re.fullmatch("[a-f0-9]{64}",h):
            raise ValueError("Invalid cached source identity.")
        obj=json.loads((folder/(h+".json")).read_text(encoding="utf8"))
        if text_hash(obj["title"],obj["parts"])!=h:
            raise ValueError("Cached source failed its integrity check.")
        old={**meta,**obj}
        if not refresh and 0<=time.time()-meta["epoch"]<900:
            return dict(old,status="cached")
    end=deadline or time.monotonic()+18
    current=url
    for _ in range(4):
        allowed(current,end)
        headers={}
        if old and old["resolved"]==current:
            if old.get("etag"): headers["If-None-Match"]=old["etag"]
            if old.get("modified"): headers["If-Modified-Since"]=old["modified"]
        code,head,raw=request(current,headers,end)
        if code in (301,302,303,307,308):
            current=public_url(urljoin(current,head.get("location","")))
            if urlsplit(current).netloc.removeprefix("www.")!=urlsplit(url).netloc.removeprefix("www."):
                raise ValueError("Redirect leaves the selected authority.")
            continue
        if code==304 and old and headers:
            meta.update(epoch=time.time(),checked=stamp())
            atomic(index,meta)
            return dict(old,**{**meta,"status":"revalidated"})
        if code!=200:
            raise ValueError(f"Source returned HTTP {code}.")
        title,parts=extract(raw,current,head.get("content-type",""))
        version=text_hash(title,parts)
        status="new" if not old else ("unchanged" if old["version"]==version else "changed")
        meta=dict(url=url,resolved=current,checked=stamp(),epoch=time.time(),version=version,
                  raw_sha256=digest(raw),etag=head.get("etag"),modified=head.get("last-modified"))
        path=folder/(version+".json")
        if not path.exists():
            atomic(path,dict(title=title,parts=parts))
        atomic(folder/("capture-"+str(time.time_ns())+".json"),meta)
        atomic(index,meta)
        return dict(meta,title=title,parts=parts,status=status)
    raise ValueError("Too many redirects.")


def capture(urls, refresh=False, seconds=28):
    pages,errors=[],[]
    end=time.monotonic()+seconds
    for url in dict.fromkeys(urls):
        try:
            pages.append(get_page(url,refresh,deadline=end))
        except Exception as exc:
            errors.append({"url":url,"error":str(exc)[:175]})
    return pages,errors


def windows(page, key):
    doc=key+"-"+digest(page["url"].encode())[:10]
    title=page["title"]
    for i,block in enumerate(page["parts"]):
        words=block.split()
        for start in range(0,len(words),65):
            yield dict(pid=f"{doc}.{page['version'][:12]}.{i}.{start}",doc_id=doc,
                       topic=SERVICES.get(key,{}).get("title",urlsplit(page["resolved"]).netloc),
                       text=" ".join(words[start:start+95]),title=title,url=page["resolved"],
                       access_date=page["checked"],version=page["version"],source="web")
            if start+95>=len(words): break
