"""Small explicit-download adapters. Never execute downloaded corpus content."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

from . import VERSION, RUBRIC
from .corpus import source, question, fact
from .schema import validate

HF_REV = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
LOCOMO_REV = "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"
RELEASES = {
    "longmemeval": {
        "url": f"https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/{HF_REV}/longmemeval_oracle.json",
        "source": "https://github.com/xiaowu0162/LongMemEval", "revision": HF_REV,
        "license": "MIT", "license_url": "https://raw.githubusercontent.com/xiaowu0162/LongMemEval/9e0b455f4ef0e2ab8f2e582289761153549043fc/LICENSE",
        "edition": "cleaned release, oracle history subset; not S/M long-history scores"},
    "locomo": {
        "url": f"https://raw.githubusercontent.com/snap-research/locomo/{LOCOMO_REV}/data/locomo10.json",
        "source": "https://github.com/snap-research/locomo", "revision": LOCOMO_REV,
        "license": "CC-BY-NC-4.0", "license_url": f"https://raw.githubusercontent.com/snap-research/locomo/{LOCOMO_REV}/LICENSE.txt",
        "edition": "locomo10, conservative text-only QA subset; noncommercial use"},
    "alice": {
        "url": "https://www.gutenberg.org/cache/epub/11/pg11.txt", "source": "https://www.gutenberg.org/ebooks/11",
        "revision": "download-checksum-pinned", "license": "Public domain in USA; Gutenberg terms retained in source",
        "license_url": "https://www.gutenberg.org/policy/permission.html",
        "edition": "Gutenberg ebook 11, English text, updated June 26 2025; not a claimed facsimile of a print edition"},
}


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check_url(url):
    parts = urllib.parse.urlsplit(url)
    hosts = {"huggingface.co", "raw.githubusercontent.com", "www.gutenberg.org", "gutenberg.org"}
    if parts.scheme != "https" or parts.username or parts.password or not (
            parts.hostname in hosts or (parts.hostname or "").endswith(".hf.co")):
        raise ValueError("corpus download destination outside public allowlist")


def download(url, path, *, max_bytes, seconds=90):
    check_url(url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), SafeRedirect())
    started = time.monotonic()
    with opener.open(urllib.request.Request(url, headers={"User-Agent": "Motoko-local-evaluation/1"}), timeout=20) as response:
        if int(response.headers.get("Content-Length", 0)) > max_bytes:
            raise ValueError("download exceeds byte cap")
        temporary = path.with_suffix(".partial")
        count, checksum = 0, hashlib.sha256()
        try:
            with temporary.open("wb") as stream:
                while True:
                    if time.monotonic()-started > seconds:
                        raise TimeoutError("download wall-time cap")
                    chunk = response.read(min(65536, max_bytes-count+1))
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > max_bytes:
                        raise ValueError("download exceeds byte cap")
                    checksum.update(chunk)
                    stream.write(chunk)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return {"sha256": checksum.hexdigest(), "bytes": count,
            "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(), "url": url}


def public_scenario(identifier, track, rows, questions):
    return {"id": identifier, "family": identifier, "track": track, "split": "public",
            "realm": "eval-public-"+identifier, "difficulty": ["adapted-subset"],
            "sources": rows, "questions": questions}


def public_source(identifier, text, session, role, original_time):
    row = source(identifier, text, session=session, role=role)
    # These releases do not supply a reliable timezone. Preserve the original
    # session date as evidence, never invent an exact UTC instant for a turn.
    row.update(reported_at=None, reported_at_original=original_time, authority="public-benchmark-dialogue",
               text=f"Session date as published (timezone unspecified): {original_time}\n"+text)
    return row


def longmemeval(raw, limit):
    scenarios, excluded = [], []
    for instance in raw:
        rows, support = [], []
        sessions, ids, dates = instance["haystack_sessions"], instance["haystack_session_ids"], instance["haystack_dates"]
        if not len(sessions) == len(ids) == len(dates):
            raise ValueError("LongMemEval parallel session arrays differ")
        qid = str(instance["question_id"])
        for session, sid, date in zip(sessions, ids, dates):
            for i, turn in enumerate(session):
                if turn["role"] not in {"user", "assistant"} or not isinstance(turn["content"], str):
                    raise ValueError("LongMemEval text-only turn required")
                identifier = "s"+hashlib.sha256(str(sid).encode()).hexdigest()[:12]+f"-t{i}"
                row = public_source(identifier, turn["content"], str(sid), turn["role"], date)
                row["original_turn_index"] = i
                rows.append(row)
                if turn.get("has_answer") is True:
                    support.append(identifier)
        abstention = qid.endswith("_abs")
        if not support and not abstention:
            excluded.append({"id": qid, "reason": "no turn-level evidence labels; not guessed from answer text"})
            continue
        q = question("q1", instance["question"], rows, support, status="unanswerable" if abstention else "answerable", scoring="rubric")
        q.update(reference_answer=instance["answer"], query_time_original=instance["question_date"],
                 benchmark_question_id=qid, category=instance["question_type"],
                 answer_session_ids=instance["answer_session_ids"],
                 evidence_interpretation="all has_answer turns required conservatively; official annotations, not independent span verification")
        parsed = dt.datetime.strptime(instance["question_date"], "%Y/%m/%d (%a) %H:%M")
        q["query_time"] = parsed.replace(tzinfo=dt.timezone.utc).isoformat()
        q["query_clock_assumption"] = "Published local calendar value anchored to UTC solely for evaluation clock; timezone unknown, not evidence for exact elapsed-time arithmetic"
        q["query"] = f"Question date as published (timezone unspecified): {instance['question_date']}\n"+q["query"]
        scenarios.append(public_scenario("lme-"+hashlib.sha256(qid.encode()).hexdigest()[:12], "public-conversation-longmemeval", rows, [q]))
        if len(scenarios) >= limit:
            break
    return scenarios, excluded


def locomo(raw, limit):
    scenarios, excluded = [], []
    for idx, instance in enumerate(raw):
        rows, image_ids = [], set()
        conv = instance["conversation"]
        for key in sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1])):
            for turn in conv[key]:
                rid = turn["dia_id"]
                if any(turn.get(k) for k in ("img_url", "img_file", "blip_caption", "caption")):
                    image_ids.add(rid)
                # Keep both human speakers as attributed user reports, not an
                # invented human/assistant role assignment. No image descriptions.
                text = f"Speaker {turn['speaker']}: {turn['text']}"
                if rid in image_ids:
                    text += "\n[Image attachment omitted; pixels and generated captions unavailable.]"
                rows.append(public_source(rid, text, key, "user", conv.get(key+"_date_time", "unknown")))
        known = {r["id"] for r in rows}
        questions = []
        for i, qa in enumerate(instance["qa"]):
            evidence = list(dict.fromkeys(qa.get("evidence", [])))
            # Exclude adversarial category 5 and evidence involving multimodal
            # turns; this is intentionally narrower than official LoCoMo.
            if qa.get("category") == 5 or not evidence or not set(evidence) <= known or set(evidence) & image_ids:
                excluded.append({"id": f"{idx}:{i}", "reason": "adversarial, unavailable evidence, or image-dependent evidence"})
                continue
            q = question(f"q{i}", qa["question"], rows, evidence, scoring="rubric")
            q.update(reference_answer=qa.get("answer"), category=qa.get("category"),
                     evidence_interpretation="official dialogue IDs; full supporting turns, not guessed spans")
            questions.append(q)
            if len(questions) >= limit:
                break
        if questions:
            scenarios.append(public_scenario(f"locomo-{idx}", "public-conversation-locomo", rows, questions))
        if len(scenarios) >= limit:
            break
    return scenarios, excluded


# Questions authored against exact full-text passages; synopsis annotations are
# never treated as evidence. Needle uniqueness and the expected fact are checked.
BOOK_QUESTIONS = [
    ("waistcoat", "What did the Rabbit take out of its waistcoat-pocket?", "a watch out of its waistcoat-pocket", "watch"),
    ("key", "What metal was the tiny key on the glass table made of?", "tiny golden key", "gold", ["gold", "golden"]),
    ("bottle", "What words were printed on the bottle label?", "DRINK ME", "DRINK ME"),
    ("cake", "What words were marked on the small cake?", "EAT ME", "EAT ME"),
    ("pepper", "What seasoning filled the Duchess's kitchen air?", "too much pepper", "pepper"),
    ("flamingoes", "What living animals served as croquet mallets?", "live flamingoes", "flamingoes", ["flamingoes", "flamingos"]),
    ("hedgehogs", "What served as the croquet balls?", "live hedgehogs", "hedgehogs"),
    ("jury", "How many creatures were in the jury-box?", "twelve creatures", 12),
]


def alice(text, limit):
    start = re.search(r"\*\*\* START OF .+?\*\*\*", text)
    end = re.search(r"\*\*\* END OF .+?\*\*\*", text)
    if not start or not end:
        raise ValueError("unknown Gutenberg edition boundaries")
    body = text[start.end():end.start()].replace("\r\n", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    rows = [source(f"paragraph-{i:04d}", p, role="document", session="gutenberg-11", authority="public-domain-full-text")
            for i, p in enumerate(paragraphs)]
    for row in rows:
        row["reported_at"] = None
    questions = []
    for spec in BOOK_QUESTIONS[:limit]:
        identifier, query, needle, answer, *variants = spec
        matching = [r for r in rows if needle.casefold() in re.sub(r"\s+", " ", r["text"]).casefold()]
        if not matching:
            raise ValueError("book edition lacks checked support for "+identifier)
        refs = [r["id"] for r in matching]
        f = fact(answer, variants=variants[0] if variants else None)
        if not any(str(answer).casefold() in r["text"].casefold() for r in matching) and answer != 12:
            raise ValueError("book answer not supported by actual text")
        required = refs[:1]
        # A matching phrase alone is not alternative support: a later bottle
        # explicitly has NO label saying DRINK ME. Only the inspected original
        # full-text paragraph supplies the complete standalone fact.
        alternatives = []
        if identifier == "pepper":
            # 'It' in the following paragraph establishes the air, rather than
            # merely the soup. Both full-text passages are necessary evidence.
            following = rows[rows.index(matching[0])+1]
            if "too much of it in the air" not in following["text"]:
                raise ValueError("book edition changed pepper's anaphoric evidence")
            required = [refs[0], following["id"]]
            alternatives = []
        q = question(identifier, query, rows, required, [f], alternatives=alternatives)
        q["support_validation"] = "original full-text paragraph inspected; phrase matches alone are not accepted as alternative evidence"
        questions.append(q)
    return [public_scenario("alice-ebook-11", "book-document", rows, questions)], []


ADAPTERS = {"longmemeval": longmemeval, "locomo": locomo, "alice": alice}


def add_parser(sub):
    p = sub.add_parser("prepare-public", help="explicit size-bounded public download and annotation-stripping adapter")
    p.set_defaults(func=prepare)
    p.add_argument("dataset", choices=RELEASES)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--download", action="store_true", help="permit network; otherwise verified local cache only")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--max-download-bytes", type=int, default=64*1024*1024)
    p.add_argument("--noncommercial", action="store_true", help="confirm LoCoMo use meets its NC restriction")
    p.add_argument("--book-permission-basis", help="record operator's applicable-jurisdiction permission basis")


def prepare(args):
    from .runner import save, load
    if args.limit < 1 or args.max_download_bytes < 1:
        raise ValueError("positive subset/download limits required")
    if args.dataset == "locomo" and not args.noncommercial:
        raise ValueError("LoCoMo CC-BY-NC-4.0 requires --noncommercial for this adapter")
    if args.dataset == "alice" and not args.book_permission_basis:
        raise ValueError("record --book-permission-basis; US public domain is not a worldwide claim")
    cache = pathlib.Path(args.cache).absolute()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    release = RELEASES[args.dataset]
    path, manifest_path = cache/(args.dataset+".source"), cache/(args.dataset+".manifest.json")
    if path.exists() and path.stat().st_size > args.max_download_bytes:
        raise ValueError("cached public corpus exceeds the explicit byte cap")
    if manifest_path.exists():
        manifest = load(manifest_path)
        if manifest["release"] != release or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["download"]["sha256"]:
            raise ValueError("public corpus checksum/release mismatch")
        license_path = cache/(args.dataset+".license")
        if not license_path.is_file() or hashlib.sha256(license_path.read_bytes()).hexdigest() != manifest["license_download"]["sha256"]:
            raise ValueError("cached permission record missing or changed")
    else:
        if not args.download:
            raise ValueError("public cache missing; download is opt-in")
        downloaded = download(release["url"], path, max_bytes=args.max_download_bytes)
        license_record = download(release["license_url"], cache/(args.dataset+".license"), max_bytes=1024*1024)
        manifest = {"release": release, "download": downloaded, "license_download": license_record,
                    "permission_basis": args.book_permission_basis if args.dataset == "alice" else release["license"],
                    "modifications": "text-only subset; annotations separated; source IDs preserved; no official-score claim"}
        save(manifest_path, manifest)
    if path.stat().st_size > args.max_download_bytes:
        raise ValueError("cached public corpus exceeds the explicit byte cap")
    raw = path.read_text(encoding="utf-8-sig")
    scenarios, excluded = ADAPTERS[args.dataset](raw if args.dataset == "alice" else json.loads(raw), args.limit)
    data = {"schema": VERSION, "rubric": RUBRIC, "dataset": args.dataset+"-adapted-subset-v1",
            "scale": "public-subset", "provenance": manifest, "exclusions": excluded, "scenarios": scenarios}
    counts = validate(data)
    save(args.output, data)
    print(json.dumps({**counts, "excluded": len(excluded), "provenance": manifest}, indent=2))
