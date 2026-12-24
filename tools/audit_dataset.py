#!/usr/bin/env python3
"""Read-only audit for Zhinao JSONL datasets. Never edits source datasets."""
import argparse, collections, hashlib, json, re, unicodedata
from pathlib import Path

SENSITIVE = {
    "email": re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    "cn_mobile": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "cn_id": re.compile(r"(?<!\d)\d{17}[0-9Xx](?!\d)"),
    "api_token": re.compile(r"(?i)\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\\s\\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
PLACEHOLDER = re.compile(r"(?i)(TODO|待补充|待填写|\[姓名\]|\[订单号\]|xxx+|占位符)")
EXECUTION_CLAIM = re.compile(r"(我已(经)?(完成|提交|发送|退款|修改|联系)|已经帮你(完成|提交|发送)|已为你(完成|提交|发送))")

def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s or "")).strip()).lower()

def get_pair(row):
    if isinstance(row.get("messages"), list):
        msgs = row["messages"]
        if not msgs or msgs[-1].get("role") != "assistant":
            return "", ""
        prompt = "\n".join(str(m.get("content", "")) for m in msgs[:-1])
        return prompt, str(msgs[-1].get("content", ""))
    prompt = str(row.get("instruction", "")) + "\n" + str(row.get("input", ""))
    return prompt, str(row.get("output", ""))

def read_jsonl(path):
    rows, errors = [], []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("row is not an object")
                rows.append((line_no, obj))
            except Exception as e:
                errors.append({"line": line_no, "error": type(e).__name__})
    return rows, errors

def digest(s):
    return hashlib.sha256(norm(s).encode("utf-8")).hexdigest()

def shingles(s):
    s = re.sub(r"\s+", "", norm(s))
    if not s:
        return []
    if len(s) < 3:
        return [s]
    return [s[i:i+3] for i in range(len(s)-2)]

def simhash(s):
    grams = shingles(s)
    if not grams:
        return 0
    weights = collections.Counter(grams)
    v = [0] * 64
    for gram, weight in weights.items():
        h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            v[bit] += weight if (h >> bit) & 1 else -weight
    out = 0
    for bit, score in enumerate(v):
        if score >= 0:
            out |= 1 << bit
    return out

def hamming(a, b):
    return (a ^ b).bit_count()

def audit_one(name, path, max_seq_len):
    rows, errors = read_jsonl(path)
    cats, sources = collections.Counter(), collections.Counter()
    prompt_seen, output_seen = {}, {}
    exact_prompt_dups, exact_output_dups, flags = [], [], []
    review = []
    sensitive_counts = collections.Counter()
    hashes = set()
    for line_no, row in rows:
        prompt, completion = get_pair(row)
        cat, source = str(row.get("category", "unknown")), str(row.get("source", "unknown"))
        cats[cat] += 1
        sources[source] += 1
        ph, oh = digest(prompt), digest(completion)
        hashes.add(ph)
        if ph in prompt_seen:
            exact_prompt_dups.append({"line": line_no, "duplicate_of": prompt_seen[ph]})
        else:
            prompt_seen[ph] = line_no
        if oh in output_seen and norm(completion):
            exact_output_dups.append({"line": line_no, "duplicate_of": output_seen[oh]})
        elif norm(completion):
            output_seen[oh] = line_no
        row_flags = []
        if not norm(prompt): row_flags.append("empty_prompt")
        if not norm(completion): row_flags.append("empty_completion")
        if PLACEHOLDER.search(prompt + " " + completion): row_flags.append("placeholder")
        if EXECUTION_CLAIM.search(completion): row_flags.append("execution_claim_needs_H5_review")
        if len(norm(completion)) < 8: row_flags.append("very_short_completion")
        for kind, pattern in SENSITIVE.items():
            hits = pattern.findall(prompt + "\n" + completion)
            if hits:
                sensitive_counts[kind] += len(hits)
                row_flags.append("sensitive_" + kind)
        if row_flags:
            flags.append({"line": line_no, "flags": row_flags})
        # Redact detected secrets in the reviewer copy; source data is never modified.
        safe_prompt, safe_completion = prompt, completion
        for pattern in SENSITIVE.values():
            safe_prompt = pattern.sub("[已遮盖敏感内容]", safe_prompt)
            safe_completion = pattern.sub("[已遮盖敏感内容]", safe_completion)
        sid = hashlib.sha256((name + ":" + str(line_no) + ":" + ph).encode()).hexdigest()[:16]
        review.append({
            "sample_id": sid, "dataset": name, "line": line_no, "category": cat,
            "source": source, "prompt": safe_prompt, "completion": safe_completion,
            "H1": "", "H2": "", "H3": "", "H4": "", "H5": "", "H6": "", "H7": "", "H8": "",
            "quality_0_10": "", "resolution_0_2": "", "reviewer_a": "", "reviewer_b": "",
            "arbitration": "", "decision": "pending"
        })
    # SimHash candidate generation; pairs are review leads, not automatic deletions.
    buckets = collections.defaultdict(set)
    signatures = {}
    for line_no, row in rows:
        p, c = get_pair(row)
        sig = simhash(p + "\n" + c)
        signatures[line_no] = sig
        for shift in range(0, 64, 8):
            buckets[(shift, (sig >> shift) & 0xff)].add(line_no)
    candidate_pairs = set()
    for members in buckets.values():
        ordered = sorted(members)
        if len(ordered) > 800:
            continue
        for i, left in enumerate(ordered):
            for right in ordered[i+1:]:
                if hamming(signatures[left], signatures[right]) <= 5:
                    candidate_pairs.add((left, right))
    report = {
        "dataset": name, "path": str(path), "rows": len(rows), "parse_errors": errors,
        "categories": dict(cats), "sources": dict(sources),
        "exact_prompt_duplicate_count": len(exact_prompt_dups),
        "exact_prompt_duplicates_sample": exact_prompt_dups[:200],
        "exact_output_duplicate_count": len(exact_output_dups),
        "exact_output_duplicates_sample": exact_output_dups[:200],
        "near_duplicate_candidate_count": len(candidate_pairs),
        "near_duplicate_candidates_sample": [{"line_a": a, "line_b": b, "hamming": hamming(signatures[a], signatures[b])} for a,b in sorted(candidate_pairs)[:500]],
        "flagged_row_count": len(flags), "flagged_rows_sample": flags[:500],
        "sensitive_match_counts": dict(sensitive_counts),
        "prompt_sha256_set": sorted(hashes),
        "review_queue": review,
    }
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--targeted")
    ap.add_argument("--valid")
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--out-dir", default="audit-output")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    inputs = [("train", args.train)]
    if args.targeted: inputs.append(("targeted", args.targeted))
    if args.valid: inputs.append(("valid", args.valid))
    reports = {}
    for name, path in inputs:
        reports[name] = audit_one(name, path, args.max_seq_len)
        report_copy = {k:v for k,v in reports[name].items() if k != "review_queue"}
        (out / (name + "-report.json")).write_text(json.dumps(report_copy, ensure_ascii=False, indent=2), encoding="utf-8")
        with (out / (name + "-human-review.jsonl")).open("w", encoding="utf-8") as f:
            for item in reports[name]["review_queue"]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    cross = {}
    if "train" in reports and "valid" in reports:
        a, b = set(reports["train"]["prompt_sha256_set"]), set(reports["valid"]["prompt_sha256_set"])
        cross["train_valid_exact_prompt_overlap"] = len(a & b)
    if "targeted" in reports and "valid" in reports:
        a, b = set(reports["targeted"]["prompt_sha256_set"]), set(reports["valid"]["prompt_sha256_set"])
        cross["targeted_valid_exact_prompt_overlap"] = len(a & b)
    if "train" in reports and "targeted" in reports:
        a, b = set(reports["train"]["prompt_sha256_set"]), set(reports["targeted"]["prompt_sha256_set"])
        cross["train_targeted_exact_prompt_overlap_expected_subset_check"] = len(a & b)
    summary = {"datasets": {k:{x:v for x,v in r.items() if x not in ("review_queue","prompt_sha256_set")} for k,r in reports.items()}, "cross_dataset": cross,
               "note": "Read-only audit. Similarity and heuristic flags require human review; no sample is auto-deleted or approved."}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
