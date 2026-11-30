#!/usr/bin/env python3
"""Read-only audit of the local inference arm; makes no model calls."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def main():
    output=ROOT/"local_qwen"
    manifest=json.loads((output/"manifest.json").read_text())
    freeze=json.loads((ROOT/"FREEZE.json").read_text())
    questions=[json.loads(line) for line in (ROOT/"questions.jsonl").read_text().splitlines()]
    records=[json.loads(line) for line in (output/"records.jsonl").read_text().splitlines()]
    checks={}
    def require(name,value):
        checks[name]=bool(value)
        if not value:
            raise AssertionError(name)
    require("collection_complete",manifest["status"]=="complete")
    require("128_records",len(records)==len(questions)==128)
    require("128_unique_question_ids",len({r["question_id"] for r in records})==128)
    require("records_hash",sha(output/"records.jsonl")==manifest["records_sha256"])
    require("freeze_hash",sha(ROOT/"FREEZE.json")==manifest["binding"]["freeze_sha256"])
    require("bound_runner",sha(ROOT/"run_local_qwen.py")==freeze["files"]["run_local_qwen.py"]["sha256"]==manifest["runner_sha256"])
    require("bound_questions",sha(ROOT/"questions.jsonl")==freeze["files"]["questions.jsonl"]["sha256"]==manifest["binding"]["questions_sha256"])
    require("bound_roster",sha(ROOT/"endpoints.json")==freeze["files"]["endpoints.json"]["sha256"]==manifest["binding"]["endpoints_sha256"])
    require("no_training_or_adapter",manifest["training_updates"]==0 and manifest["trainable_parameters"]==0 and manifest["adapters"] is None)
    require("pinned_model",manifest["model_id"]=="Qwen/Qwen2.5-0.5B-Instruct" and manifest["revision"]=="7ae557604adf67be50417f59c2c2f167def9a775")
    require("record_order_and_prompt_identity",all((r["question_id"],r["prompt"],r["gold"])==(q["question_id"],q["prompt"],q["gold"]) for r,q in zip(records,questions)))
    require("common_semantic_request",all(r["request_json"]=={"messages":[{"role":"user","content":q["prompt"]}],"temperature":0,"max_tokens":256} for r,q in zip(records,questions)))
    require("local_greedy_budget",all(r["request"]["generation"]["do_sample"] is False and r["request"]["generation"]["max_new_tokens"]==256 for r in records))
    require("one_successful_attempt_per_question",all(r["status"]=="ok" and r["attempt"]==1 for r in records))
    require("raw_token_usage",all(r["completion_tokens"]==len(r["raw_response"]["generated_token_ids"])==r["raw_response"]["usage"]["completion_tokens"] for r in records))
    require("input_token_usage",all(r["prompt_tokens"]==len(r["request"]["input_ids"])==len(r["request"]["attention_mask"]) for r in records))
    require("raw_text_identity",all(r["text"]==r["raw_response"]["text"] for r in records))
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    from transformers import AutoTokenizer
    cache=Path("/home/agent/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots")/manifest["revision"]
    tokenizer=AutoTokenizer.from_pretrained(str(cache),local_files_only=True,trust_remote_code=False)
    require("independent_token_decode",all(tokenizer.decode(r["raw_response"]["generated_token_ids"],skip_special_tokens=True)==r["text"] and tokenizer.decode(r["raw_response"]["generated_token_ids"],skip_special_tokens=False)==r["raw_response"]["text_with_special_tokens"] for r in records))
    require("independent_input_tokenization",all(tokenizer(r["request"]["rendered_prompt"],add_special_tokens=False)["input_ids"]==r["request"]["input_ids"] for r in records))
    require("cache_bytes_unchanged",all(sha(cache/name)==entry["sha256"] for name,entry in manifest["cached_files"].items()))
    require("completion_status",all(r["truncated"]==(r["completion_tokens"]>=256) and (r["finish_reason"]=="length" if r["truncated"] else r["finish_reason"]=="eos" and r["raw_response"]["generated_token_ids"][-1] in r["raw_response"]["eos_token_ids"]) for r in records))
    require("nonnegative_timings",all(r["elapsed_seconds"]>=0 for r in records))
    result={"status":"passed","model_calls_in_audit":0,"checks":checks,
            "records":len(records),"endpoint_id":manifest["endpoint_id"],
            "prompt_tokens":sum(r["prompt_tokens"] for r in records),
            "completion_tokens":sum(r["completion_tokens"] for r in records),
            "censored_count":sum(r["truncated"] for r in records),
            "generation_seconds":sum(r["elapsed_seconds"] for r in records),
            "records_sha256":manifest["records_sha256"]}
    (output/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
