#!/usr/bin/env python3
"""Negative control: equal prefix lengths are not enough for safe cache reuse."""
import argparse
import copy
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmark import token_block, last_logits, cache_len, PREFIX_PARAGRAPHS, SUFFIXES


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--revision",required=True)
    p.add_argument("--output",type=Path,default=Path("cache-safety.json"))
    args=p.parse_args()
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float32,
        attn_implementation="sdpa", use_safetensors=True, trust_remote_code=False).eval()
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision,
                                           trust_remote_code=False)
    prefix=token_block(tokenizer,PREFIX_PARAGRAPHS[0],128)
    alternate=token_block(tokenizer,PREFIX_PARAGRAPHS[1],128)
    suffix=token_block(tokenizer,SUFFIXES[0],64)
    assert not torch.equal(prefix,alternate)
    reference,_=last_logits(model,torch.cat((prefix,suffix),dim=1))
    _,prefix_cache=last_logits(model,prefix)
    _,alternate_cache=last_logits(model,alternate)
    hit,_=last_logits(model,suffix,copy.deepcopy(prefix_cache))
    invalid,_=last_logits(model,suffix,copy.deepcopy(alternate_cache))
    torch.testing.assert_close(reference,hit,rtol=1e-3,atol=2e-3)
    assert cache_len(prefix_cache)==cache_len(alternate_cache)==128
    invalid_delta=float((reference-invalid).abs().max())
    assert invalid_delta > 0.002, "negative control did not distinguish wrong prefix"
    value={"model_id":args.model,"revision":args.revision,"prefix_tokens":128,
           "suffix_tokens":64,"different_prefix_token_count":int((prefix!=alternate).sum()),
           "correct_prefix_max_logit_abs_error":float((reference-hit).abs().max()),
           "wrong_prefix_max_logit_abs_error":invalid_delta,
           "top1_correct_prefix_matches":bool(torch.equal(reference.argmax(-1),hit.argmax(-1))),
           "top1_wrong_prefix_matches":bool(torch.equal(reference.argmax(-1),invalid.argmax(-1)))}
    args.output.write_text(json.dumps(value,indent=2)+"\n")
    print(json.dumps(value,indent=2))


if __name__=="__main__":
    main()
