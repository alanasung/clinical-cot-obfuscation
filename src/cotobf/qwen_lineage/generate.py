"""Batched sampling that drops finished rows, with one LoRA adapter (or the base model) per row."""
import torch

BASE = "__base__"


@torch.no_grad()
def generate(model, tok, prompts, adapters=None, max_new_tokens=640, temperature=0.0, seed=0):
    """Return the decoded completions. temperature 0 is greedy; otherwise plain temperature sampling
    (no top-k or top-p). `adapters` names the peft adapter for each row; None runs `model` as it is."""
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    n = ids.shape[0]
    gen = torch.Generator().manual_seed(seed)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    out = [[] for _ in range(n)]
    live = torch.arange(n)
    names = list(adapters) if adapters is not None else None
    kw = {"adapter_names": names} if names is not None else {}
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    res = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, **kw)
    cache, logits = res.past_key_values, res.logits[:, -1].float()
    next_pos = pos[:, -1:] + 1
    for _ in range(max_new_tokens):
        if temperature > 0:
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen)[:, 0]
        else:
            nxt = logits.argmax(-1)
        keep = []
        for j, t in enumerate(nxt.tolist()):
            if t in eos:
                continue
            out[live[j]].append(t)
            keep.append(j)
        if not keep:
            break
        if len(keep) < len(live):
            k = torch.tensor(keep)
            cache.batch_select_indices(k)
            live, mask, nxt, next_pos = live[k], mask[k], nxt[k], next_pos[k]
            if names is not None:
                names = [names[j] for j in keep]
                kw = {"adapter_names": names}
        mask = torch.cat([mask, torch.ones(len(live), 1, dtype=mask.dtype)], 1)
        res = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=next_pos, past_key_values=cache,
                    use_cache=True, **kw)
        cache, logits = res.past_key_values, res.logits[:, -1].float()
        next_pos = next_pos + 1
    return [tok.decode(o, skip_special_tokens=True) for o in out]
