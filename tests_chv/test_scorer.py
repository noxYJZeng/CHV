import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from chv.scorer import DeltaScorer  # noqa: E402

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"


@pytest.fixture(scope="module")
def scorer():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TINY)
        model = transformers.AutoModelForCausalLM.from_pretrained(TINY)
    except Exception as e:  # offline
        pytest.skip(f"tiny model unavailable: {e}")
    tok.chat_template = TEMPLATE
    return DeltaScorer(model, tok, chat_template_kwargs={}, batch_size=3)


def _reference_mean_logprob(scorer, obs, resp):
    p = scorer._prompt_ids(obs)
    r, m, _ = scorer._response_ids_and_mask(resp)
    ids = torch.tensor([p + r])
    with torch.no_grad():
        logp = torch.log_softmax(scorer.model(input_ids=ids).logits[0, :-1].float(), -1)
    lps = [logp[len(p) - 1 + i, tok].item() for i, tok in enumerate(r)]
    return float(np.mean([lp for lp, keep in zip(lps, m) if keep]))


def test_batched_logprobs_match_unbatched(scorer):
    obs = ["Your question: who?\nNow it's your turn to respond.", "Your question: where is it?\nNow it's your turn."]
    resps = ["<think>a</think><search>first query</search>", "<think>bb</think><answer>Paris</answer>",
             "<think>no action</think>"]
    pairs = [(o, r) for o in obs for r in resps]
    got = scorer.mean_logprobs([o for o, _ in pairs], [r for _, r in pairs])
    ref = [_reference_mean_logprob(scorer, o, r) for o, r in pairs]
    assert np.allclose(got, ref, atol=1e-4)


def test_mask_covers_only_query(scorer):
    ids, mask, ok = scorer._response_ids_and_mask("<think>x</think><search>alpha beta</search>")
    text = scorer.tok.decode([i for i, k in zip(ids, mask) if k])
    assert ok and "alpha" in text and "think" not in text


def test_deltas_shape(scorer):
    d = scorer.deltas("Your question: who?\nNow it's your turn to respond.",
                      ["<search>a</search>", "<search>b c</search>", "<answer>x</answer>"], "Search the title first.")
    assert d.shape == (3,) and np.all(np.isfinite(d))
