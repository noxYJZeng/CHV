import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from chv.logprobs import response_logprobs  # noqa: E402

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def test_matches_full_logits_with_and_without_adapter():
    try:
        base = transformers.AutoModelForCausalLM.from_pretrained(TINY)
    except Exception as e:
        pytest.skip(f"tiny model unavailable: {e}")
    torch.manual_seed(0)
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, target_modules="all-linear", task_type="CAUSAL_LM"))
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.5)  # make the adapter matter
    prompts, resps = [[5, 6, 7, 8, 9], [3, 4]], [[10, 11, 12], [13, 14, 15, 16, 17]]

    def full(m):
        out = []
        for p, r in zip(prompts, resps):
            ids = torch.tensor([p + r])
            lp = torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1)
            out.append(torch.stack([lp[len(p) - 1 + i, t] for i, t in enumerate(r)]))
        return out

    with torch.no_grad():
        for got, ref in zip(response_logprobs(model, prompts, resps, 0), full(model)):
            assert torch.allclose(got, ref, atol=1e-5)
        with model.disable_adapter():
            a = response_logprobs(model, prompts, resps, 0)
            for got, ref in zip(a, full(model)):
                assert torch.allclose(got, ref, atol=1e-5)
        assert not torch.allclose(a[0], response_logprobs(model, prompts, resps, 0)[0])  # adapter on != off
