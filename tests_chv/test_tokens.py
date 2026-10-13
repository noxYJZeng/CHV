import pytest

transformers = pytest.importorskip("transformers")

from chv.tokens import chat_prompt_ids  # noqa: E402

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"


def test_left_truncation_keeps_the_end():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TINY)
    except Exception as e:
        pytest.skip(f"tiny tokenizer unavailable: {e}")
    tok.chat_template = TEMPLATE
    text = " ".join(f"word{i}" for i in range(500))
    full = chat_prompt_ids(tok, text, None, {})
    cut = chat_prompt_ids(tok, text, 64, {})
    assert len(full) > 64 and len(cut) == 64 and cut == full[-64:]
    assert chat_prompt_ids(tok, "short", 64, {}) == chat_prompt_ids(tok, "short", None, {})
