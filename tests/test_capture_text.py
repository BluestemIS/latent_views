"""Token texts: how each generated token's text is recorded. CPU only: needs the cached tokenizer, not the GPU."""
import pytest

from latent_views.capture import token_texts


@pytest.mark.parametrize("text", ["Hi 🙂 there 🎉!", "naïve café 😀😀", "東京の天気"])
def test_token_texts_keep_split_characters_whole(text):
    """Characters split over tokens (🎉 is three byte-level tokens) belong to the token that completes them: no
    replacement characters, and the texts still join to the decoded sequence. Needs only the cached tokenizer."""
    from transformers import AutoTokenizer
    from llm_common.runtime import resolve_snapshot
    try:
        tok = AutoTokenizer.from_pretrained(resolve_snapshot("unsloth/Qwen3.5-2B"))
    except FileNotFoundError:
        pytest.skip("the Qwen3.5-2B tokenizer is not cached")
    ids = tok.encode(text, add_special_tokens=False)
    texts = token_texts(tok, ids)
    assert "".join(texts) == tok.decode(ids) and "�" not in "".join(texts)
    if "🎉" in text:
        assert any(len(tok.decode([i])) and "�" in tok.decode([i]) for i in ids)  # the case being fixed
        assert "🎉" in texts
