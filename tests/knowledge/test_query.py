import asyncio
import json

import pytest
from langchain_core.runnables import RunnableLambda

from app.knowledge.query import RewriteResult, Synonyms, build_rewriter, category_filter

GROUPS = {
    "groups": [
        ["postage", "shipping fee", "delivery charge"],
        ["refund", "money back"],
    ]
}


@pytest.fixture
def synonyms(tmp_path):
    path = tmp_path / "synonyms.json"
    path.write_text(json.dumps(GROUPS), encoding="utf-8")
    return Synonyms.load(path)


def test_synonym_expand_single_and_phrase(synonyms):
    out = synonyms.expand("how much is postage")
    assert out == "how much is postage shipping fee delivery charge"
    back = synonyms.expand("Shipping fee?")
    assert back == "Shipping fee? postage delivery charge"
    assert "postage" in back


def test_synonym_expand_no_hit_returns_input(synonyms):
    assert synonyms.expand("Is the K8 waterproof?") == "Is the K8 waterproof?"


def test_synonym_phrase_needs_whole_words(synonyms):
    assert synonyms.expand("refunded money backing") == "refunded money backing"


def test_synonym_expand_dedupes_across_groups(synonyms):
    out = synonyms.expand("postage and shipping fee refund")
    assert out.split(" ").count("postage") == 1
    assert out.endswith("delivery charge money back")


def test_synonyms_missing_file_is_empty(tmp_path, caplog):
    syn = Synonyms.load(tmp_path / "nope.json")
    assert syn.expand("postage") == "postage"
    assert "synonym" in caplog.text.lower()


def test_category_filter_values():
    assert category_filter(None) is None
    assert category_filter("electronics") == 'product_category in ["electronics", "general"]'
    assert category_filter("apparel") == 'product_category in ["apparel", "general"]'
    assert category_filter("general") == 'product_category in ["general"]'


@pytest.mark.parametrize("bad", ["toys", 'electronics" or 1==1', ""])
def test_category_filter_rejects_unknown(bad):
    with pytest.raises(ValueError):
        category_filter(bad)


class FakeStructuredModel:
    def __init__(self, result=None, error: Exception | None = None):
        self.result, self.error = result, error
        self.seen: list[str] = []
        self.schema = None
        self.method = None

    def with_structured_output(self, schema, method=None):
        self.schema, self.method = schema, method

        def run(prompt_value):
            self.seen.append(prompt_value.to_string())
            if self.error:
                raise self.error
            return self.result

        return RunnableLambda(run)


async def test_rewriter_returns_standard_question():
    model = FakeStructuredModel(RewriteResult(standard_question="What are the delivery charges?"))
    rewrite = build_rewriter(model, "function_calling", timeout=5)
    assert await rewrite("my parcel thing cost how much??") == "What are the delivery charges?"
    assert model.schema is RewriteResult and model.method == "function_calling"
    assert "my parcel thing cost how much??" in model.seen[0]


async def test_rewriter_falls_back_on_error(caplog):
    rewrite = build_rewriter(FakeStructuredModel(error=RuntimeError("upstream boom")), "json_schema", timeout=5)
    assert await rewrite("where is my stuff") == "where is my stuff"
    assert "rewrite" in caplog.text.lower()


@pytest.mark.parametrize("result", [RewriteResult(standard_question="   "), RewriteResult(standard_question="x" * 301)])
async def test_rewriter_falls_back_on_empty_or_too_long(result):
    rewrite = build_rewriter(FakeStructuredModel(result), "json_schema", timeout=5)
    assert await rewrite("original question") == "original question"


async def test_rewriter_falls_back_on_timeout(caplog):
    class SlowModel:
        def with_structured_output(self, schema, method=None):
            async def run(_):
                await asyncio.sleep(1)
                return RewriteResult(standard_question="too late")

            return RunnableLambda(run)

    rewrite = build_rewriter(SlowModel(), "json_schema", timeout=0.05)
    with caplog.at_level("WARNING", logger="app.knowledge.query"):
        assert await rewrite("where is my stuff") == "where is my stuff"
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warned) == 1 and warned[0].startswith("query rewrite")


async def test_rewriter_falls_back_on_wrong_result_type():
    rewrite = build_rewriter(FakeStructuredModel(result=None), "json_schema", timeout=5)
    assert await rewrite("original question") == "original question"


def test_synonym_plural_query_matches_singular_variant(synonyms):
    out = synonyms.expand("What are the delivery charges?")
    assert out == "What are the delivery charges? postage shipping fee"


def test_synonym_singular_query_matches_plural_variant(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"groups": [["headphones", "headset"]]}), encoding="utf-8")
    assert Synonyms.load(path).expand("is this headphone wired") == "is this headphone wired headset"


def test_synonym_plural_does_not_become_stemming(synonyms):
    assert synonyms.expand("refunded") == "refunded"
    assert synonyms.expand("refunds") == "refunds money back"
