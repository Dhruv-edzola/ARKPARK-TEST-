from benchmark import config, dataset


def test_tag_number():
    assert "has_number" in dataset.tag_categories("There are 25 students in the class.")


def test_tag_named_entity():
    tags = dataset.tag_categories("Ramesh is coming to Hyderabad next week.")
    assert "named_entity" in tags


def test_named_entity_found_at_the_start_of_a_sentence():
    """The old rule skipped token 0, so a sentence opening on a name was missed."""
    assert "named_entity" in dataset.tag_categories(
        "Lakshmi is coming from Vijayawada tomorrow morning."
    )


def test_sentence_openers_are_not_named_entities():
    for opener in ("The meeting was cancelled.", "Please call me back soon.",
                   "Although it rained we walked.", "We are waiting outside."):
        assert "named_entity" not in dataset.tag_categories(opener), opener


def test_all_caps_tech_terms_are_code_mixed_not_entities():
    tags = dataset.tag_categories("The OTP did not arrive so I could not pay by UPI.")
    assert "code_mixed" in tags
    assert "named_entity" not in tags


def test_tag_question():
    assert "question" in dataset.tag_categories("What is your name?")


def test_short_and_long_thresholds_match_config():
    short = " ".join(["word"] * config.SHORT_MAX_WORDS)
    long_s = " ".join(["word"] * config.LONG_MIN_WORDS)
    mid = " ".join(["word"] * (config.SHORT_MAX_WORDS + 1))
    assert "short" in dataset.tag_categories(short)
    assert "long" in dataset.tag_categories(long_s)
    assert "short" not in dataset.tag_categories(mid)
    assert "long" not in dataset.tag_categories(mid)


def test_tag_multi_clause():
    many = ("I was planning to call you yesterday, but the network was down, "
            "and so I decided to wait because the morning is easier.")
    assert "multi_clause" in dataset.tag_categories(many)
    assert "multi_clause" not in dataset.tag_categories("The garden is full of plants.")


def test_tag_code_mixed():
    assert "code_mixed" in dataset.tag_categories(
        "Please download the app and update your software."
    )


def test_tag_plain_fallback():
    tags = dataset.tag_categories("The garden is full of green plants and trees.")
    assert tags  # never empty
    assert all(t in config.CATEGORIES for t in tags)


def test_every_category_is_represented_in_the_corpus():
    """A category with no sentences would render as an empty row in the report."""
    pool = dataset.load_pool()
    seen = {t for s in pool for t in dataset.tag_categories(s)}
    missing = set(config.CATEGORIES) - seen
    assert not missing, f"no corpus sentence covers: {sorted(missing)}"


def test_corpus_is_long_and_conversational():
    pool = dataset.load_pool()
    counts = [len(dataset._words(s)) for s in pool]
    assert len(pool) >= 50
    assert len(set(pool)) == len(pool)                 # dedupe happened
    assert sum(counts) / len(counts) > 15              # genuinely longer sentences


def test_sample_deterministic():
    a = dataset.sample(10, seed=123)
    b = dataset.sample(10, seed=123)
    assert [r["english"] for r in a] == [r["english"] for r in b]


def test_sample_is_identical_across_languages():
    """Cross-language comparison depends on every language scoring the same text."""
    or_ = dataset.sample(12, seed=42, language="or")
    as_ = dataset.sample(12, seed=42, language="as")
    assert [r["english"] for r in or_] == [r["english"] for r in as_]
    assert [r["id"] for r in or_] == [r["id"] for r in as_]


def test_sample_shape_and_uniqueness():
    recs = dataset.sample(15, seed=7)
    assert len(recs) == 15
    assert len({r["english"] for r in recs}) == 15  # no duplicates
    for r in recs:
        assert set(r) == {"id", "english", "categories", "domain", "stressors"}
        assert r["categories"]
        assert r["domain"] in config.DOMAINS


def test_sample_records_carry_language_when_asked():
    recs = dataset.sample(3, seed=7, language="or")
    for r in recs:
        assert r["language"] == "or"


def test_sample_caps_at_pool_size():
    pool = dataset.load_pool()
    assert len(dataset.sample(len(pool) + 500, seed=1)) == len(pool)


def test_sample_category_filter():
    recs = dataset.sample(8, seed=1, categories=["question"])
    assert recs
    for r in recs:
        assert "question" in r["categories"]


def test_sample_with_impossible_filter_raises():
    import pytest
    with pytest.raises(ValueError):
        dataset.sample(3, categories=["not_a_category"])
