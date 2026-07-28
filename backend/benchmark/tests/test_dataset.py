from benchmark import dataset


def test_tag_number():
    assert "has_number" in dataset.tag_categories("There are 25 students in the class.")


def test_tag_named_entity():
    tags = dataset.tag_categories("Ramesh is coming to Hyderabad next week.")
    assert "named_entity" in tags


def test_tag_question():
    assert "question" in dataset.tag_categories("What is your name?")


def test_tag_short_and_long():
    assert "short" in dataset.tag_categories("Yes, please.")
    long_sentence = (
        "Although it was raining heavily we decided to walk to the temple "
        "because the bus had not arrived on time at all today"
    )
    assert "long" in dataset.tag_categories(long_sentence)


def test_tag_code_mixed():
    assert "code_mixed" in dataset.tag_categories("Please download the app and update your software.")


def test_tag_plain_fallback():
    # A short plain statement gets 'short'; a mid-length plain one gets 'plain'.
    tags = dataset.tag_categories("The garden is full of green plants and trees.")
    assert tags  # never empty
    assert all(t in dataset.config.CATEGORIES for t in tags)


def test_sample_deterministic():
    a = dataset.sample(10, seed=123)
    b = dataset.sample(10, seed=123)
    assert [r["english"] for r in a] == [r["english"] for r in b]


def test_sample_shape_and_uniqueness():
    recs = dataset.sample(15, seed=7)
    assert len(recs) == 15
    assert len({r["english"] for r in recs}) == 15  # no duplicates
    for r in recs:
        assert set(r) == {"id", "english", "categories"}
        assert r["categories"]


def test_sample_category_filter():
    recs = dataset.sample(8, seed=1, categories=["question"])
    assert recs
    for r in recs:
        assert "question" in r["categories"]
