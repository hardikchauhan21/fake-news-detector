import numpy as np

from fakenews.names import find_names, hide_names, name_pool, swap_names


def test_finds_people_and_not_ordinary_phrases():
    assert find_names("Brad Pitt and Angelina Jolie Seen in New York") == [
        "Brad Pitt",
        "Angelina Jolie",
    ]
    assert find_names("Jennifer Shares a Photo") == []
    assert find_names("senate passes the budget") == []


def test_pool_needs_repeated_names_and_skips_ordinary_words():
    texts = ["Brad Pitt speaks"] * 3 + ["Mark Rivers wins"] * 3 + ["two rivers meet", "Amy Adams"]
    assert name_pool(texts) == ["Brad Pitt"]


def test_swap_changes_the_name_everywhere_and_nothing_else():
    text = "Brad Pitt leaves home as Pitt denies the story"
    swapped = swap_names(text, ["George Clooney"], np.random.default_rng(0))
    assert swapped == "George Clooney leaves home as Clooney denies the story"
    assert swap_names("bank holds rates", ["George Clooney"], np.random.default_rng(0)) == (
        "bank holds rates"
    )


def test_names_can_be_hidden():
    assert hide_names("Brad Pitt leaves as Pitt denies it") == "person leaves as person denies it"
