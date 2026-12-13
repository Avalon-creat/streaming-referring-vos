"""Tests for reading the vision-language model's answers.

Importing `rvos.language` needs `transformers`, but none of these tests load a model.
"""

from rvos.language import parse_phrase


def test_parse_phrase_strips_quotes_and_punctuation():
    assert parse_phrase('"Elephant".') == "elephant"
    assert parse_phrase("  red car\n") == "red car"


def test_parse_phrase_keeps_the_first_line_and_three_words():
    assert parse_phrase("large grey african elephant\nbecause it faces us") == "large grey african"


def test_parse_phrase_of_empty_answer():
    assert parse_phrase("") == ""
