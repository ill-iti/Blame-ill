from blame_ill.core import analyze_text, extract_matches, normalize_text, tokenize


def test_normalize_text_handles_none_and_spacing():
    assert normalize_text(None) == ""
    assert normalize_text("  Fever\tCHILLS  ") == "fever chills"


def test_tokenize_avoids_punctuation_noise():
    assert tokenize("Fever, chills; cough!") == ("fever", "chills", "cough")


def test_extract_matches_uses_whole_tokens_not_substrings():
    signals = ["ill", "fever", "high fever", ""]
    assert extract_matches("I will report a high fever.", signals) == ("fever", "high fever")


def test_analyze_text_empty_input_has_zero_score():
    result = analyze_text("", ["fever"])
    assert result.token_count == 0
    assert result.match_count == 0
    assert result.score == 0.0
    assert result.matches == ()


def test_analyze_text_caps_dense_scores():
    result = analyze_text("fever cough", ["fever", "cough", "fever cough", "fever"])
    assert result.token_count == 2
    assert result.match_count == 3
    assert result.score == 1.0
    assert result.matches == ("cough", "fever", "fever cough")
