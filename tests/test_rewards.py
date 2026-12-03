import pytest

from detective.rewards import parse_final_completion


def test_parse_final_completion_valid():
    text = (
        "<clues>Yellow French rear plate and D-road kilometer marker.</clues>"
        '<guess>{"country": "FR", "lat": 48.8566, "lon": 2.3522}</guess>'
    )
    parsed = parse_final_completion(text)
    assert parsed.format_valid is True
    assert parsed.has_valid_guess is True
    assert parsed.country_iso2 == "FR"
    assert parsed.lat == pytest.approx(48.8566)
    assert parsed.lon == pytest.approx(2.3522)
    assert parsed.error_reason is None


def test_parse_clues_length_boundary():
    short = '<clues>12345678901234</clues><guess>{"country":"CA","lat":43.4,"lon":-80.5}</guess>'
    p_short = parse_final_completion(short)
    assert p_short.has_valid_guess is True
    assert p_short.format_valid is False

    exact = '<clues>123456789012345</clues><guess>{"country":"CA","lat":43.4,"lon":-80.5}</guess>'
    p_exact = parse_final_completion(exact)
    assert p_exact.format_valid is True


@pytest.mark.parametrize(
    "guess_body",
    [
        "not json",
        "[1, 2, 3]",
        '{"country": "", "lat": 10, "lon": 10}',
        '{"country": "US", "lat": true, "lon": 10}',
        '{"country": "US", "lat": NaN, "lon": 10}',
        '{"country": "US", "lat": 91.0, "lon": 10}',
        '{"country": "US", "lat": 10, "lon": -181.0}',
    ],
)
def test_parse_invalid_guess_cases(guess_body):
    text = f"<clues>Valid clue text over 15 characters.</clues><guess>{guess_body}</guess>"
    parsed = parse_final_completion(text)
    assert parsed.has_valid_guess is False
    assert parsed.format_valid is False
    assert parsed.error_reason is not None
