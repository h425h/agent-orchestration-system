from scripts.check_secrets import scan


def test_scan_reports_the_place_but_not_the_value():
    fake = b"x = 1\nAWS_SECRET_ACCESS_KEY=" + b"a" * 40 + b"\n"
    (problem,) = scan("config.txt", fake)
    assert problem == "config.txt:2: looks like a AWS secret"
    assert "aaaa" not in problem


def test_scan_ignores_blank_templates():
    assert scan(".env.example", b"AWS_ACCESS_KEY_ID=\nAWS_SECRET_ACCESS_KEY=\n") == []
