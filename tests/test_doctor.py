import runtime.doctor as doctor


def test_check_never_prints_a_credential(monkeypatch, capsys):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLEVALUE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-example-value")

    class Refused:
        def __init__(self, model_id):
            pass

        def invoke(self, *args, **kwargs):
            raise doctor.ModelUnavailable("Bedrock call failed (403)")

    monkeypatch.setattr(doctor, "BedrockLLM", Refused)
    assert doctor.run_check() == 1
    printed = capsys.readouterr().out
    assert "access key pair" in printed and "failed" in printed
    assert "AKIDEXAMPLEVALUE" not in printed and "secret-example-value" not in printed


def test_temporary_keys_need_a_session_token(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ASIAEXAMPLE")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    assert doctor.credential_status() == ""


def test_missing_keys(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
    assert doctor.credential_status() == ""
