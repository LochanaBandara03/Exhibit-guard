from exhibit_guard import app


def test_main_warns_while_intrinsics_are_placeholder(capsys):
    app.main()
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "intrinsics are a placeholder" in out
