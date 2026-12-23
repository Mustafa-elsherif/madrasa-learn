import io
import json

from madrasa.cli import main


def run(*args):
    out = io.StringIO()
    return main(list(args), out=out), out.getvalue()


def test_check_matches_the_paper(db, request):
    code, text = run("--data", str(request.config.rootpath / "data"), "check")
    assert code == 0 and json.loads(text)["as_published"]


def test_list_and_risk_agree(db, request):
    folder = str(request.config.rootpath / "data")
    code, text = run("--data", folder, "list", "BBB", "2014J", "--day", "56", "--top", "3")
    lines = text.splitlines()
    assert code == 0 and len(lines) == 4 and "1750 students" in lines[0]
    first = lines[1].split()[2]
    code, text = run("--data", folder, "risk", "BBB", "2014J", first, "--day", "56")
    out = json.loads(text)
    assert code == 0 and out["rank"] == 1 and out["reasons"]


def test_unknown_student_fails_cleanly(db, request, capsys):
    folder = str(request.config.rootpath / "data")
    code, _ = run("--data", folder, "risk", "BBB", "2014J", "1", "--day", "56")
    assert code == 1 and "not enrolled" in capsys.readouterr().err


def test_missing_files_say_what_to_do(tmp_path, capsys):
    code, _ = run("--data", str(tmp_path), "check")
    assert code == 1 and "madrasa fetch" in capsys.readouterr().err
