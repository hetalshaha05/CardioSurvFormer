"""Sign-in logic (no Streamlit page, no models needed). Run: python -m pytest -q tests/test_auth.py"""
from datetime import datetime, timedelta, timezone

import pytest

from src import auth


@pytest.fixture
def path(tmp_path):
    return tmp_path / "users.db"


def test_create_then_sign_in(path):
    assert auth.create_user("Alice@Example.com", "Secret123", path)[0]
    assert auth.authenticate("alice@example.com", "Secret123", path)[0]
    assert auth.authenticate("  ALICE@example.COM ", "Secret123", path)[0]       # case and spaces do not matter


def test_wrong_password_and_unknown_email_give_the_same_message(path):
    auth.create_user("alice@example.com", "Secret123", path)
    bad = auth.authenticate("alice@example.com", "Wrong1234", path)
    unknown = auth.authenticate("nobody@example.com", "Secret123", path)
    assert bad == unknown == (False, "Incorrect email or password.")


def test_duplicate_email_is_refused(path):
    assert auth.create_user("alice@example.com", "Secret123", path)[0]
    ok, msg = auth.create_user("ALICE@example.com", "Another123", path)
    assert not ok and "already exists" in msg


@pytest.mark.parametrize("email,password,word", [
    ("not-an-email", "Secret123", "valid email"), ("a@b", "Secret123", "valid email"),
    ("alice@example.com", "short1", "at least 8"), ("alice@example.com", "onlyletters", "letter and one number"),
    ("alice@example.com", "12345678", "letter and one number"), ("alice@example.com", "x" * 200 + "1", "at most"),
])
def test_bad_input_is_refused(path, email, password, word):
    ok, msg = auth.create_user(email, password, path)
    assert not ok and word in msg


def test_password_is_never_stored_and_each_salt_differs(path):
    auth.create_user("a@example.com", "Secret123", path)
    auth.create_user("b@example.com", "Secret123", path)
    with auth._connect(path) as con:
        rows = con.execute("SELECT * FROM users").fetchall()
    assert all("Secret123" not in str(tuple(r)) for r in rows)
    assert rows[0]["pw_salt"] != rows[1]["pw_salt"] and rows[0]["pw_hash"] != rows[1]["pw_hash"]


def test_account_locks_after_five_wrong_attempts_then_opens(path):
    auth.create_user("alice@example.com", "Secret123", path)
    now = datetime.now(timezone.utc)
    for _ in range(4):
        assert auth.authenticate("alice@example.com", "Wrong1234", path, now)[1] == "Incorrect email or password."
    assert "locked" in auth.authenticate("alice@example.com", "Wrong1234", path, now)[1]
    ok, msg = auth.authenticate("alice@example.com", "Secret123", path, now + timedelta(minutes=1))
    assert not ok and "wait" in msg                                            # even the right password waits
    assert auth.authenticate("alice@example.com", "Secret123", path, now + timedelta(minutes=6))[0]


def test_a_good_sign_in_resets_the_failed_counter(path):
    auth.create_user("alice@example.com", "Secret123", path)
    for _ in range(3):
        auth.authenticate("alice@example.com", "Wrong1234", path)
    assert auth.authenticate("alice@example.com", "Secret123", path)[0]
    for _ in range(4):
        auth.authenticate("alice@example.com", "Wrong1234", path)
    assert auth.authenticate("alice@example.com", "Secret123", path)[0]       # 4 new failures only, not locked


def test_email_and_google_accounts_never_share_history():
    assert auth.account_id({"email": "a@x.com", "method": "pw"}) != auth.account_id({"email": "a@x.com", "method": "google"})
