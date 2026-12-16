"""Sign-in for CardioSurvFormer.

Two ways in:
  * Email + password. Passwords are NEVER stored. Only a salted scrypt hash is kept (src/auth.py, table `users`).
    After 5 wrong attempts an account is locked for 5 minutes.
  * Google. Uses Streamlit's built-in OpenID Connect login (st.login). It only appears as working when the
    [auth] section exists in the Streamlit secrets (see .streamlit/secrets.toml.example).

History records belong to the account: email accounts and Google accounts use separate namespaces
("pw:<email>" and "google:<email>"), so nobody can read another person's records by registering their email address.

Known limits (also written in the README): no email verification and no password reset, because both need an
email service. On Streamlit Community Cloud the SQLite file is erased on every restart, so email accounts are
erased with it. Google accounts survive restarts because Google holds the identity.
"""
import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

import streamlit as st

from . import database as db
from .config import DB_PATH

ss = st.session_state

USERS_SCHEMA = """CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE NOT NULL,
    pw_salt TEXT NOT NULL,
    pw_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT)"""
SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)
MIN_PASSWORD, MAX_PASSWORD = 8, 128
MAX_ATTEMPTS, LOCK_MINUTES = 5, 5
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------- storage and checks (no Streamlit needed, so these are unit-tested) ----------
def _connect(path=DB_PATH):
    con = db.connect(path)
    con.execute(USERS_SCHEMA)
    return con


def normalise_email(email):
    return (email or "").strip().lower()


def check_email(email):
    if not email or len(email) > 254 or not EMAIL_RE.match(email):
        return "Enter a valid email address."
    return None


def check_password(password):
    if not password or len(password) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters for the password."
    if len(password) > MAX_PASSWORD:
        return f"The password can have at most {MAX_PASSWORD} characters."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return "The password needs at least one letter and one number."
    return None


def hash_password(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT).hex()


def create_user(email, password, path=DB_PATH):
    """Returns (ok, message)."""
    email = normalise_email(email)
    problem = check_email(email) or check_password(password)
    if problem:
        return False, problem
    salt = secrets.token_bytes(16)
    try:
        with _connect(path) as con:
            con.execute("INSERT INTO users (email, pw_salt, pw_hash, created_at) VALUES (?, ?, ?, ?)",
                        (email, salt.hex(), hash_password(password, salt),
                         datetime.now(timezone.utc).isoformat(timespec="seconds")))
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists. Please sign in."
    return True, "Account created."


def authenticate(email, password, path=DB_PATH, now=None):
    """Returns (ok, message). The failure message is the same for a wrong email and a wrong password."""
    email = normalise_email(email)
    now = now or datetime.now(timezone.utc)
    generic = "Incorrect email or password."
    if check_email(email) or not password or len(password) > MAX_PASSWORD:
        return False, generic
    with _connect(path) as con:
        row = con.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if row is None:
            hash_password(password, b"\0" * 16)          # same work as a real check, so timing does not give the answer away
            return False, generic
        if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > now:
            minutes = int((datetime.fromisoformat(row["locked_until"]) - now).total_seconds() // 60) + 1
            return False, f"Too many wrong attempts. Please wait {minutes} minute(s) and try again."
        good = hmac.compare_digest(hash_password(password, bytes.fromhex(row["pw_salt"])), row["pw_hash"])
        if good:
            con.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?", (row["id"],))
            return True, "Signed in."
        failed = row["failed_attempts"] + 1
        if failed >= MAX_ATTEMPTS:
            until = (now + timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds")
            con.execute("UPDATE users SET failed_attempts = 0, locked_until = ? WHERE id = ?", (until, row["id"]))
            return False, f"Too many wrong attempts. The account is locked for {LOCK_MINUTES} minutes."
        con.execute("UPDATE users SET failed_attempts = ? WHERE id = ?", (failed, row["id"]))
        return False, generic


# ---------- who is signed in ----------
def google_enabled():
    try:
        return "auth" in st.secrets and "google" in st.secrets["auth"]
    except Exception:
        return False


def current_user():
    u = ss.get("auth_user")
    if u:
        return u
    try:
        if st.user.is_logged_in:
            email = normalise_email(st.user.get("email") or "")
            verified = st.user.get("email_verified", True)
            if email and verified is not False:
                return {"email": email, "name": st.user.get("name") or email, "method": "google"}
    except Exception:
        pass
    return None


def account_id(user):
    return ("google:" if user["method"] == "google" else "pw:") + user["email"]


def _clear_user_data():
    from . import views                                   # imported here to avoid a circular import
    for k in views.FORM_KEYS:
        ss.pop(k, None)
    for k in ("result", "doctors", "doctor_error", "doctor_city", "hf_log", "hf_mode"):
        ss.pop(k, None)
    ss.step, ss.page = 0, "home"


def sign_in_success(user):
    _clear_user_data()
    ss.auth_user = user if user["method"] == "pw" else None
    ss.pop("auth_notice", None)


def sign_out():
    method = (current_user() or {}).get("method")
    _clear_user_data()
    ss.pop("auth_user", None)
    if method == "google":
        st.logout()


def _google_click():
    if google_enabled():
        st.login("google")
    else:
        ss.auth_notice = ("Google sign-in has not been set up for this site yet. "
                          "Use your email and password, or follow the Google setup steps in the README.")


# ---------- the sign-in page ----------
LOGO = ('<svg class="logo" width="46" height="46" viewBox="0 0 38 38" role="img" aria-label="CardioSurvFormer logo"><defs>'
        '<linearGradient id="lg3" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff6a5f"/><stop offset="1" stop-color="#c8423b"/>'
        '</linearGradient></defs><rect width="38" height="38" rx="11" fill="url(#lg3)"/><path d="M19 30.5 8.6 20.4a6.3 6.3 0 0 1 8.9-8.9l1.5 1.5 '
        '1.5-1.5a6.3 6.3 0 0 1 8.9 8.9z" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="1.6" stroke-linejoin="round"/>'
        '<polyline points="5,19.5 13,19.5 16,13 20,25.5 23,17 25,19.5 33,19.5" fill="none" stroke="#fff" stroke-width="2.2" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>')


def login_page():
    with st.container(key="authwrap"):
        st.markdown(f'<div class="authhead">{LOGO}<h1>CardioSurvFormer</h1>'
                    '<p>Sign in to continue. Your saved records belong to your account.</p></div>', unsafe_allow_html=True)
        with st.container(key="authbox"):
            tab_in, tab_up = st.tabs(["Sign in", "Create account"])
            with tab_in:
                with st.form("signin_form"):
                    email = st.text_input("Email", key="si_email", max_chars=254)
                    password = st.text_input("Password", type="password", key="si_password", max_chars=MAX_PASSWORD)
                    go = st.form_submit_button("Sign in", type="primary", width="stretch")
                if go:
                    ok, msg = authenticate(email, password)
                    if ok:
                        sign_in_success({"email": normalise_email(email), "name": normalise_email(email), "method": "pw"})
                        st.rerun()
                    st.error(msg)
            with tab_up:
                with st.form("signup_form"):
                    email = st.text_input("Email", key="su_email", max_chars=254)
                    p1 = st.text_input("Password", type="password", key="su_password", max_chars=MAX_PASSWORD,
                                       help=f"At least {MIN_PASSWORD} characters, with a letter and a number.")
                    p2 = st.text_input("Repeat the password", type="password", key="su_password2", max_chars=MAX_PASSWORD)
                    go = st.form_submit_button("Create account", type="primary", width="stretch")
                if go:
                    if p1 != p2:
                        st.error("The two passwords do not match.")
                    else:
                        ok, msg = create_user(email, p1)
                        if ok:
                            sign_in_success({"email": normalise_email(email), "name": normalise_email(email), "method": "pw"})
                            st.rerun()
                        st.error(msg)
            st.markdown('<div class="author"><span>or</span></div>', unsafe_allow_html=True)
            st.button("Continue with Google", key="google_btn", on_click=_google_click, width="stretch", icon=":material/account_circle:")
            if ss.get("auth_notice"):
                st.warning(ss.auth_notice)
        st.markdown('<p class="authnote">These are statistical estimates and not a diagnosis. We store only the email address '
                    'and a scrambled (hashed) password, never the password itself.</p>', unsafe_allow_html=True)


def account_bar():
    user = current_user()
    with st.container(key="accountbar"):
        left, right = st.columns([6, 1.2])
        who = (user["name"] if user["method"] == "google" else user["email"]).replace("@", "&#64;")   # stops it turning into a mail link
        left.markdown(f'<span class="acct">Signed in as <b>{who}</b>'
                      f' · {"Google account" if user["method"] == "google" else "email account"}</span>', unsafe_allow_html=True)
        right.button("Sign out", key="signout_btn", on_click=sign_out)
