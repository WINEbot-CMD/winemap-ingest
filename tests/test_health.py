import json
from datetime import UTC, datetime, timedelta

from winemap_ingest import health
from winemap_ingest.store import LocalStore

NOW = datetime(2026, 10, 25, 16, 0, tzinfo=UTC)


def up(ok=True):
    return {
        "live": {"ok": ok, "ms": 120, "detail": "ok" if ok else "timeout"},
        "staging": {"ok": True, "ms": 90, "detail": "ok"},
    }


def test_alerts_only_when_a_problem_starts_or_ends(tmp_path):
    store = LocalStore(tmp_path)
    store.put("rain/nowcast/index.json", json.dumps({"run": "2026-10-25T15:55:00Z"}).encode())
    store.put("rain/index.json", json.dumps({"hour": {"last": "2026-10-25T14"}}).encode())
    sent = []

    def send(topic, title, msg, prio="default", tags=""):
        sent.append((title, msg))

    def run(t, sites):
        return health.run(
            store,
            now=t,
            sites=sites,
            quota={"remaining": 500, "limit": 1000},
            jobs={},
            plan={},
            send=send,
            log=lambda *_: None,
        )

    run(NOW, up())
    assert sent == []  # all fine
    s = run(NOW + timedelta(minutes=5), up(False))
    assert sent == [("Winemap: problem", "Winemap live is down: timeout")]
    assert s["sites"]["live"]["since"] == "2026-10-25T16:05:00Z"
    run(NOW + timedelta(minutes=10), up(False))
    assert len(sent) == 1  # still down: no new message
    run(NOW + timedelta(minutes=15), up())
    assert sent[-1] == ("Winemap: solved", "Solved: Winemap live is down: timeout")
    # the nowcast getting old is a problem too (jobs failing 3x as well)
    state = run(NOW + timedelta(hours=1), up())
    assert "nowcast" in state["problems"]
    assert health.problems({"sites": {}, "data": {}, "jobs_failing": {"Rain sums (hourly)": 3}}, NOW) == {
        "job:Rain sums (hourly)": "Job 'Rain sums (hourly)' failed 3 times in a row"
    }


def test_free_plan_alert_from_80_percent():
    st = {"sites": {}, "data": {}, "jobs_failing": {}, "plan": {"r2ClassA": 0.81, "workers": 0.2}}
    assert health.problems(st, NOW) == {"plan:r2ClassA": "Free plan: r2ClassA at 81 %"}


def test_supabase_down_is_a_problem_until_it_answers_again(tmp_path):
    store = LocalStore(tmp_path)
    store.put("rain/nowcast/index.json", json.dumps({"run": "2026-10-25T15:55:00Z"}).encode())
    store.put("rain/index.json", json.dumps({"hour": {"last": "2026-10-25T14"}}).encode())
    sent = []

    def run(t, ok):
        sb = {"ok": ok, "ms": 80, "detail": "ok, database 12 MB" if ok else "HTTP Error 503"}
        return health.run(
            store,
            now=t,
            sites=up(),
            quota={"remaining": 500, "limit": 1000},
            jobs={},
            plan={},
            supabase=sb,
            send=lambda topic, title, msg, *a: sent.append((title, msg)),
            log=lambda *_: None,
        )

    run(NOW, True)
    s = run(NOW + timedelta(minutes=5), False)
    assert "supabase" in s["problems"] and s["supabase"]["since"] == "2026-10-25T16:05:00Z"
    assert sent[-1][0] == "Winemap: problem" and "Supabase" in sent[-1][1]
    run(NOW + timedelta(minutes=10), True)
    assert sent[-1][0] == "Winemap: solved"


def test_each_backup_is_watched_on_its_own():
    st = {"sites": {}, "data": {}, "jobs_failing": {}, "plan": {}}
    fresh = {
        "ok": True,
        "laptop": {"last": "2026-10-24T12:00:00Z"},
        "cloud": {"last": "2026-10-25T02:40:00Z"},
        "database": {"last": "2026-10-25T02:05:00Z"},
    }
    assert health.problems({**st, "backup": fresh}, NOW) == {}
    laptop_off = {**fresh, "laptop": {"last": "2026-10-20T12:00:00Z"}}
    got = health.problems({**st, "backup": laptop_off}, NOW)
    assert list(got) == ["backup:laptop"] and "5 days old" in got["backup:laptop"]
    no_cloud = {**fresh, "cloud": {"last": None}}
    assert "missing" in health.problems({**st, "backup": no_cloud}, NOW)["backup:cloud"]
    no_db = {**fresh, "database": {"last": None}}
    assert "Database backup job" in health.problems({**st, "backup": no_db}, NOW)["backup:database"]
    assert "failed" in health.problems({**st, "backup": {"ok": False, "detail": "x"}}, NOW)["backup"]
    assert health.problems(st, NOW) == {}  # not configured: no alarm


def test_check_backup_finds_the_newest_of_each():
    from datetime import UTC, datetime

    def obj(key, day, gb):
        return {"Key": key, "LastModified": datetime(2026, 10, day, 13, tzinfo=UTC), "Size": gb * 1e9}

    class Pages:
        def paginate(self, **kw):
            assert kw == {"Bucket": "winemap-backup", "Prefix": "daily/"}
            yield {
                "Contents": [
                    obj("daily/winemap-2026-10-26.7z", 26, 2.3),
                    obj("daily/winemap-2026-10-27.7z", 27, 0.1),
                    obj("daily/winemap-cloud-2026-10-27.7z", 27, 1.5),
                ]
            }

    class Client:
        def get_paginator(self, name):
            return Pages()

    got = health.check_backup("acc", "id", "secret", client=Client())
    assert got["ok"] and got["laptop"]["last"].startswith("2026-10-27T13") and got["laptop"]["gb"] == 0.1
    assert got["cloud"]["gb"] == 1.5


def test_keepalive_staging_database_and_powersync_once_a_day(tmp_path):
    """winemap-nl docs/39: the free plans stop a project after 1-2 weeks without use."""
    store = LocalStore(tmp_path)
    store.put("rain/nowcast/index.json", json.dumps({"run": "2026-10-25T15:55:00Z"}).encode())
    store.put("rain/index.json", json.dumps({"hour": {"last": "2026-10-25T14"}}).encode())
    sent = []

    def run(t, **checks):
        return health.run(
            store,
            now=t,
            sites=up(),
            quota={"remaining": 500, "limit": 1000},
            jobs={},
            plan={},
            send=lambda topic, title, msg, *a: sent.append((title, msg)),
            log=lambda *_: None,
            **checks,
        )

    s = run(
        NOW, supabase_staging={"ok": True, "ms": 70, "detail": "ok"}, powersync={"ok": True, "ms": 900, "detail": "ok"}
    )
    assert s["powersync"]["last_ok"] == "2026-10-25T16:00:00Z" and s["problems"] == {}
    # not due again within the day: the last result stays
    s = run(NOW + timedelta(hours=1), supabase_staging={"ok": True, "ms": 70, "detail": "ok"})
    assert s["powersync"]["last_ok"] == "2026-10-25T16:00:00Z"
    # a paused staging database and a failing keep-alive are problems
    s = run(
        NOW + timedelta(days=1),
        supabase_staging={"ok": False, "ms": 70, "detail": "HTTP Error 540"},
        powersync={"ok": False, "ms": 900, "detail": "HTTP Error 401"},
    )
    assert {"supabase_staging", "powersync"} <= set(s["problems"])  # (the test data is a day old by now too)
    assert s["powersync"]["last_ok"] == "2026-10-25T16:00:00Z"  # the last time it worked stays known
    # even when the check itself has nothing new to say, 3 days without success is a problem
    st = {
        "sites": {},
        "data": {},
        "jobs_failing": {},
        "plan": {},
        "powersync": {"ok": True, "last_ok": "2026-10-21T16:00:00Z"},
    }
    assert list(health.problems(st, NOW)) == ["powersync"]


def test_keepalive_for_the_live_powersync_too(tmp_path):
    """Both instances are kept awake and watched on their own (winemap-nl docs/39)."""
    store = LocalStore(tmp_path)
    store.put("rain/nowcast/index.json", json.dumps({"run": "2026-10-25T15:55:00Z"}).encode())
    store.put("rain/index.json", json.dumps({"hour": {"last": "2026-10-25T14"}}).encode())
    s = health.run(
        store,
        now=NOW,
        sites=up(),
        quota={"remaining": 500, "limit": 1000},
        jobs={},
        plan={},
        powersync={"ok": True, "ms": 900, "detail": "ok"},
        powersync_live={"ok": False, "ms": 900, "detail": "HTTP Error 401"},
        send=lambda *a: None,
        log=lambda *_: None,
    )
    assert s["powersync"]["last_ok"] and s["powersync_live"]["last_ok"] is None
    assert list(s["problems"]) == ["powersync_live"]
    assert "(live)" in s["problems"]["powersync_live"]["message"]


def test_site_check_knows_the_new_name(monkeypatch):
    class Page:
        status = 200

        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    for body, ok in (
        (b"<title>Vine Context</title>", True),
        (b"<title>Winemap NL</title>", True),  # an older build
        (b"<html>cloudflareaccess login</html>", False),
    ):
        monkeypatch.setattr(health.urllib.request, "urlopen", lambda req, timeout=0, b=body: Page(b))
        assert health.check_site("https://x", {})["ok"] is ok


def test_backup_kinds_by_name():
    assert health.backup_kind("daily/winemap-db-live-2026-11-07-0200.7z") == "database"
    assert health.backup_kind("daily/winemap-db-staging-2026-11-07-1154.7z") is None  # by hand, not watched
    assert health.backup_kind("daily/winemap-cloud-2026-11-07-0328.7z") == "cloud"
    assert health.backup_kind("daily/winemap-2026-11-07-1300.7z") == "laptop"


class _Answer:
    """What urlopen gives back: a JSON body, or the lines of a sync stream."""

    def __init__(self, body=None, lines=()):
        self.body, self.lines = body, lines

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return json.dumps(self.body).encode()

    def __iter__(self):
        return iter(self.lines)


def _auth_server(monkeypatch):
    """A fake Supabase auth: every renewal hands out the next refresh token. Returns the bodies it received."""
    seen = []

    def urlopen(req, timeout=None):
        body = json.loads(req.data)
        seen.append((req.full_url, body))
        return _Answer({"access_token": "access", "refresh_token": f"next-{len(seen)}"})

    monkeypatch.setattr(health.urllib.request, "urlopen", urlopen)
    return seen


def test_password_sign_in_sends_the_captcha_test_token(monkeypatch):
    seen = _auth_server(monkeypatch)
    assert health.password_token("https://sb", "key", "a@example.invalid", "pw") == "access"
    url, body = seen[0]
    assert "grant_type=password" in url
    assert body["gotrue_meta_security"]["captcha_token"] == health.CAPTCHA_TEST_TOKEN


def test_renewal_starts_from_the_seed_then_uses_the_saved_token(monkeypatch, tmp_path):
    seen = _auth_server(monkeypatch)
    store = LocalStore(tmp_path)
    assert health.renewed_token("https://sb", "key", "seed", store) == "access"
    health.renewed_token("https://sb", "key", "seed", store)
    assert "grant_type=refresh_token" in seen[0][0]
    assert [b["refresh_token"] for _, b in seen] == ["seed", "next-1"]


def test_a_new_seed_replaces_the_saved_token(monkeypatch, tmp_path):
    seen = _auth_server(monkeypatch)
    store = LocalStore(tmp_path)
    health.renewed_token("https://sb", "key", "seed", store)
    health.renewed_token("https://sb", "key", "second seed", store)
    assert [b["refresh_token"] for _, b in seen] == ["seed", "second seed"]


def test_the_saved_token_is_not_kept_as_plain_seed(monkeypatch, tmp_path):
    _auth_server(monkeypatch)
    store = LocalStore(tmp_path)
    health.renewed_token("https://sb", "key", "my seed", store)
    assert b"my seed" not in store.get(health.LIVE_SESSION)


def test_check_powersync_reports_a_failed_sign_in_without_syncing(monkeypatch):
    def refused():
        raise OSError("HTTP Error 400: Bad Request")

    r = health.check_powersync("https://ps", refused)
    assert r["ok"] is False and "400" in r["detail"]


def test_an_ended_session_says_a_new_seed_is_needed(monkeypatch, tmp_path):
    import io
    import urllib.error

    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr(health.urllib.request, "urlopen", urlopen)
    sign_in = lambda: health.renewed_token("https://sb", "key", "seed", LocalStore(tmp_path))  # noqa: E731
    r = health.check_powersync("https://ps", sign_in)
    assert r["ok"] is False
    assert "KEEPALIVE_LIVE_REFRESH_TOKEN" in r["detail"] and "README" in r["detail"]


def test_the_renewed_token_is_kept_even_when_the_store_fails_once(monkeypatch, tmp_path):
    _auth_server(monkeypatch)
    monkeypatch.setattr(health, "STORE_WAIT_S", 0)
    store = LocalStore(tmp_path)
    real_put, fails = store.put, []

    def flaky_put(*a, **k):
        if not fails:
            fails.append(1)
            raise OSError("R2 hiccup")
        return real_put(*a, **k)

    store.put = flaky_put
    health.renewed_token("https://sb", "key", "seed", store)
    assert json.loads(store.get(health.LIVE_SESSION))["token"] == "next-1"


def test_files_route_is_up_when_it_asks_for_a_sign_in(monkeypatch):
    # winemap-nl docs/71 (Jasper, 10 Dec 2026): without a sign-in /api/files/link answers 401; 503 = no files bucket
    import io
    import urllib.error

    def answer(status):
        def urlopen(req, timeout=0):
            assert req.full_url == "https://x/api/files/link" and req.get_method() == "POST"
            raise urllib.error.HTTPError(req.full_url, status, "x", {}, io.BytesIO(b"{}"))

        return urlopen

    monkeypatch.setattr(health.urllib.request, "urlopen", answer(401))
    assert health.check_files_route("https://x/", {})["ok"] is True
    for status in (503, 404, 500):
        monkeypatch.setattr(health.urllib.request, "urlopen", answer(status))
        got = health.check_files_route("https://x/", {})
        assert got["ok"] is False and str(status) in got["detail"]


def test_a_files_route_that_is_down_is_a_problem():
    st = {
        "sites": {"staging": {"ok": True, "files": {"ok": False, "detail": "answered 503"}}},
        "data": {},
        "jobs_failing": {},
    }
    assert "files:staging" in health.problems(st, NOW)
    st["sites"]["staging"]["files"]["ok"] = True
    assert "files:staging" not in health.problems(st, NOW)


def test_files_route_is_checked_on_live_and_staging():
    # live since the release of files on R2 (winemap-nl docs/71 step 4, 10 Dec 2026)
    assert set(health.FILES_SITES) == {"live", "staging"}
