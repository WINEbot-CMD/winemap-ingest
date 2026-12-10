"""Health check for Winemap (every 5 minutes, after the nowcast): is the site up (live + staging, through Cloudflare
Access with a service token), is the data fresh, do the jobs run? The result goes to `monitor/state.json` in R2 (the
/status page shows it) and a message goes to ntfy only when something changes: a problem starts or is solved.

    python -m winemap_ingest.health
env: CF_ACCESS_CLIENT_ID / CF_ACCESS_CLIENT_SECRET (Access service token), NTFY_TOPIC, KNMI_API_KEY, R2_*,
SUPABASE_URL / SUPABASE_PUBLISHABLE_KEY (the accounts database: public values, the data is protected by its policies),
SUPABASE_STAGING_URL / SUPABASE_STAGING_PUBLISHABLE_KEY (the staging database, the same check),
MONITOR_KEY (the key /api/status asks of this job),
POWERSYNC_LIVE_URL + KEEPALIVE_LIVE_EMAIL / KEEPALIVE_LIVE_PASSWORD (the same for live, with SUPABASE_URL / KEY),
POWERSYNC_URL + KEEPALIVE_EMAIL / KEEPALIVE_PASSWORD (a keep-alive account on that database: once a day it signs in and
opens a PowerSync sync stream; the free PowerSync and Supabase plans stop a project after 1-2 weeks without use,
winemap-nl docs/39)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta

from .knmi import API
from .store import R2Store, open_store

# the home page: every version of the site has it (the /api routes only exist after the monitoring release)
SITES = {
    # the map, since 9 Nov 2026 on its own address (vinecontext.com is now the website)
    "live": "https://app.vinecontext.com/",
    # its own Worker since 29 Oct 2026, without Cloudflare Access (staging-winemap-nl… is a preview of the live Worker)
    "staging": "https://winemap-nl-staging.wopferu.workers.dev/",
}
# the growers' files route (winemap-nl docs/71, Jasper 10 Dec 2026): on the sites that have it; live joins with the
# release of files on R2 (winemap-nl docs/71 step 4, live since 10 Dec 2026)
FILES_SITES = ("live", "staging")
STATE = "monitor/state.json"
STATUS = "https://app.vinecontext.com/api/status"  # live: it has the secrets for the free-plan meter
QUOTA_ALERT = 0.8
INGEST_RUNS = "https://api.github.com/repos/WINEbot-CMD/winemap-ingest/actions/runs?per_page=30"
NOWCAST_LATE = timedelta(minutes=45)
# the daily backups (winemap-nl docs/30), each watched on its own: the laptop's, the nightly cloud one (code) and the
# nightly copy of the live database (winemap-compute db_backup, 7 Nov 2026); staging copies (by hand) are not watched
BACKUP_LATE = {"laptop": timedelta(days=3), "cloud": timedelta(days=2), "database": timedelta(days=2)}
RAIN_LATE = timedelta(hours=12)  # the hourly job catches up slowly while the KNMI limit is shared
# PowerSync keep-alive (winemap-nl docs/39): once a day is plenty (the free plan stops after 1-2 weeks); a warning
# when it has not worked for this long, well before the instance would stop
POWERSYNC_EVERY = timedelta(hours=20)
POWERSYNC_LATE = timedelta(days=3)
# the instances kept awake: state key -> (its name in messages, the env values check_powersync needs)
POWERSYNC_TARGETS = {
    "powersync": (
        "staging",
        (
            "POWERSYNC_URL",
            "SUPABASE_STAGING_URL",
            "SUPABASE_STAGING_PUBLISHABLE_KEY",
            "KEEPALIVE_EMAIL",
            "KEEPALIVE_PASSWORD",
        ),
    ),
    "powersync_live": (
        "live",
        (
            "POWERSYNC_LIVE_URL",
            "SUPABASE_URL",
            "SUPABASE_PUBLISHABLE_KEY",
            "KEEPALIVE_LIVE_REFRESH_TOKEN",
            "R2_CLIMATE_ACCESS_KEY_ID",
        ),
    ),
}


# staging's CAPTCHA uses Cloudflare's test secret, which accepts this dummy token (winemap-nl #225); live's does not
CAPTCHA_TEST_TOKEN = "XXXX.DUMMY.TOKEN.XXXX"
# in the private climate bucket: everything in winemap-wx can be read by anyone through the site's /wx/ route
LIVE_SESSION = "keepalive/powersync_live_session.json"
STORE_TRIES = 4  # keeping the renewed session token: tries, with 2, 4, 6 s between them
STORE_WAIT_S = 2


class SessionEnded(RuntimeError):
    """The live keep-alive's saved session is no longer accepted: only a new seed (a sign-in by hand) helps."""


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse(s: str | None) -> datetime | None:
    if not s:
        return None
    if len(s) == 13:  # YYYY-MM-DDTHH
        s += ":00:00Z"
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def check_site(url: str, headers: dict[str, str]) -> dict:
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "winemap-health", **headers})
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read()
            # the site's name since 1 Nov 2026 is Vine Context; "Winemap" still counts (an older build)
            ours = b"Vine Context" in body or b"Winemap" in body
            ok = r.status == 200 and ours and b"cloudflareaccess" not in body
            detail = "ok" if ok else f"HTTP {r.status}, not the Vine Context page (Access login page?)"
    except Exception as e:  # noqa: BLE001
        ok, detail = False, str(e)[:160]
    return {"ok": ok, "ms": round((time.monotonic() - t0) * 1000), "detail": detail}


def check_supabase(url: str, key: str) -> dict:
    """The accounts database (winemap-nl docs/25): sign-in answers and the database answers (its size, the one thing
    the public key may read). Every 5 minutes, which also keeps a free project from pausing after 7 quiet days."""
    t0 = time.monotonic()
    base = url.rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/auth/v1/health", headers={"apikey": key, "User-Agent": "winemap-health"})
        urllib.request.urlopen(req, timeout=20).close()
        req = urllib.request.Request(
            f"{base}/rest/v1/rpc/status_db_size",
            data=b"{}",
            headers={"apikey": key, "Content-Type": "application/json", "User-Agent": "winemap-health"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            size = int(json.loads(r.read()))
        ok, detail = True, f"ok, database {size / 1024**2:.0f} MB"
    except Exception as e:  # noqa: BLE001
        ok, detail = False, str(e)[:160]
    return {"ok": ok, "ms": round((time.monotonic() - t0) * 1000), "detail": detail}


def _grant(sb_url: str, sb_key: str, grant: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{sb_url.rstrip('/')}/auth/v1/token?grant_type={grant}",
        data=json.dumps(body).encode(),
        headers={"apikey": sb_key, "Content-Type": "application/json", "User-Agent": "winemap-health"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def password_token(sb_url: str, sb_key: str, email: str, password: str) -> str:
    """Staging: an ordinary sign-in, with the test token its CAPTCHA accepts."""
    body = {"email": email, "password": password, "gotrue_meta_security": {"captcha_token": CAPTCHA_TEST_TOKEN}}
    return _grant(sb_url, sb_key, "password", body)["access_token"]


def renewed_token(sb_url: str, sb_key: str, seed: str, store) -> str:
    """Live: a password sign-in needs a real CAPTCHA, renewing a session does not. Each renewal gives a new refresh
    token, kept in `store`; the seed (one sign-in by hand, GitHub secret) is used again only when it is a new one."""
    seed_id = hashlib.sha256(seed.encode()).hexdigest()
    raw = store.get(LIVE_SESSION)
    saved = json.loads(raw) if raw else {}
    token = saved["token"] if saved.get("seed") == seed_id else seed
    try:
        session = _grant(sb_url, sb_key, "refresh_token", {"refresh_token": token})
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403):
            # the session was ended (signed out, or its token used elsewhere): it does not come back by itself
            raise SessionEnded(
                f"live session ended (HTTP {e.code}): a new KEEPALIVE_LIVE_REFRESH_TOKEN is needed, see the README"
            ) from e
        raise
    kept = json.dumps({"seed": seed_id, "token": session["refresh_token"]}).encode()
    # the old token is spent now: losing the new one would end the session, so keep it even if R2 hiccups
    for attempt in range(STORE_TRIES):
        try:
            store.put(LIVE_SESSION, kept, "application/json")
            break
        except Exception:
            if attempt == STORE_TRIES - 1:
                raise
            time.sleep(STORE_WAIT_S * (attempt + 1))
    return session["access_token"]


def _sign_in(key: str, env):
    """How the keep-alive of this instance gets its access token."""
    if key == "powersync_live":
        return lambda: renewed_token(
            env["SUPABASE_URL"],
            env["SUPABASE_PUBLISHABLE_KEY"],
            env["KEEPALIVE_LIVE_REFRESH_TOKEN"],
            R2Store(bucket=env.get("R2_CLIMATE_BUCKET", "winemap-climate"), creds="R2_CLIMATE"),
        )
    return lambda: password_token(
        env["SUPABASE_STAGING_URL"],
        env["SUPABASE_STAGING_PUBLISHABLE_KEY"],
        env["KEEPALIVE_EMAIL"],
        env["KEEPALIVE_PASSWORD"],
    )


def check_powersync(ps_url: str, sign_in) -> dict:
    """PowerSync keep-alive: sign in as the keep-alive account and open a sync stream until its first checkpoint -
    real use of the instance, so the free plan does not stop it."""
    t0 = time.monotonic()
    try:
        token = sign_in()
        req = urllib.request.Request(
            f"{ps_url.rstrip('/')}/sync/stream",
            data=json.dumps({"buckets": [], "include_checksum": True, "raw_data": True}).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Token {token}",
                "User-Agent": "winemap-health",
            },
            method="POST",
        )
        got = False
        with urllib.request.urlopen(req, timeout=30) as r:
            for raw in r:  # the stream stays open: stop at the first checkpoint
                if b"checkpoint" in raw:
                    got = True
                    break
        ok, detail = got, "ok, synced" if got else "no checkpoint from PowerSync"
    except Exception as e:  # noqa: BLE001
        ok, detail = False, str(e)[:160]
    return {"ok": ok, "ms": round((time.monotonic() - t0) * 1000), "detail": detail}


def check_files_route(site: str, headers: dict[str, str]) -> dict:
    """The growers' files (winemap-nl worker/files.js): without a sign-in /api/files/link must answer 401. 503 means
    the site has no files bucket; anything else means the route is broken."""
    req = urllib.request.Request(
        f"{site.rstrip('/')}/api/files/link",
        data=b"{}",
        headers={"User-Agent": "winemap-health", "Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return {"ok": False, "detail": f"answered {r.status} without a sign-in (expected 401)"}
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return {"ok": True, "detail": "answers 401 without a sign-in (ok)"}
        return {"ok": False, "detail": f"answered {e.code} (expected 401)"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "detail": str(e)[:160]}


def check_nowcast_path(site: str, headers: dict[str, str]) -> dict:
    """What Live (2 h) does in the browser: the nowcast index through the site's /wx route, then a range read of
    the nowcast COG it points at. ok = both work; age = minutes since the run."""
    base = site.rstrip("/")
    h = {"User-Agent": "winemap-health", **headers}
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{base}/wx/rain/nowcast/index.json", headers=h), timeout=20
        ) as r:
            idx = json.loads(r.read())
        req = urllib.request.Request(f"{base}/wx/rain/{idx['file']}", headers={**h, "Range": "bytes=0-1023"})
        with urllib.request.urlopen(req, timeout=20) as r:
            part = r.read()
            ok = r.status == 206 and part[:2] in (b"II", b"MM")  # a TIFF, cut by the range
            detail = "ok" if ok else f"COG answered {r.status}, {len(part)} bytes"
        run = _parse(idx.get("run"))
        age = round((datetime.now(UTC) - run).total_seconds() / 60) if run else None
        return {"ok": ok, "detail": detail, "age_min": age}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "detail": str(e)[:160], "age_min": None}


def backup_kind(key: str) -> str | None:
    """Which backup an archive in daily/ is: laptop, cloud (code), database (live); None for staging copies."""
    name = key.removeprefix("daily/")
    if name.startswith("winemap-db-live-"):
        return "database"
    if name.startswith("winemap-db-"):
        return None
    return "cloud" if name.startswith("winemap-cloud-") else "laptop"


def check_backup(account: str, key_id: str, secret: str, client=None) -> dict:
    """The newest daily backup of the laptop (winemap-YYYY-...) and of the cloud job (winemap-cloud-...) in the
    private bucket `winemap-backup`, with a read-only key (winemap-nl docs/30)."""
    try:
        if client is None:
            import boto3

            client = boto3.client(
                "s3",
                endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
                aws_access_key_id=key_id,
                aws_secret_access_key=secret,
                region_name="auto",
            )
        newest: dict[str, dict] = {}
        for page in client.get_paginator("list_objects_v2").paginate(Bucket="winemap-backup", Prefix="daily/"):
            for o in page.get("Contents", []):
                kind = backup_kind(o["Key"])
                if kind is None:
                    continue
                if kind not in newest or o["LastModified"] > newest[kind]["LastModified"]:
                    newest[kind] = o
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "detail": f"cannot list the backups: {type(e).__name__}"}
    out: dict = {"ok": True}
    for kind in BACKUP_LATE:
        o = newest.get(kind)
        out[kind] = {"last": _iso(o["LastModified"]), "gb": round(o["Size"] / 1e9, 2)} if o else {"last": None}
    return out


def knmi_quota(key: str) -> dict | None:
    if not key:
        return None
    try:
        req = urllib.request.Request(
            f"{API}/radar_forecast/versions/2.0/files?maxKeys=1", headers={"Authorization": key}
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            return {
                "remaining": int(r.headers.get("X-Ratelimit-Remaining", -1)),
                "limit": int(r.headers.get("X-Ratelimit-Limit", -1)),
            }
    except urllib.error.HTTPError as e:
        return {"remaining": 0, "limit": int(e.headers.get("X-Ratelimit-Limit", 1000) or 1000), "error": e.code}
    except Exception:  # noqa: BLE001
        return None


def failing_jobs() -> dict[str, int]:
    """Workflows whose last runs failed, and how many in a row."""
    try:
        req = urllib.request.Request(
            INGEST_RUNS, headers={"User-Agent": "winemap-health", "Accept": "application/vnd.github+json"}
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            runs = json.loads(r.read())["workflow_runs"]
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, int] = {}
    done: set[str] = set()
    for w in runs:  # newest first
        name = w["name"]
        if name in done or w["status"] != "completed":
            continue
        if w["conclusion"] == "failure":
            out[name] = out.get(name, 0) + 1
        else:
            done.add(name)
    return out


def plan_use(headers: dict[str, str]) -> dict:
    """The free-plan meter from /api/status (Worker requests, R2, Analytics Engine): name -> share used (0..1).
    /api/status has the site's own lock (winemap-nl worker/auth.js): this job shows the shared MONITOR_KEY; the
    Access headers still pass Cloudflare Access while it guards live."""
    key = os.environ.get("MONITOR_KEY", "")
    if not headers and not key:
        return {}
    try:
        req = urllib.request.Request(
            STATUS, headers={"User-Agent": "winemap-health", **headers, **({"X-Monitor-Key": key} if key else {})}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            q = json.loads(r.read()).get("quota") or {}
    except Exception:  # noqa: BLE001
        return {}
    return {k: v["used"] / v["limit"] for k, v in q.items() if isinstance(v, dict) and v.get("limit")}


def problems(state: dict, now: datetime) -> dict[str, str]:
    """The problems right now: key -> message."""
    out = {}
    for name, s in state["sites"].items():
        if not s["ok"]:
            out[f"site:{name}"] = f"Winemap {name} is down: {s['detail']}"
        elif s.get("nowcast") and not s["nowcast"]["ok"]:
            out[f"wx:{name}"] = f"Live 2 h on {name} cannot read the nowcast: {s['nowcast']['detail']}"
        if s["ok"] and s.get("files") and not s["files"]["ok"]:
            out[f"files:{name}"] = f"Growers' files on {name} (/api/files) do not work: {s['files']['detail']}"
    sb = state.get("supabase")
    if sb and not sb["ok"]:
        out["supabase"] = f"The accounts database (Supabase) does not answer: {sb['detail']}"
    sbs = state.get("supabase_staging")
    if sbs and not sbs["ok"]:
        out["supabase_staging"] = f"The staging database (Supabase) does not answer - paused? {sbs['detail']}"
    for key, (name, _) in POWERSYNC_TARGETS.items():
        ps = state.get(key)
        if not ps:
            continue
        last = _parse(ps.get("last_ok"))
        if not ps["ok"]:
            out[key] = f"PowerSync keep-alive ({name}) failed: {ps['detail']}"
        elif last is None or now - last > POWERSYNC_LATE:
            out[key] = f"PowerSync keep-alive ({name}) has not worked for 3 days - the free instance may stop (docs/39)"
    bk = state.get("backup")
    if bk and not bk["ok"]:
        out["backup"] = f"Backup check failed: {bk['detail']}"
    elif bk:
        for kind, late in BACKUP_LATE.items():
            last = _parse((bk.get(kind) or {}).get("last"))
            if last is None or now - last > late:
                age = f"{(now - last).days} days old" if last else "missing"
                why = {
                    "laptop": "is the laptop off or its task broken?",
                    "cloud": "see the Cloud backup job",
                    "database": "see the Database backup job in winemap-compute",
                }[kind]
                out[f"backup:{kind}"] = f"The newest {kind} backup in R2 is {age} - {why} (docs/30)"
    nc = _parse(state["data"].get("nowcast"))
    if nc and now - nc > NOWCAST_LATE:
        out["nowcast"] = f"Nowcast is {round((now - nc).total_seconds() / 60)} min old"
    rain = _parse(state["data"].get("rain_hour"))
    if rain and now - rain > RAIN_LATE:
        out["rain"] = f"Rain sums are {round((now - rain).total_seconds() / 3600)} h behind"
    for name, share in state.get("plan", {}).items():
        if share >= QUOTA_ALERT:
            out[f"plan:{name}"] = f"Free plan: {name} at {round(share * 100)} %"
    for name, n in state["jobs_failing"].items():
        if n >= 3:
            out[f"job:{name}"] = f"Job '{name}' failed {n} times in a row"
    return out


def notify(topic: str, title: str, message: str, priority: str = "default", tags: str = "warning") -> None:
    if not topic:
        return
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}",
        data=message.encode(),
        headers={"Title": title, "Priority": priority, "Tags": tags},
        method="POST",
    )
    try:
        urllib.request.urlopen(req, timeout=20).close()
    except Exception as e:  # noqa: BLE001
        print(f"ntfy failed: {e}")


def run(
    store,
    now: datetime | None = None,
    sites=None,
    quota=None,
    jobs=None,
    plan=None,
    supabase=None,
    supabase_staging=None,
    powersync=None,
    powersync_live=None,
    backup=None,
    send=notify,
    log=print,
) -> dict:
    now = now or datetime.now(UTC)
    old = json.loads(store.get(STATE) or b"{}")
    headers = {}
    if os.environ.get("CF_ACCESS_CLIENT_ID"):
        headers = {
            "CF-Access-Client-Id": os.environ["CF_ACCESS_CLIENT_ID"],
            "CF-Access-Client-Secret": os.environ.get("CF_ACCESS_CLIENT_SECRET", ""),
        }
    # without the Access service token every check would only see the login page: then no site check (no false alarms)
    checked = sites if sites is not None else ({n: check_site(u, headers) for n, u in SITES.items()} if headers else {})
    if headers and sites is None:  # the 2-hour Live path, per site
        for name, url in SITES.items():
            if name in checked:
                checked[name]["nowcast"] = check_nowcast_path(url, headers)
                if name in FILES_SITES:
                    checked[name]["files"] = check_files_route(url, headers)
    for name, s in checked.items():  # since when up / down
        prev = old.get("sites", {}).get(name)
        s["since"] = prev["since"] if prev and prev.get("ok") == s["ok"] else _iso(now)
    rain = json.loads(store.get("rain/index.json") or b"{}")
    nc = json.loads(store.get("rain/nowcast/index.json") or b"{}")
    state = {
        "checked": _iso(now),
        "sites": checked,
        "knmi": quota if quota is not None else knmi_quota(os.environ.get("KNMI_API_KEY", "")),
        "data": {"nowcast": nc.get("run"), "rain_hour": (rain.get("hour") or {}).get("last")},
        "jobs_failing": jobs if jobs is not None else failing_jobs(),
        "plan": plan if plan is not None else plan_use(headers),
    }
    if supabase is None and os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_PUBLISHABLE_KEY"):
        supabase = check_supabase(os.environ["SUPABASE_URL"], os.environ["SUPABASE_PUBLISHABLE_KEY"])
    if supabase:
        prev = old.get("supabase")
        supabase["since"] = prev["since"] if prev and prev.get("ok") == supabase["ok"] else _iso(now)
        state["supabase"] = supabase
    # keep-alive (winemap-nl docs/39): the staging database every run, PowerSync once a day
    env = os.environ
    if supabase_staging is None and env.get("SUPABASE_STAGING_URL") and env.get("SUPABASE_STAGING_PUBLISHABLE_KEY"):
        supabase_staging = check_supabase(env["SUPABASE_STAGING_URL"], env["SUPABASE_STAGING_PUBLISHABLE_KEY"])
    if supabase_staging:
        prev = old.get("supabase_staging")
        supabase_staging["since"] = prev["since"] if prev and prev.get("ok") == supabase_staging["ok"] else _iso(now)
        state["supabase_staging"] = supabase_staging
    for key, (_, keys), given in (
        ("powersync", POWERSYNC_TARGETS["powersync"], powersync),
        ("powersync_live", POWERSYNC_TARGETS["powersync_live"], powersync_live),
    ):
        prev_ps = old.get(key) or {}
        due = (_parse(prev_ps.get("checked")) or datetime.min.replace(tzinfo=UTC)) <= now - POWERSYNC_EVERY
        if given is None and due and all(env.get(k) for k in keys):
            given = check_powersync(env[keys[0]], _sign_in(key, env))
        if given:
            given["checked"] = _iso(now)
            given["last_ok"] = _iso(now) if given["ok"] else prev_ps.get("last_ok")
            state[key] = given
        elif prev_ps:
            state[key] = prev_ps  # not due yet: keep the last result
    if backup is None and os.environ.get("BACKUP_R2_ACCESS_KEY_ID"):
        backup = check_backup(
            os.environ["R2_ACCOUNT_ID"],
            os.environ["BACKUP_R2_ACCESS_KEY_ID"],
            os.environ["BACKUP_R2_SECRET_ACCESS_KEY"],
        )
    if backup:
        state["backup"] = backup
    now_p = problems(state, now)
    was = old.get("problems", {})
    topic = os.environ.get("NTFY_TOPIC", "")
    for key, msg in now_p.items():
        if key not in was:
            send(topic, "Winemap: problem", msg, "high" if key.startswith("site:") else "default", "warning")
    for key in was:
        if key not in now_p:
            send(topic, "Winemap: solved", f"Solved: {was[key]['message']}", "low", "white_check_mark")
    state["problems"] = {k: {"message": m, "since": was.get(k, {}).get("since", _iso(now))} for k, m in now_p.items()}
    store.put(STATE, json.dumps(state, indent=1).encode(), "application/json")
    up_down = ", ".join(f"{k}={'up' if v['ok'] else 'DOWN'}" for k, v in checked.items())
    log(f"sites {up_down}; problems: {list(now_p) or 'none'}")
    return state


def main() -> None:
    run(open_store())


if __name__ == "__main__":
    main()
