import azure.functions as func
import base64, hashlib, hmac, json, logging, os, re, time
import urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.data.tables import TableClient, UpdateMode
from azure.storage.blob import BlobSasPermissions, generate_blob_sas

app = func.FunctionApp()
DEV = "petpass-01"
events = TableClient.from_connection_string(os.environ["STORAGE_CONN"], "Events")
commands = TableClient.from_connection_string(os.environ["STORAGE_CONN"], "Commands")
pets = TableClient.from_connection_string(os.environ["STORAGE_CONN"], "Pets")   # created on first save
PAGE = Path(__file__).parent / "static" / "index.html"


# ---------------------------------------------------------------- 1. Ingestion
@app.event_hub_message_trigger(arg_name="e", event_hub_name="%IOTHUB_EH_NAME%",
                               connection="IOTHUB_EH_CONN", consumer_group="func")
def ingest(e: func.EventHubEvent):
    try:
        body = json.loads(e.get_body())
    except ValueError:
        logging.warning("bad JSON dropped: %r", e.get_body()[:200])
        return
    dev = e.iothub_metadata.get("connection-device-id", "unknown")
    received = e.enqueued_time.isoformat()        # IoT Hub's clock, not the Pi's
    kind = body.get("type")

    if kind == "status":
        try:
            old = events.get_entity(dev, "_status")
            if old.get("ts") and str(old["ts"]) >= str(body.get("ts", "")):
                return                             # same or older than what we have: ignore
        except ResourceNotFoundError:
            pass
        events.upsert_entity({"PartitionKey": dev, "RowKey": "_status",
                              "received": received, **body}, mode=UpdateMode.REPLACE)
    elif kind == "event" and "event_id" in body:   # upsert by event_id = no duplicates
        events.upsert_entity({"PartitionKey": dev, "RowKey": body["event_id"],
                              "received": received, **body})
    else:
        logging.warning("unknown message dropped: %s", body)


# ---------------------------------------------------------------- 2. Web page and API
# Settings below are read per request, so a missing one breaks only that request, never ingest.
ANON = func.AuthLevel.ANONYMOUS     # sign-in is enforced by App Service authentication + is_owner()

# The server, not the browser, decides what each command sends
PAYLOADS = {
    "unlockTemporary": lambda p: {"seconds": 10},
    "clearFault": lambda p: {},
    "reseatLatch": lambda p: {},
}

# Pet profiles
ACCESS = ("outdoor_allowed", "indoor_only")          # default is outdoor_allowed
NOT_A_PET = ("", "unknown", "remote-unlock")         # pet_id values that are not a real pet
TEST_PETS = ("test-cat",)                            # made-up events from run_cloud.py --test-events and fake_pi.py
# What the model calls an animal that is not one of the owner's pets (wildlife_labels in the
# model's model.json, plus a few spares). Keep this the same as STRAY_LABELS in static/index.html.
STRAY_LABELS = ("raccoon", "racoon", "stray", "opossum", "possum", "skunk", "squirrel", "rabbit", "fox", "coyote")

def is_stray(row):
    label = str(row.get("pet_id") or "").lower()
    return row.get("kind") == "stray" or label in STRAY_LABELS or label.startswith("stray")
PET_ID = re.compile(r"^[A-Za-z0-9 _.-]{1,40}$")      # also keeps it a valid table RowKey

def setting(name):
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"app setting {name} is missing")
    return value

def is_owner(req):
    if os.environ.get("LOCAL_DEV") == "1":       # laptop only, never in Azure
        return True
    user = req.headers.get("X-MS-CLIENT-PRINCIPAL-NAME", "").lower()   # added by sign-in (Step 5)
    allowed = [u.strip().lower() for u in os.environ.get("ALLOWED_USERS", "").split(",") if u.strip()]
    return bool(user) and user in allowed

def forbidden():
    return func.HttpResponse("Forbidden", status_code=403)

def as_json(obj, status=200):
    return func.HttpResponse(json.dumps(obj, default=str), status_code=status,
                             mimetype="application/json")

def as_utc(text):
    t = datetime.fromisoformat(str(text))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)

def call_door(method, payload):
    """Direct method through IoT Hub's REST API, signed with the 'service' policy key."""
    parts = dict(p.split("=", 1) for p in setting("IOTHUB_SERVICE_CONN").split(";") if p)
    host, key_name, key = parts["HostName"], parts["SharedAccessKeyName"], parts["SharedAccessKey"]
    expiry = int(time.time()) + 300
    resource = urllib.parse.quote(host.lower(), safe="")
    sig = base64.b64encode(hmac.new(base64.b64decode(key), f"{resource}\n{expiry}".encode(),
                                    hashlib.sha256).digest()).decode()
    token = (f"SharedAccessSignature sr={resource}&sig={urllib.parse.quote(sig, safe='')}"
             f"&se={expiry}&skn={key_name}")
    request = urllib.request.Request(
        f"https://{host}/twins/{DEV}/methods?api-version=2021-04-12", method="POST",
        data=json.dumps({"methodName": method, "responseTimeoutInSeconds": 5,
                         "payload": payload}).encode(),
        headers={"Authorization": token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            answer = json.loads(r.read())
        return {"status": answer.get("status"), "reply": answer.get("payload")}
    except urllib.error.HTTPError as err:          # 404 = door not connected, 504 = no answer in 5 s
        logging.warning("direct method %s failed: %s %s", method, err.code, err.read()[:200])
    except Exception as err:
        logging.warning("direct method %s failed: %s", method, err)
    return {"status": 504, "reply": {"reason": "door offline"}}

@app.route(route="app", methods=["GET"], auth_level=ANON)
def page(req: func.HttpRequest) -> func.HttpResponse:
    if not is_owner(req):
        return forbidden()
    return func.HttpResponse(PAGE.read_text(encoding="utf-8"), mimetype="text/html")

@app.route(route="status", methods=["GET"], auth_level=ANON)
def status(req: func.HttpRequest) -> func.HttpResponse:
    if not is_owner(req):
        return forbidden()
    try:
        s = dict(events.get_entity(DEV, "_status"))
    except ResourceNotFoundError:
        return as_json({"online": False, "reason": "no status received yet"})
    s["age_s"] = int((datetime.now(timezone.utc) - as_utc(s["received"])).total_seconds())
    s["online"] = s["age_s"] <= 120
    return as_json(s)

@app.route(route="events", methods=["GET"], auth_level=ANON)
def recent(req: func.HttpRequest) -> func.HttpResponse:
    if not is_owner(req):
        return forbidden()
    rows = all_events()
    rows.sort(key=lambda r: str(r.get("received", "")), reverse=True)
    return as_json(rows[:20])

def all_events():
    rows = [dict(r) for r in events.query_entities(f"PartitionKey eq '{DEV}' and RowKey ne '_status'")]
    return [r for r in rows if r.get("pet_id") not in TEST_PETS]      # test events are never shown

def side(row):
    """Where the pet is after this event: 'indoor', 'outdoor' or 'unknown'.
    Uses the door's own location when it sent one, otherwise the direction of the crossing."""
    for value in (row.get("location"), row.get("direction")):
        text = str(value or "").lower()
        if text.startswith(("in", "en")):         # inside, indoor, in, enter, entry
            return "indoor"
        if text.startswith(("out", "ex")):        # outside, outdoor, out, exit
            return "outdoor"
    return "unknown"

def saved_pets():
    try:
        return {p["RowKey"]: dict(p) for p in pets.query_entities(f"PartitionKey eq '{DEV}'")}
    except ResourceNotFoundError:                 # Pets table not created yet: nothing saved
        return {}

def pet_history():
    """pet_id -> that pet's events, newest first."""
    history = {}
    rows = all_events()
    rows.sort(key=lambda r: str(r.get("ts") or r.get("received", "")), reverse=True)
    for r in rows:
        pet_id = str(r.get("pet_id") or "")
        if pet_id not in NOT_A_PET and r.get("kind") != "fault" and not is_stray(r):
            history.setdefault(pet_id, []).append(r)
    return history

def log_command(req, name, payload, result):
    commands.create_entity({                             # newest first: RowKey counts down with time
        "PartitionKey": DEV, "RowKey": f"{9999999999 - int(time.time())}-{os.urandom(2).hex()}",
        "user": req.headers.get("X-MS-CLIENT-PRINCIPAL-NAME", "local"), "name": name,
        "payload": json.dumps(payload), "status": result["status"],
        "reply": json.dumps(result["reply"])})

@app.route(route="pets", methods=["GET"], auth_level=ANON)
def pet_list(req: func.HttpRequest) -> func.HttpResponse:
    """One profile per pet: its access setting, where it is now, and its last crossings."""
    if not is_owner(req):
        return forbidden()
    saved = saved_pets()
    history = pet_history()
    out = []
    for pet_id in sorted((set(saved) | set(history)) - set(TEST_PETS), key=str.lower):
        mine = history.get(pet_id, [])
        profile = saved.get(pet_id, {})
        access = profile.get("access")
        out.append({
            "pet_id": pet_id,
            "name": profile.get("name") or pet_id.replace("_", " ").replace("-", " ").title(),
            "access": access if access in ACCESS else "outdoor_allowed",
            "location": side(mine[0]) if mine else "unknown",
            "last_seen": (mine[0].get("ts") or mine[0].get("received")) if mine else None,
            "photo": next((r["snapshot_blob"] for r in mine if r.get("snapshot_blob")), None),
            "recent": [{"ts": r.get("ts") or r.get("received"), "direction": r.get("direction"),
                        "result": r.get("result") or r.get("decision"), "location": side(r),
                        "snapshot_blob": r.get("snapshot_blob")} for r in mine[:5]],
        })
    return as_json(out)

@app.route(route="pets", methods=["POST"], auth_level=ANON)
def pet_save(req: func.HttpRequest) -> func.HttpResponse:
    """Save the access setting of one pet ({"pet_id", "access"}) or of every pet
    ({"all": true, "access"}, the page's "Lock for all pets" switch), then tell the door.
    The setting is kept even if the door is offline."""
    if not is_owner(req):
        return forbidden()
    try:
        body = req.get_json() or {}
    except ValueError:
        body = {}
    access = body.get("access")
    if access not in ACCESS:
        return func.HttpResponse("Bad pet or access value", status_code=400)
    history = pet_history()
    if body.get("all"):
        ids = sorted((set(saved_pets()) | set(history)) - set(TEST_PETS))
    else:
        ids = [str(body.get("pet_id") or "")]
    if not ids and body.get("all"):
        return as_json({"saved": False, "pets": [], "reason": "no pets yet"})
    if any(not PET_ID.match(i) or i in NOT_A_PET or is_stray({"pet_id": i}) for i in ids):
        return func.HttpResponse("Bad pet or access value", status_code=400)

    def save_all():
        for pet_id in ids:
            pets.upsert_entity({"PartitionKey": DEV, "RowKey": pet_id, "access": access},
                               mode=UpdateMode.MERGE)
    try:
        save_all()
    except ResourceNotFoundError:                 # first save ever: make the table, then save
        try:
            pets.create_table()
        except ResourceExistsError:
            pass
        save_all()

    # The door enforces "Keep indoors" itself. It also gets where each pet was last seen,
    # so a kept-indoors pet that is outdoors is still let back in.
    payload = {"pets": {i: access for i in ids},
               "locations": {i: side(history[i][0]) for i in ids if history.get(i)}}
    if body.get("all"):                           # the door also sets the pets this page has not seen yet
        payload["all"] = access
    elif len(ids) == 1:                           # one pet: also the fields older door code reads
        payload.update(pet_id=ids[0], access=access)
    result = call_door("setPetAccess", payload)
    log_command(req, "setPetAccess", payload, result)

    # The page no longer uses the door's hard lock (it blocked every pet in both directions).
    # If it was left on, turn it off so the per-pet settings above are what decides.
    try:
        hard_lock = bool(events.get_entity(DEV, "_status").get("global_lock"))
    except ResourceNotFoundError:
        hard_lock = False
    if hard_lock and result["status"] == 200:
        off = call_door("setGlobalLock", {"on": False})
        log_command(req, "setGlobalLock", {"on": False}, off)
    return as_json({"saved": True, "access": access, "pets": ids, "door_status": result["status"],
                    "door_reason": (result["reply"] or {}).get("reason", "")
                                   if isinstance(result["reply"], dict) else ""})

@app.route(route="snapshot/{*blob}", methods=["GET"], auth_level=ANON)
def snapshot(req: func.HttpRequest) -> func.HttpResponse:
    if not is_owner(req):
        return forbidden()
    blob = req.route_params.get("blob", "")             # "petpass-01/<event_id>.jpg"
    if not blob.startswith(DEV + "/"):
        return func.HttpResponse("Not found", status_code=404)
    account = setting("ST_NAME")
    sas = generate_blob_sas(account, "snapshots", blob, account_key=setting("ST_KEY"),
                            permission=BlobSasPermissions(read=True),
                            expiry=datetime.now(timezone.utc) + timedelta(minutes=5))
    url = f"https://{account}.blob.core.windows.net/snapshots/{urllib.parse.quote(blob)}?{sas}"
    return func.HttpResponse(status_code=302, headers={"Location": url})

@app.route(route="command", methods=["POST"], auth_level=ANON)
def command(req: func.HttpRequest) -> func.HttpResponse:
    if not is_owner(req):
        return forbidden()
    try:
        body = req.get_json() or {}
    except ValueError:
        body = {}
    name = body.get("name")
    if name not in PAYLOADS:
        return func.HttpResponse("Unknown command", status_code=400)
    payload = PAYLOADS[name](body.get("payload") or {})
    result = call_door(name, payload)
    log_command(req, name, payload, result)
    return as_json(result, 504 if result["status"] == 504 else 200)