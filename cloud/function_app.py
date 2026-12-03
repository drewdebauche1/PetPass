import azure.functions as func
import base64, hashlib, hmac, json, logging, os, time
import urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from azure.core.exceptions import ResourceNotFoundError
from azure.data.tables import TableClient, UpdateMode
from azure.storage.blob import BlobSasPermissions, generate_blob_sas

app = func.FunctionApp()
DEV = "petpass-01"
events = TableClient.from_connection_string(os.environ["STORAGE_CONN"], "Events")
commands = TableClient.from_connection_string(os.environ["STORAGE_CONN"], "Commands")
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
    "lock": lambda p: {},
    "unlockTemporary": lambda p: {"seconds": 10},
    "setGlobalLock": lambda p: {"on": bool(p.get("on"))},
    "clearFault": lambda p: {},
}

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
    rows = [dict(r) for r in events.query_entities(f"PartitionKey eq '{DEV}' and RowKey ne '_status'")]
    rows.sort(key=lambda r: str(r.get("received", "")), reverse=True)
    return as_json(rows[:20])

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
    commands.create_entity({                             # newest first: RowKey counts down with time
        "PartitionKey": DEV, "RowKey": f"{9999999999 - int(time.time())}-{os.urandom(2).hex()}",
        "user": req.headers.get("X-MS-CLIENT-PRINCIPAL-NAME", "local"), "name": name,
        "payload": json.dumps(payload), "status": result["status"],
        "reply": json.dumps(result["reply"])})
    return as_json(result, 504 if result["status"] == 504 else 200)