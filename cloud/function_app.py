import azure.functions as func, json, logging, os
from azure.core.exceptions import ResourceNotFoundError
from azure.data.tables import TableClient, UpdateMode

app = func.FunctionApp()
events = TableClient.from_connection_string(os.environ["STORAGE_CONN"], "Events")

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