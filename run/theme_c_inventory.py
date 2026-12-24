"""Account simulation inventory, including unsubmitted Alphas."""

from datetime import datetime, timedelta
from urllib.parse import quote

from theme_c_transport import instant


def market_key(market):
    region, delay = market
    return f"{region}/{delay}"


def scan(get, account, upper, market, previous=None):
    """Read one complete market and delay through a fixed, exclusive cutoff."""
    region, delay = market
    old = {row["id"]: row for row in previous["rows"]} if previous else {}
    lower = instant(previous["through"]) if previous else None
    upper_dt = datetime.fromisoformat(upper).replace(microsecond=0)
    cursor = upper_dt.isoformat()
    seen, fresh, offsets = set(), {}, set()
    offset = 0
    total = None
    segment_total = None
    last = None
    pages = 0
    while True:
        path = (f"/users/self/alphas?limit=100&offset={offset}&order=-dateCreated"
                f"&settings.region={quote(region, safe='')}&settings.delay={delay}"
                f"&dateCreated%3C{quote(cursor, safe='')}")
        reply = get(path)
        body = reply.get("body")
        if reply.get("status") != 200 or not isinstance(body, dict) or not isinstance(body.get("results"), list):
            raise ValueError("Account history page unavailable")
        pages += 1
        if total is None:
            total = body["count"]
        if offset == 0:
            segment_total = body["count"]
        page = body["results"]
        dates = [instant(row["dateCreated"]) for row in page]
        page_ids = {row["id"] for row in page}
        if (dates != sorted(dates, reverse=True) or (dates and last is not None and dates[0] > last)
                or any(d >= instant(cursor) for d in dates) or len(page_ids) != len(page)
                or offsets & page_ids or body["count"] != segment_total
                or any(row["author"] != account or (row["settings"].get("region"), row["settings"].get("delay"))
                       != market for row in page)):
            raise ValueError("Account history changed while paging")
        offsets.update(page_ids)
        seen.update(page_ids)
        for row in page:
            if row.get("type") == "REGULAR" and row.get("regular"):
                fresh[row["id"]] = row
        if lower is not None and dates and dates[-1] < lower:
            break
        if not body.get("next"):
            if (len(offsets) != segment_total or len(seen) < total
                    or (total < 10000 and len(seen) != total)):
                raise ValueError("Account history rows do not match the reported count")
            break
        if not page:
            raise ValueError("Empty intermediate history page")
        last = dates[-1]
        if offset >= 900:
            next_cursor = datetime.fromisoformat(page[-1]["dateCreated"]).replace(microsecond=0) + timedelta(seconds=1)
            if next_cursor.timestamp() >= instant(cursor):
                raise ValueError("Account history will not advance at the date boundary")
            cursor, offset, last = next_cursor.isoformat(), 0, None
            offsets.clear()
        else:
            offset += len(page)
    return dict(account=account, market=market_key(market), through=upper_dt.isoformat(),
                pages=pages, firstReportedCount=total, rows=list({**old, **fresh}.values()))
