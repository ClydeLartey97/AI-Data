"""EIA refuses the app's own User-Agent, so only the market sites get it."""
from __future__ import annotations

import pytest

from adapters.caiso import (CAISOAdapter, EIA_930_REGION_URL, EIA_930_URL,
                            OASIS_URL)
from adapters.ercot import ERCOTAdapter, REPORT_LIST_URL


class _Response:
    status_code = 200

    def raise_for_status(self):
        pass


class _Session:
    def __init__(self):
        self.headers = []

    def get(self, url, *, headers=None, **kwargs):
        self.headers.append(headers)
        return _Response()


@pytest.mark.parametrize("adapter, location, market_url", [
    (CAISOAdapter, "sp15", OASIS_URL),
    (ERCOTAdapter, "houston", REPORT_LIST_URL),
])
def test_custom_user_agent_is_not_sent_to_eia(adapter, location, market_url):
    session = _Session()
    client = adapter(location, session=session)
    for url in (EIA_930_URL, EIA_930_REGION_URL, market_url):
        client._get(url, params={})
    eia_mix, eia_rate, market = session.headers
    assert eia_mix is None and eia_rate is None
    assert market["User-Agent"].startswith("optimisation-software/")
