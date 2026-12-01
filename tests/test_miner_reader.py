import io
import urllib.error

import pytest

from axonry.miner import cli


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _reader(monkeypatch, outcomes):
    calls = []

    def urlopen(req, timeout):
        calls.append(req.full_url)
        o = outcomes[min(len(calls), len(outcomes)) - 1]
        if isinstance(o, BaseException):
            raise o
        return _Resp(o)

    monkeypatch.setattr(cli.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    return cli.PublicReader("https://example.invalid"), calls


def test_read_timeout_tried_again(monkeypatch):
    r, calls = _reader(monkeypatch, [TimeoutError("The read operation timed out"), b'{"a": 1}'])
    assert r.get("status.json") == {"a": 1} and len(calls) == 2


def test_gives_up_with_a_message(monkeypatch):
    r, calls = _reader(monkeypatch, [TimeoutError("The read operation timed out")])
    with pytest.raises(SystemExit, match="3 tries"):
        r.get("status.json")
    assert len(calls) == 3


def test_missing_is_none_at_once(monkeypatch):
    r, calls = _reader(monkeypatch, [urllib.error.HTTPError("u", 404, "nf", {}, None)])
    assert r.get("x.json") is None and len(calls) == 1
