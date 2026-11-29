import socket

import httpx
import pytest


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A forgotten mock must fail rather than spend quota or send data."""
    def blocked(*args, **kwargs):
        raise AssertionError("Real network access is forbidden in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)


@pytest.fixture
def kb(tmp_path):
    (tmp_path / "inventory.txt").write_text(
        "Инвентаризация склада\nПересчитайте фактические остатки склада.\n\n"
        "Излишки оформляются документом оприходования.\n", encoding="utf-8")
    (tmp_path / "sales.txt").write_text(
        "Скидка покупателю выше пяти процентов требует согласования руководителя продаж.\n",
        encoding="utf-8")
    return tmp_path
