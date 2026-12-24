import importlib

import pytest

import config


@pytest.fixture
def reload_config(monkeypatch):
    def _reload(value):
        if value is None:
            monkeypatch.delenv("NIRYO_ROBOT_IP", raising=False)
        else:
            monkeypatch.setenv("NIRYO_ROBOT_IP", value)
        return importlib.reload(config)

    yield _reload
    monkeypatch.undo()
    importlib.reload(config)


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "172.16.126.177"),
        ("", "172.16.126.177"),
        ("192.0.2.10", "192.0.2.10"),
        (" 192.0.2.10 ", "192.0.2.10"),
    ],
)
def test_robot_ip_comes_from_the_environment(reload_config, value, expected):
    assert reload_config(value).ROBOT_IP == expected
