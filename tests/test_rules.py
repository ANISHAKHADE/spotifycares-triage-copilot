from src.clean import is_dm_redirect, redact
from src.escalate import decide
from src.weak_label import escalate_gold, lf_vote


def test_redact():
    assert "@user" in redact("@SpotifyCares help https://t.co/abc /LS")
    assert "[link]" in redact("see https://t.co/abc")


def test_dm_flag():
    assert is_dm_redirect("Could you send us a DM with your account's email address?")
    assert not is_dm_redirect("Try turning wifi off when you use Bluetooth in the car.")


def test_hack_escalates():
    lab, _, _ = lf_vote("a hacker changed my account details")
    assert lab == "account_access"
    assert escalate_gold("a hacker changed my account details")[0]
    assert decide(lab, 0.99, "a hacker changed my account details").escalate


def test_playback_autohandle():
    lab, conf, _ = lf_vote("the app keeps buffering and songs skip")
    assert lab == "playback_bug"
    assert not decide(lab, 0.8, "the app keeps buffering and songs skip").escalate
