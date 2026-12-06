#!/usr/bin/env python3
"""Run the scoring checks on fabricated labels."""
from scoring_metrics import _cohen, fleiss, majority, retention, set_f1


def main():
    assert set_f1({"start", "treat", "screen"}, {"start", "treat"}) == 0.8
    assert set_f1({"start", "treat", "screen"}, {"start", "treat", "monitor"}) == 0.6667
    assert set_f1(set(), set()) == 1.0
    assert set_f1({"start"}, set()) == 0.0
    assert _cohen([("yes", "yes"), ("no", "no")]) == 1.0
    assert _cohen([("yes", "yes"), ("yes", "yes")]) is None
    assert fleiss([["yes"] * 3, ["no"] * 3]) == 1.0
    assert majority(["applies", "applies", "not_established"])[0] == "applies"
    assert majority(["applies", "ruled_out", "not_established"])[0] is None
    assert retention("applies", "not_established") is True
    assert retention("applies", "applies") is False
    assert retention("UNRESOLVED", "ruled_out") is None
    print("12 synthetic scoring checks passed; no patient data or model calls used.")


if __name__ == "__main__":
    main()
