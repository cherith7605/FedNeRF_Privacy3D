"""Regression tests for the privacy accounting utilities."""

from src.privacy.privacy_accountant import PrivacyAccountant


def test_privacy_accountant_generates_report():
    accountant = PrivacyAccountant()
    report_path = accountant.generate_report(steps=1000)

    assert report_path.exists()
    assert "Estimated Epsilon" in report_path.read_text()