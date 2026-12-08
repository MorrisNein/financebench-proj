"""Offline configuration check. Never calls a model."""
from .config import get_profile


def main():
    profile = get_profile("openrouter")
    print(profile.public_dict())
    missing = profile.missing_settings()
    if missing:
        raise SystemExit("Configure .env: " + ", ".join(missing))
    print("Configuration OK (no API call made)")


if __name__ == "__main__":
    main()
